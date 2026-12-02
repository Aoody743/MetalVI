//! Native x86-64 macOS launch through the PE loader and POSIX HLE.

use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;

use anyhow::{Context, Result};
use victory_hle::{HleResolver, HostPolicy, posix, runtime};
use victory_loader::native::dll::{self, WithTitleDlls};
use victory_loader::native::{self, NativeImage, teb};
use victory_loader::{ImportResolver, UnimplementedPolicy};

use crate::{Console, Unimplemented, loader_lock::LoaderLock};

pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
    title_args: &[String],
) -> Result<()> {
    let exe = exe
        .canonicalize()
        .with_context(|| format!("locating {}", exe.display()))?;
    let title_dir = exe.parent().context("title executable has no parent")?;
    let bytes = std::fs::read(&exe).with_context(|| format!("reading {}", exe.display()))?;
    let image = NativeImage::map(&bytes, None)?;
    drop(bytes);

    let resolver = runtime::NATIVE_TITLE_RESOLVER.get_or_init(|| {
        HleResolver::new(if strict {
            HostPolicy::none()
        } else {
            HostPolicy::default()
        })
    });
    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let dlls = dll::map_title_dlls(image.info(), title_dir, &title_dll)?;
    let chain = WithTitleDlls { inner: resolver };
    for dll in &dlls {
        bind(&dll.name, &dll.image, &chain, policy)?;
        runtime::set_image_path(dll.image.base(), &dll.path);
    }
    let name = exe.file_name().unwrap_or_default().to_string_lossy();
    if let Some(tls) = image.tls() {
        teb::register_tls(tls);
    }
    bind(&name, &image, &chain, policy)?;
    if !execute {
        return Ok(());
    }

    anyhow::ensure!(
        victory_metal::native::set_event_hook(signal_metal_event),
        "loading the native Metal event hook requires libvictorymetal.dylib"
    );
    let config = victory_core::Config::load()?;
    let _pool = victory_metal::Pool::new();
    let device = victory_metal::Device::first().context("selecting the native Metal device")?;
    let metal_cache = std::env::var_os("VICTORY_METAL_CACHE")
        .filter(|path| !path.is_empty())
        .map_or_else(|| config.cache_dir.join("metal"), Into::into);
    victory_gpu::open_native_pipeline_archive(&device, &metal_cache);
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let mut title = runtime::Title::from_manifest(&manifest);
    title.storage = config.data_subdir(&format!("{:08X}/storage", title.id))?;
    let temp = config.data_subdir(&format!("{:08X}/temp", title.id))?;
    posix::mount_at('G', title_dir);
    posix::mount_at('T', &temp);
    runtime::set_title(title);
    victory_hle::console::set(match console {
        Console::SeriesX => victory_hle::console::Console::SeriesX,
        Console::SeriesS => victory_hle::console::Console::SeriesS,
    });
    println!("console        {}", victory_hle::console::current().name());
    let mut args = vec![format!("G:\\{name}")];
    args.extend_from_slice(title_args);
    posix::set_command_line(&args);
    victory_gpu::fence::set_event_hook(posix::set_event);
    // SAFETY: the loader keeps each bridged table alive for the process.
    unsafe { victory_gpu::object::set_table_bridge(bridge_gpu_table) };
    runtime::set_main_image(image.base());
    runtime::set_image_path(image.base(), &exe);
    let title_dir = title_dir.to_owned();
    let loader = LoaderLock::default();
    let failed_loads = std::sync::Mutex::new(std::collections::HashMap::<String, String>::new());
    runtime::set_title_dll_loader(Box::new(move |file| {
        loader.hold(|| {
            let name = file.to_ascii_lowercase();
            let failed = || failed_loads.lock().unwrap_or_else(|error| error.into_inner());
            if let Some(error) = failed().get(&name) {
                return Err(error.clone());
            }
            load_late_dll(&name, &title_dir, resolver, policy).map_err(|error| {
                let error = format!("{error:#}");
                failed().insert(name, error.clone());
                error
            })
        })
    }));

    // TLS templates and callbacks refer to the image for the process lifetime.
    let image = Box::leak(Box::new(image));
    // SAFETY: the exported hook slots belong to the main image, retained above.
    unsafe { posix::set_xmem_allocation_hooks(image.export("__XMemAllocationHooks__")) };
    let window = Window::open()?;
    let _activity = Activity::begin();
    let runner = std::thread::Builder::new()
        .name("title-launch".into())
        // SAFETY: each image is bound and finalized, with TLS registered by the loader.
        .spawn(move || unsafe { native::run_entry_with(image, &dlls) })
        .context("starting the title")?;
    while !runner.is_finished() {
        if !window.poll() {
            drop(window);
            drop(_activity);
            std::process::exit(0);
        }
    }
    let code = runner
        .join()
        .map_err(|_| anyhow::anyhow!("title launcher panicked"))??;
    victory_gpu::flush_pipeline_archive();
    anyhow::ensure!(code == 0, "title exited with {code:#010x}");
    Ok(())
}

fn title_dll(name: &str) -> bool {
    !victory_hle::registry().iter().any(|module| module.serves(name))
}

fn load_late_dll(
    file: &str,
    title_dir: &Path,
    resolver: &HleResolver,
    policy: UnimplementedPolicy,
) -> Result<Option<usize>> {
    if let Some(base) = runtime::image_named(file) {
        return Ok(Some(base));
    }
    let new = dll::map_title_dll(file, title_dir, &title_dll)?;
    let chain = WithTitleDlls { inner: resolver };
    let mut attached = 0;
    let result = (|| {
        for dll in &new {
            bind(&dll.name, &dll.image, &chain, policy)?;
            runtime::set_image_path(dll.image.base(), &dll.path);
        }
        for dll in &new {
            // SAFETY: the loader registered TLS; all imports and image protections are ready.
            let started = unsafe { native::attach_dll(&dll.image, 1, 0) };
            anyhow::ensure!(started, "DllMain of {} returned FALSE", dll.name);
            attached += 1;
        }
        for dll in &new {
            native::register_dll_thread_notices(&dll.image);
        }
        Ok(new.last().map(|dll| dll.image.base()))
    })();
    if result.is_err() {
        for dll in new[..attached].iter().rev() {
            // SAFETY: this load attached the image on the calling thread.
            unsafe { native::attach_dll(&dll.image, 0, 0) };
        }
        for dll in &new {
            runtime::forget_image(dll.image.base());
        }
        dll::unpublish(&new);
    }
    result
}

extern "C" fn signal_metal_event(event: *mut c_void) {
    posix::set_event(event as usize);
}

fn bridge_gpu_table(
    raw: *const *const (),
    original_len: &dyn Fn() -> usize,
    area: &'static str,
) -> Option<*const *const ()> {
    use native::bridge::{bridged_table, is_bridged};

    if is_bridged(raw) {
        return Some(raw);
    }
    // SAFETY: the GPU object provides its original static table and length.
    match unsafe { bridged_table(raw, original_len(), area) } {
        Ok(table) => Some(table),
        Err(error) => {
            eprintln!("could not bridge {area} GPU methods: {error:#}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_gpu::{device, object::Object};

    #[test]
    fn title_can_create_and_signal_a_gpu_fence_through_its_method_table() {
        // SAFETY: bridge_gpu_table returns process-lifetime tables.
        unsafe { victory_gpu::object::set_table_bridge(bridge_gpu_table) };
        let mut device_object = std::ptr::null();
        assert_eq!(
            device::create(
                std::ptr::null(),
                &device::CHECKED_VERSION,
                &device::IID,
                &mut device_object
            ),
            0
        );
        let iid = victory_gpu::object::guid(
            0x0a753dcf,
            0xc4d8,
            0x4b91,
            [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
        );
        let mut fence = std::ptr::null::<Object>();
        // SAFETY: these are live objects and the slot indices are their title ABI.
        unsafe {
            let slot = |object: *const Object, index: usize| {
                let table = *object.cast::<*const *const ()>();
                assert!(native::bridge::is_bridged(table));
                *table.add(index) as usize
            };
            assert_eq!(
                native::call_win64(
                    slot(device_object, 36),
                    &[
                        device_object as u64,
                        2,
                        0,
                        std::ptr::from_ref(&iid) as u64,
                        std::ptr::from_mut(&mut fence) as u64,
                    ]
                ),
                0
            );
            assert!(!fence.is_null());
            assert_eq!(native::call_win64(slot(fence, 8), &[fence as u64]), 2);
            assert_eq!(native::call_win64(slot(fence, 10), &[fence as u64, 7]), 0);
            assert_eq!(native::call_win64(slot(fence, 8), &[fence as u64]), 7);
            assert_eq!(native::call_win64(slot(fence, 2), &[fence as u64]), 0);
            assert_eq!(
                native::call_win64(slot(device_object, 2), &[device_object as u64]),
                0
            );
        }
    }
}

unsafe extern "C" {
    fn victory_window_open() -> *mut c_void;
    fn victory_window_poll(window: *mut c_void) -> bool;
    fn victory_window_layer(window: *mut c_void) -> *mut c_void;
    fn victory_window_close(window: *mut c_void);
    fn victory_activity_begin() -> *mut c_void;
    fn victory_activity_end(token: *mut c_void);
}

struct Window(NonNull<c_void>);

impl Window {
    fn open() -> Result<Self> {
        // SAFETY: the native entry calls this on the process main thread.
        let window = NonNull::new(unsafe { victory_window_open() })
            .map(Self)
            .context("opening AppKit window")?;
        // SAFETY: the window owns its layer and is live on this thread.
        let layer = unsafe {
            victory_metal::present::MetalLayer::for_native_layer(
                victory_window_layer(window.0.as_ptr()) as u64
            )
        }?;
        victory_gpu::set_native_present_layer(Some(layer));
        Ok(window)
    }

    fn poll(&self) -> bool {
        // SAFETY: the window is alive on its owning thread.
        unsafe { victory_window_poll(self.0.as_ptr()) }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        victory_gpu::set_native_present_layer(None);
        // SAFETY: this is the unique owning handle on the main thread.
        unsafe { victory_window_close(self.0.as_ptr()) }
    }
}

struct Activity(Option<NonNull<c_void>>);

impl Activity {
    fn begin() -> Self {
        // SAFETY: the process activity needs no external inputs.
        Self(NonNull::new(unsafe { victory_activity_begin() }))
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        if let Some(token) = self.0 {
            // SAFETY: the token is owned here and ended exactly once.
            unsafe { victory_activity_end(token.as_ptr()) };
        }
    }
}

fn bind(
    name: &str,
    image: &NativeImage,
    resolver: &dyn ImportResolver,
    policy: UnimplementedPolicy,
) -> Result<()> {
    let report =
        native::bind_imports(image, resolver, policy).with_context(|| format!("binding {name}"))?;
    image
        .finalize()
        .with_context(|| format!("protecting {name}"))?;
    println!(
        "bound          {name}: {} hle, {} host, {} title, {} missing",
        report.hle,
        report.host,
        report.title,
        report.missing.len()
    );
    for missing in report.missing {
        println!("  missing      {}!{}", missing.dll, missing.symbol);
    }
    Ok(())
}
