//! The native macOS host end to end, with no game data: a freestanding PE
//! (tests/fixtures/native-probe, built by tools/macos/build-native-probe.sh)
//! is mapped into this process, relocated, bound and run, under Rosetta when
//! the test binary is x86-64.
//!
//! From LakshanSivakumar/Native-Victory-macOS 2681728
//! `crates/victory-hle/tests/native_probe.rs`, GPL-3.0. Changed for MetalVI
//! (L3 N0/N1): it lives in victory-loader, since victory-hle does not build
//! on macOS before L3 N2, and binds the probe against a small kernel32 of its
//! own (below) in place of victory-hle's `host_posix`. So it runs the checks
//! that need only threads, events, TLS, memory and exceptions (`probe_main`'s
//! 16, `probe_seh`, `probe_dll`); the file, sync, network, audio, CRT, D3D12
//! and vtable checks come with N2. Added: masked stores under Rosetta,
//! console-only instructions, and the GS swap cost (`probe_rosetta.c`).
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use victory_loader::native::NativeImage;

fn probe_exe() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("native-probe.exe");
        let status = Command::new(root.join("tools/macos/build-native-probe.sh"))
            .arg(&out)
            .status()
            .expect("running build-native-probe.sh");
        assert!(status.success(), "building the native probe failed");
        out
    })
}

type MapFn = fn(&[u8], Option<usize>) -> anyhow::Result<NativeImage>;

/// Maps the probe at an address nothing is mapped at (found, not assumed:
/// where a process keeps its own mappings differs between x86-64 and arm64
/// hosts), and returns that address too.
fn map_elsewhere_with(bytes: &[u8], map: MapFn) -> (NativeImage, usize) {
    use victory_platform::mem;
    // The probe tests run in parallel and would pick the same free address.
    static LOOKING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _turn = LOOKING.lock().unwrap_or_else(|e| e.into_inner());
    // Other tests' threads allocate meanwhile and can take the address
    // between the release and the map: look again.
    for _ in 0..50 {
        // SAFETY: reserved and released at once; the image maps there next.
        let at = unsafe {
            let p = mem::reserve(None, 1 << 20).unwrap();
            mem::release(p, 1 << 20).unwrap();
            p as usize
        };
        if let Ok(image) = map(bytes, Some(at)) {
            return (image, at);
        }
    }
    panic!("no free address to map the probe at");
}

fn map_elsewhere(bytes: &[u8]) -> (NativeImage, usize) {
    map_elsewhere_with(bytes, NativeImage::map)
}

fn probe_bytes() -> Vec<u8> {
    std::fs::read(probe_exe()).expect("reading the probe")
}

#[test]
fn an_image_maps_and_relocates_at_another_base() {
    let bytes = probe_bytes();
    let preferred = NativeImage::map(&bytes, None).unwrap();
    let (moved, at) = map_elsewhere(&bytes);
    assert_eq!(moved.base(), at);
    // The TLS directory is all absolute addresses, so each is rebased.
    let (a, b) = (preferred.tls().unwrap(), moved.tls().unwrap());
    assert_eq!(a.start - preferred.base(), b.start - moved.base());
    assert_eq!(a.index_at - preferred.base(), b.index_at - moved.base());
    assert!(b.end > b.start && b.end < moved.base() + moved.len());
    // Sections landed where their RVAs say: the entry point's bytes are code.
    let entry = moved.entry().unwrap();
    assert_eq!(moved.export("probe_main"), Some(entry));
    // SAFETY: inside the mapping.
    let first = unsafe { (entry as *const u8).read() };
    assert_ne!(first, 0);
    // SAFETY: nothing runs from these images.
    unsafe {
        preferred.unmap();
        moved.unmap();
    }
}

#[test]
fn finalize_gives_sections_their_protections() {
    let (image, _) = map_elsewhere(&probe_bytes());
    image.finalize().unwrap();
    use victory_platform::mem::{Protect, query};
    let entry = image.entry().unwrap();
    assert_eq!(query(entry).unwrap().protect, Protect::READ_EXECUTE);
    // The headers share a page with .text where the host's page is larger
    // than the PE's 4 KiB, and then take its protection.
    let headers = query(image.base()).unwrap().protect;
    if victory_platform::mem::page_size() == 4096 {
        assert_eq!(headers, Protect::READ, "headers");
    } else {
        assert_eq!(headers, Protect::READ_EXECUTE);
    }
    let tls = image.tls().unwrap();
    assert_eq!(query(tls.start).unwrap().protect, Protect::READ_WRITE);
    // SAFETY: nothing runs from this image.
    unsafe { image.unmap() };
}

/// The loader rewrites every masked store in the image when it maps it
/// (title code runs only on an x86-64 host, under Rosetta).
#[test]
#[cfg(target_arch = "x86_64")]
fn masked_stores_are_rewritten_when_mapped() {
    let bytes = probe_bytes();
    let info = victory_pe::ImageInfo::parse(&bytes).unwrap();
    let found = victory_loader::masked::masked_stores(&info, &bytes);
    assert!(found.len() >= 2, "the probe has a vpmaskmovd and a vmaskmovps");
    let (patched, _) = map_elsewhere(&bytes);
    let (plain, _) = map_elsewhere_with(&bytes, NativeImage::map_without_patches);
    for m in &found {
        let at = |image: &NativeImage| {
            // SAFETY: inside the mapping.
            unsafe { ((image.base() + m.rva as usize) as *const u8).read() }
        };
        assert_eq!(at(&plain), 0xC4, "VEX prefix left alone at {:#x}", m.rva);
        assert_eq!(at(&patched), 0xE9, "jump to a trampoline at {:#x}", m.rva);
    }
    // SAFETY: nothing runs from these images.
    unsafe {
        patched.unmap();
        plain.unmap();
    }
}

#[cfg(target_arch = "x86_64")]
mod run {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use super::*;
    use victory_loader::native::dll::{self, TitleDll, WithTitleDlls};
    use victory_loader::native::seh::api;
    use victory_loader::native::{self, call_win64, declare_direct, declare_win64, teb};
    use victory_loader::{ImportResolver, Provenance, Resolution, UnimplementedPolicy};
    use victory_pe::ImportSymbol;
    use victory_platform::mem::{self, Protect};
    use victory_platform::sync::Event;

    /// Every check in probe.c's `probe_main` passed.
    const PROBE_ALL: u32 = 0xFFFF;

    // ---- the test's own "DLL": `victory-probe-host.dll` ----------------

    #[allow(clippy::too_many_arguments)]
    extern "C" fn probe_sum8(
        a: u64,
        b: u64,
        c: u64,
        d: u64,
        e: u64,
        f: u64,
        g: u64,
        h: u64,
    ) -> u64 {
        // A System V function that sees all eight, however the Windows
        // caller passed them (four in registers, four on its stack).
        a + b + c + d + e + f + g + h
    }

    // Windows ABI: floats arrive in xmm0, the integer in edx.
    extern "win64" fn probe_scale(x: f64, k: i32) -> f64 {
        // Host code with a std call: GS must be the host's here.
        let _ = std::thread::current().id();
        x * f64::from(k)
    }

    static CALLBACKS: AtomicU32 = AtomicU32::new(0);
    /// A process has one main image (the PEB names it), and exceptions go
    /// to every thread's vectored handlers: runs that raise take turns.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    extern "C" fn probe_call(callback: usize, a: u64, b: u64) -> u64 {
        CALLBACKS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the probe passes one of its own functions of two arguments.
        unsafe { call_win64(callback, &[a, b]) }
    }

    /// The cheapest host call there is: the bridge's cost alone.
    extern "C" fn probe_nothing(x: u64) -> u64 {
        x & 1
    }

    // ---- a kernel32 for the probe (victory-hle's comes with L3 N2) -------

    mod k32 {
        use super::*;

        const WAIT_OBJECT_0: u32 = 0;
        const WAIT_TIMEOUT: u32 = 0x102;
        const WAIT_FAILED: u32 = u32::MAX;

        type Handles = Mutex<HashMap<usize, Arc<Event>>>;

        fn handles() -> &'static Handles {
            static H: OnceLock<Handles> = OnceLock::new();
            H.get_or_init(Default::default)
        }
        static NEXT: AtomicUsize = AtomicUsize::new(0x1000);

        fn new_handle(event: Arc<Event>) -> usize {
            let h = NEXT.fetch_add(4, Ordering::Relaxed);
            handles().lock().unwrap().insert(h, event);
            h
        }

        fn timeout(ms: u32) -> Option<Duration> {
            (ms != u32::MAX).then(|| Duration::from_millis(u64::from(ms)))
        }

        pub extern "C" fn get_last_error() -> u32 {
            // SAFETY: this thread's TEB.
            unsafe { teb::last_error_slot().read() }
        }
        pub extern "C" fn set_last_error(code: u32) {
            // SAFETY: as above.
            unsafe { teb::last_error_slot().write(code) }
        }
        pub extern "C" fn get_current_thread_id() -> u32 {
            victory_platform::thread::current_id()
        }
        pub extern "C" fn query_performance_counter(out: *mut i64) -> i32 {
            static START: OnceLock<Instant> = OnceLock::new();
            let ns = START.get_or_init(Instant::now).elapsed().as_nanos() as i64;
            // SAFETY: the title passes a valid pointer.
            unsafe { out.write(ns / 100 + 1) };
            1
        }
        pub extern "C" fn get_tick_count64() -> u64 {
            let mut t = 0;
            query_performance_counter(&mut t);
            t as u64 / 10_000
        }
        pub extern "C" fn sleep(ms: u32) {
            std::thread::sleep(Duration::from_millis(u64::from(ms)));
        }

        fn protect_of(p: u32) -> Protect {
            match p {
                0x01 => Protect::NO_ACCESS,
                0x02 => Protect::READ,
                0x20 => Protect::READ_EXECUTE,
                0x40 => Protect::READ_WRITE_EXECUTE,
                _ => Protect::READ_WRITE,
            }
        }
        fn win_of(p: Protect) -> u32 {
            match p {
                Protect::NO_ACCESS => 0x01,
                Protect::READ => 0x02,
                Protect::READ_EXECUTE => 0x20,
                Protect::READ_WRITE_EXECUTE => 0x40,
                _ => 0x04,
            }
        }
        fn sizes() -> &'static Mutex<HashMap<usize, usize>> {
            static S: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();
            S.get_or_init(Default::default)
        }
        pub extern "C" fn virtual_alloc(at: usize, size: usize, _kind: u32, prot: u32) -> usize {
            let len = size.next_multiple_of(mem::granularity());
            let at = (at != 0).then_some(at);
            // SAFETY: a fresh allocation.
            match unsafe { mem::alloc(at, len, protect_of(prot)) } {
                Ok(p) => {
                    sizes().lock().unwrap().insert(p as usize, len);
                    p as usize
                }
                Err(_) => 0,
            }
        }
        pub extern "C" fn virtual_protect(at: usize, size: usize, prot: u32, old: *mut u32) -> i32 {
            // SAFETY: the title's own allocation.
            match unsafe { mem::protect(at as *mut u8, size, protect_of(prot)) } {
                Ok(was) => {
                    if !old.is_null() {
                        // SAFETY: the title passes a valid pointer or null.
                        unsafe { old.write(win_of(was)) };
                    }
                    1
                }
                Err(_) => 0,
            }
        }
        pub extern "C" fn virtual_free(at: usize, _size: usize, _kind: u32) -> i32 {
            let Some(len) = sizes().lock().unwrap().remove(&at) else { return 0 };
            // SAFETY: an allocation of `virtual_alloc`.
            i32::from(unsafe { mem::release(at as *mut u8, len) }.is_ok())
        }

        static TLS_NEXT: AtomicUsize = AtomicUsize::new(0);
        pub extern "C" fn tls_alloc() -> u32 {
            let i = TLS_NEXT.fetch_add(1, Ordering::Relaxed);
            if i < teb::TLS_SLOT_COUNT { i as u32 } else { u32::MAX }
        }
        pub extern "C" fn tls_get_value(i: u32) -> usize {
            // SAFETY: one of this thread's 64 slots.
            unsafe { teb::tls_slots().add(i as usize).read() }
        }
        pub extern "C" fn tls_set_value(i: u32, v: usize) -> i32 {
            // SAFETY: as above.
            unsafe { teb::tls_slots().add(i as usize).write(v) };
            1
        }

        pub extern "C" fn create_event_w(_a: usize, manual: i32, initial: i32, _n: usize) -> usize {
            new_handle(Arc::new(Event::new(manual != 0, initial != 0).unwrap()))
        }
        pub extern "C" fn set_event(h: usize) -> i32 {
            match handles().lock().unwrap().get(&h) {
                Some(e) => {
                    e.set();
                    1
                }
                None => 0,
            }
        }
        pub extern "C" fn wait_for_single_object(h: usize, ms: u32) -> u32 {
            let Some(e) = handles().lock().unwrap().get(&h).cloned() else {
                return WAIT_FAILED;
            };
            if e.wait(timeout(ms)) { WAIT_OBJECT_0 } else { WAIT_TIMEOUT }
        }
        pub extern "C" fn close_handle(h: usize) -> i32 {
            i32::from(handles().lock().unwrap().remove(&h).is_some())
        }
        pub extern "C" fn create_thread(
            _a: usize,
            stack: usize,
            start: usize,
            param: usize,
            _flags: u32,
            id: *mut u32,
        ) -> usize {
            let done = Arc::new(Event::new(true, false).unwrap());
            let finished = done.clone();
            // SAFETY: the probe's own thread routine.
            let thread = unsafe {
                native::spawn_title_thread("probe-thread", stack.max(1 << 20), start, param, move |_| {
                    finished.set()
                })
            };
            match thread {
                Ok(t) => {
                    if !id.is_null() {
                        // SAFETY: the title passes a valid pointer or null.
                        unsafe { id.write(t.id()) };
                    }
                    new_handle(done)
                }
                Err(_) => 0,
            }
        }
        pub extern "C" fn get_module_handle_a(name: *const u8) -> usize {
            // SAFETY: a NUL-terminated name from the title.
            let name = unsafe { std::ffi::CStr::from_ptr(name.cast()) };
            dll::find(&name.to_string_lossy()).map_or(0, |d| d.image.base())
        }
        pub extern "C" fn get_proc_address(module: usize, name: *const u8) -> usize {
            // SAFETY: as above.
            let name = unsafe { std::ffi::CStr::from_ptr(name.cast()) };
            dll::find_base(module)
                .and_then(|d| d.image.export(&name.to_string_lossy()))
                .unwrap_or(0)
        }
        pub extern "C" fn xgame_runtime_initialize() -> i32 {
            0
        }

        /// `kernel32.dll` and `xgameruntime.dll` as far as the probe's run
        /// checks call them.
        pub fn lookup(dll: &str, name: &str) -> Option<usize> {
            let direct = |a: usize| {
                declare_direct(a);
                Some(a)
            };
            if dll.eq_ignore_ascii_case("xgameruntime.dll") {
                return (name == "XGameRuntimeInitialize")
                    .then_some(xgame_runtime_initialize as *const () as usize);
            }
            if !dll.eq_ignore_ascii_case("kernel32.dll") {
                return None;
            }
            let f: *const () = match name {
                "RaiseException" => return direct(api::raise_exception_address()),
                "DebugBreak" => return direct(api::debug_break_address()),
                "RtlCaptureContext" => return direct(api::capture_context_address()),
                "__C_specific_handler" => api::c_specific_handler as *const (),
                "AddVectoredExceptionHandler" => api::add_vectored as *const (),
                "RemoveVectoredExceptionHandler" => api::remove_vectored as *const (),
                "GetLastError" => get_last_error as *const (),
                "SetLastError" => set_last_error as *const (),
                "GetCurrentThreadId" => get_current_thread_id as *const (),
                "QueryPerformanceCounter" => query_performance_counter as *const (),
                "GetTickCount64" => get_tick_count64 as *const (),
                "Sleep" => sleep as *const (),
                "VirtualAlloc" => virtual_alloc as *const (),
                "VirtualProtect" => virtual_protect as *const (),
                "VirtualFree" => virtual_free as *const (),
                "TlsAlloc" => tls_alloc as *const (),
                "TlsGetValue" => tls_get_value as *const (),
                "TlsSetValue" => tls_set_value as *const (),
                "CreateEventW" => create_event_w as *const (),
                "SetEvent" => set_event as *const (),
                "WaitForSingleObject" => wait_for_single_object as *const (),
                "CloseHandle" => close_handle as *const (),
                "CreateThread" => create_thread as *const (),
                "GetModuleHandleA" => get_module_handle_a as *const (),
                "GetProcAddress" => get_proc_address as *const (),
                _ => return None,
            };
            Some(f as usize)
        }
    }

    struct ProbeResolver;

    impl ImportResolver for ProbeResolver {
        fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
            let name = symbol.to_string();
            if let Some(address) = k32::lookup(dll, &name) {
                return Resolution::Found {
                    address,
                    provenance: Provenance::Hle,
                };
            }
            if !dll.eq_ignore_ascii_case("victory-probe-host.dll") {
                return Resolution::Missing;
            }
            let address = match name.as_str() {
                "ProbeSum8" => probe_sum8 as *const () as usize,
                "ProbeScale" => {
                    declare_win64(probe_scale as *const () as usize);
                    probe_scale as *const () as usize
                }
                "ProbeCall" => probe_call as *const () as usize,
                "ProbeNothing" => probe_nothing as *const () as usize,
                _ => return Resolution::Missing,
            };
            Resolution::Found {
                address,
                provenance: Provenance::Host,
            }
        }
    }

    /// `victory-probe-dll.dll`, which the probe imports and the build puts
    /// beside it: mapped, bound and started (`DllMain`, TLS callback) once,
    /// as the loader does before the executable's first thread.
    fn title_dlls() -> &'static [&'static TitleDll] {
        static DLLS: OnceLock<Vec<&'static TitleDll>> = OnceLock::new();
        DLLS.get_or_init(|| {
            let info = victory_pe::ImageInfo::parse(&probe_bytes()).unwrap();
            let dir = probe_exe().parent().unwrap();
            let dlls = dll::map_title_dlls(&info, dir, &|_| true).unwrap();
            assert_eq!(dlls.len(), 1, "the probe imports one title DLL");
            let resolver = WithTitleDlls {
                inner: &ProbeResolver,
            };
            for d in &dlls {
                let report =
                    native::bind_imports(&d.image, &resolver, UnimplementedPolicy::Trap).unwrap();
                assert!(report.missing.is_empty(), "{:?}", report.missing);
                d.image.finalize().unwrap();
            }
            let started = dlls.clone();
            std::thread::spawn(move || {
                for d in started {
                    // SAFETY: the probe's own DLL, bound and finalized above.
                    assert!(unsafe { native::attach_dll(&d.image, 1, 1) });
                    native::register_dll_thread_notices(&d.image);
                }
            })
            .join()
            .unwrap();
            dlls
        })
    }

    /// Maps (at another base, or the preferred one), registers TLS, binds and
    /// finalizes the probe.
    fn load_with(
        relocated: bool,
        policy: UnimplementedPolicy,
        map: MapFn,
    ) -> (&'static NativeImage, usize) {
        title_dlls();
        let image = if relocated {
            map_elsewhere_with(&probe_bytes(), map).0
        } else {
            map(&probe_bytes(), None).unwrap()
        };
        if let Some(tls) = image.tls() {
            teb::register_tls(tls);
        }
        let report =
            native::bind_imports(&image, &WithTitleDlls { inner: &ProbeResolver }, policy).unwrap();
        // The network, media, audio, file, sync and CRT imports wait for
        // victory-hle on macOS (L3 N2): bound to stubs, never called here.
        assert!(
            report.missing.iter().any(|m| m.symbol == "ProbeNotImplemented"),
            "{:?}",
            report.missing
        );
        assert!(report.host >= 4, "{report:?}");
        // Its imports of the title's DLL come from the DLL itself.
        assert_eq!(report.title, 9, "{report:?}");
        image.finalize().unwrap();
        native::register_thread_callbacks(&image);
        let missing = image.export("probe_missing").unwrap();
        (Box::leak(Box::new(image)), missing)
    }

    fn load(relocated: bool, policy: UnimplementedPolicy) -> (&'static NativeImage, usize) {
        load_with(relocated, policy, NativeImage::map)
    }

    /// Runs one of the probe's functions on a fresh thread (so its own TEB)
    /// and returns what it returned.
    fn run_in(image: &'static NativeImage, export: &str, arg: u64) -> u64 {
        let f = image.export(export).unwrap();
        std::thread::spawn(move || {
            // SAFETY: a function of the probe taking one argument.
            unsafe { call_win64(f, &[arg]) }
        })
        .join()
        .unwrap()
    }

    fn run_probe(export: &str, arg: u64) -> u32 {
        run_in(load(true, UnimplementedPolicy::Trap).0, export, arg) as u32
    }

    #[track_caller]
    fn assert_all(result: u32, all: u32, what: &str) {
        assert_eq!(result, all, "{what}: missing bits {:#06x}", all & !result);
    }

    #[test]
    fn the_probe_runs_under_rosetta_and_passes_every_check() {
        let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (image, _) = load(false, UnimplementedPolicy::Trap);
        // SAFETY: the probe is our own code; imports are bound.
        let result = unsafe { native::run_entry(image) }.unwrap();
        assert_eq!(
            result,
            PROBE_ALL,
            "failed checks (bit set = passed): {result:#06x}, missing {:#06x}",
            PROBE_ALL & !result
        );
        assert!(CALLBACKS.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    fn the_probe_also_runs_relocated() {
        let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (image, _) = load(true, UnimplementedPolicy::Trap);
        assert_ne!(image.base(), image.info().image_base as usize);
        // SAFETY: as above.
        let result = unsafe { native::run_entry(image) }.unwrap();
        assert_eq!(result, PROBE_ALL, "missing {:#06x}", PROBE_ALL & !result);
    }

    #[test]
    fn exceptions_reach_seh_scopes_and_vectored_handlers() {
        // The probe's vectored handler hears every thread's exceptions.
        let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert_all(run_probe("probe_seh", 0), 0x1_FFFF, "probe_seh");
    }

    /// The DLL the title ships: its `DllMain` and TLS callback ran in order
    /// before the title's code, its static TLS is per thread, threads are
    /// announced to it, an exception raised in it unwinds through its own
    /// `__finally` to a handler in the executable (and the other way round),
    /// and the title finds it by name.
    #[test]
    fn a_title_dll_has_its_own_main_tls_unwinding_and_name() {
        let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert_all(run_probe("probe_dll", 0), 0xFFF, "probe_dll");
    }

    #[test]
    fn an_unimplemented_import_returns_zero_when_asked_to() {
        let (_, missing) = load(false, UnimplementedPolicy::ReturnZero);
        // SAFETY: a function of one argument in the bound probe.
        assert_eq!(unsafe { call_win64(missing, &[0]) }, 0);
    }

    /// The bridge keeps what the Windows ABI makes the callee keep: here a
    /// host function that clobbers `rdi`, `rsi` and `xmm6` (free to it under
    /// System V) is called from Windows-ABI code that expects them back.
    #[test]
    fn the_bridge_preserves_windows_callee_saved_registers() {
        extern "C" fn clobber() -> u64 {
            // SAFETY: clobbers registers the System V ABI lets us.
            unsafe {
                std::arch::asm!(
                    "mov rdi, 0x1111",
                    "mov rsi, 0x2222",
                    "pxor xmm6, xmm6",
                    out("rdi") _, out("rsi") _, out("xmm6") _,
                );
            }
            5
        }
        let stub = {
            let mut block = native::bridge::StubBlock::new(1).unwrap();
            let s = block.emit(clobber as *const () as usize, 0, false).unwrap();
            block.seal().unwrap();
            s
        };
        // Title-style code: set rdi, rsi, xmm6, call through the bridge stub,
        // and return their sum if they survived. Machine code, because it
        // must follow the Windows ABI.
        let mut code: Vec<u8> = vec![
            0x57, // push rdi
            0x56, // push rsi
            0x48, 0x83, 0xEC, 0x28, // sub rsp, 40 (shadow space + alignment)
            0x48, 0xBF, 0x11, 0, 0, 0, 0, 0, 0, 0, // mov rdi, 0x11
            0x48, 0xBE, 0x22, 0, 0, 0, 0, 0, 0, 0, // mov rsi, 0x22
            0xB8, 0x33, 0, 0, 0, // mov eax, 0x33
            0x66, 0x48, 0x0F, 0x6E, 0xF0, // movq xmm6, rax
            0x48, 0xB8, // mov rax, stub
        ];
        code.extend((stub as u64).to_le_bytes());
        code.extend([
            0xFF, 0xD0, // call rax
            0x48, 0x8D, 0x04, 0x37, // lea rax, [rdi + rsi]
            0x66, 0x48, 0x0F, 0x7E, 0xF1, // movq rcx, xmm6
            0x48, 0x01, 0xC8, // add rax, rcx
            0x48, 0x83, 0xC4, 0x28, // add rsp, 40
            0x5E, // pop rsi
            0x5F, // pop rdi
            0xC3, // ret
        ]);
        let page = mem::page_size();
        // SAFETY: our own page, written then made executable.
        let f = unsafe {
            let p = mem::alloc(None, page, Protect::READ_WRITE).unwrap();
            std::ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
            mem::protect(p, page, Protect::READ_EXECUTE).unwrap();
            p as usize
        };
        // SAFETY: the code above follows the Windows ABI.
        let sum = unsafe { call_win64(f, &[]) };
        assert_eq!(sum, 0x11 + 0x22 + 0x33);
    }

    // ---- L3 N1: Rosetta's masked stores and console-only instructions ----

    /// Whether this process runs under Rosetta (`sysctl.proc_translated`).
    fn translated() -> bool {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const u8,
                old: *mut i32,
                len: *mut usize,
                new: *const u8,
                new_len: usize,
            ) -> i32;
        }
        let (mut v, mut len) = (0i32, 4usize);
        // SAFETY: a NUL-terminated name and an int-sized out buffer.
        let r = unsafe {
            sysctlbyname(
                c"sysctl.proc_translated".as_ptr().cast(),
                &mut v,
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        r == 0 && v == 1
    }

    const INCREMENTS: u64 = 2_000_000;

    /// With the loader's patch, no increment of a lane a concurrent masked
    /// store leaves off is lost (both `vpmaskmovd` and `vmaskmovps`).
    #[test]
    fn patched_masked_stores_lose_no_concurrent_updates() {
        let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (image, _) = load(true, UnimplementedPolicy::Trap);
        for (ps, name) in [(0, "vpmaskmovd"), (1, "vmaskmovps")] {
            let lost = run_in(image, "probe_masked", (INCREMENTS << 32) | ps) as u32;
            eprintln!("patched {name}: {lost} of {INCREMENTS} increments lost");
            assert_eq!(lost, 0, "{name}: increments lost with the patch");
        }
    }

    /// Without it, under Rosetta, the masked store's read-modify-write
    /// undoes increments: what the patch is for (`+0x4dac5bf`).
    #[test]
    fn unpatched_masked_stores_lose_updates_under_rosetta() {
        let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (image, _) =
            load_with(true, UnimplementedPolicy::Trap, NativeImage::map_without_patches);
        for (ps, name) in [(0, "vpmaskmovd"), (1, "vmaskmovps")] {
            let lost = run_in(image, "probe_masked", (INCREMENTS << 32) | ps) as u32;
            assert!(lost < 0xFFFF_FFF0, "{name}: the probe failed ({lost:#x})");
            eprintln!("unpatched {name}: {lost} of {INCREMENTS} increments lost");
            if translated() {
                assert!(lost > 0, "{name}: Rosetta no longer loses masked-off lanes?");
            }
        }
    }

    /// `clzero` (alone and as the title's loop), `monitorx` and `mwaitx` run;
    /// each site traps once at most, and the patched ones never again.
    #[test]
    fn console_instructions_are_emulated_then_patched() {
        let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (image, _) = load(true, UnimplementedPolicy::Trap);
        let (traps0, patched0, refused0) = native::console::stats();
        assert_all(run_in(image, "probe_console", 0) as u32, 0x7F, "probe_console");
        let (traps1, patched1, refused1) = native::console::stats();
        eprintln!(
            "console sites: {} traps, {} patched, {} left trapping",
            traps1 - traps0,
            patched1 - patched0,
            refused1 - refused0
        );
        // clzero, the clzero loop, monitorx, mwaitx: four sites.
        assert_eq!(traps1 - traps0, 4, "each site trapped once");
        // The loop (a jump to a trampoline) and monitorx/mwaitx (rewritten in
        // place) are always patchable; a lone clzero needs function padding
        // near it, which the compiler may not leave.
        assert!(patched1 - patched0 >= 3);
        // Again: a site left trapping is emulated in the signal handler, not
        // here, and the results are the same.
        assert_all(run_in(image, "probe_console", 0) as u32, 0x7F, "probe_console again");
        assert_eq!(native::console::stats().0, traps1, "no patched site trapped again");
    }

    /// What one title-to-host call costs (two GS base switches through the
    /// `thread_fast_set_cthread_self` machdep call, plus the bridge), and a
    /// host-to-title call. Prints; asserts only that it ran.
    #[test]
    fn the_gs_swap_cost_is_measured() {
        let (image, _) = load(true, UnimplementedPolicy::Trap);
        let n = 200_000u64;
        run_in(image, "probe_gs_cost", 1000);
        let t = Instant::now();
        let sum = run_in(image, "probe_gs_cost", n);
        let per_call = t.elapsed().as_nanos() as f64 / n as f64;
        assert_eq!(sum, n / 2);
        eprintln!(
            "title-to-host call through the bridge: {per_call:.0} ns (translated: {})",
            translated()
        );
        let f = image.export("probe_gs_cost").unwrap();
        let m = 20_000u64;
        let t = Instant::now();
        std::thread::spawn(move || {
            for _ in 0..m {
                // SAFETY: zero iterations: returns at once.
                unsafe { call_win64(f, &[0]) };
            }
        })
        .join()
        .unwrap();
        let back = t.elapsed().as_nanos() as f64 / m as f64;
        eprintln!("host-to-title call (call_win64): {back:.0} ns");
    }
}
