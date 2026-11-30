//! The native macOS host end to end, with no game data: a freestanding PE
//! (tests/fixtures/native-probe, built by tools/macos/build-native-probe.sh)
//! is mapped into this process, relocated, bound against victory-hle's
//! registry and run, under Rosetta when the test binary is x86-64.
//!
//! From LakshanSivakumar/Native-Victory-macOS 2681728
//! `crates/victory-hle/tests/native_probe.rs`, GPL-3.0. MetalVI: the checks
//! that need victory-hle's POSIX host (threads and suspension, sync, files,
//! network refusal and audio, the CRT, forwarders, system modules, HLE method
//! tables); the loader-only ones (`probe_main`, SEH, the title DLL, masked
//! stores, console instructions) are in victory-loader's `native_probe.rs`.
//! The D3D12 device check waits for victory-gpu's object bridge.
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

/// Maps the probe at an address nothing is mapped at (found, not assumed:
/// where a process keeps its own mappings differs between x86-64 and arm64
/// hosts), and returns that address too.
fn map_elsewhere(bytes: &[u8]) -> (NativeImage, usize) {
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
        if let Ok(image) = NativeImage::map(bytes, Some(at)) {
            return (image, at);
        }
    }
    panic!("no free address to map the probe at");
}

fn probe_bytes() -> Vec<u8> {
    std::fs::read(probe_exe()).expect("reading the probe")
}

#[cfg(target_arch = "x86_64")]
mod run {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use victory_hle::HleResolver;
    use victory_loader::native::dll::{self, TitleDll, WithTitleDlls};
    use victory_loader::native::{self, call_win64, declare_win64, teb};
    use victory_loader::{ImportResolver, Provenance, Resolution, UnimplementedPolicy};
    use victory_pe::ImportSymbol;

    /// Every check in probe.c passed.
    const PROBE_ALL: u32 = 0xFFFF;

    // The test's own "DLL": `victory-probe-host.dll`.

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
    /// A process has one main image (the PEB names it), so runs take turns.
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    extern "C" fn probe_nothing(x: u64) -> u64 {
        x & 1
    }

    extern "C" fn probe_call(callback: usize, a: u64, b: u64) -> u64 {
        CALLBACKS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the probe passes one of its own functions of two arguments.
        unsafe { call_win64(callback, &[a, b]) }
    }

    struct ProbeResolver(HleResolver);

    impl ImportResolver for ProbeResolver {
        fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
            if !dll.eq_ignore_ascii_case("victory-probe-host.dll") {
                return self.0.resolve(dll, symbol);
            }
            let address = match symbol.to_string().as_str() {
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
        static DLLS: std::sync::OnceLock<Vec<&'static TitleDll>> = std::sync::OnceLock::new();
        DLLS.get_or_init(|| {
            let info = victory_pe::ImageInfo::parse(&probe_bytes()).unwrap();
            let dir = probe_exe().parent().unwrap();
            let dlls = dll::map_title_dlls(&info, dir, &|_| true).unwrap();
            assert_eq!(dlls.len(), 1, "the probe imports one title DLL");
            let hle = HleResolver::default();
            let resolver = WithTitleDlls { inner: &hle };
            for d in &dlls {
                let report =
                    native::bind_imports(&d.image, &resolver, UnimplementedPolicy::Trap).unwrap();
                assert!(report.missing.is_empty(), "{:?}", report.missing);
                d.image.finalize().unwrap();
                victory_hle::runtime::set_image_path(d.image.base(), &d.path);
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

    /// Maps, registers TLS, binds and finalizes the probe.
    fn load(relocated: bool, policy: UnimplementedPolicy) -> (&'static NativeImage, usize) {
        title_dlls();
        let image = if relocated {
            map_elsewhere(&probe_bytes()).0
        } else {
            NativeImage::map(&probe_bytes(), None).unwrap()
        };
        if let Some(tls) = image.tls() {
            teb::register_tls(tls);
        }
        let probe = ProbeResolver(HleResolver::default());
        let report = native::bind_imports(&image, &WithTitleDlls { inner: &probe }, policy).unwrap();
        // Everything but the one import nobody implements is bound.
        assert_eq!(report.missing.len(), 1, "{:?}", report.missing);
        assert_eq!(report.missing[0].symbol, "ProbeNotImplemented");
        assert!(report.hle >= 1 && report.host >= 10, "{report:?}");
        // Its imports of the title's DLL come from the DLL itself.
        assert_eq!(report.title, 9, "{report:?}");
        image.finalize().unwrap();
        native::register_thread_callbacks(&image);
        let missing = image.export("probe_missing").unwrap();
        (Box::leak(Box::new(image)), missing)
    }

    /// Runs one of the probe's check functions on a fresh thread (so its
    /// own TEB), and returns the bits it set.
    fn run_probe(export: &str, arg: u64) -> u32 {
        let (image, _) = load(true, UnimplementedPolicy::Trap);
        let f = image.export(export).unwrap();
        std::thread::spawn(move || {
            // SAFETY: a function of the probe taking one argument.
            unsafe { call_win64(f, &[arg]) as u32 }
        })
        .join()
        .unwrap()
    }

    #[track_caller]
    fn assert_all(result: u32, all: u32, what: &str) {
        assert_eq!(result, all, "{what}: missing bits {:#06x}", all & !result);
    }

    #[test]
    fn threads_notices_suspension_and_context() {
        assert_all(run_probe("probe_threads", 0), 0xFF, "probe_threads");
    }

    #[test]
    fn waits_critical_sections_srw_locks_and_condition_variables() {
        // Bits 8 and up of probe_threads' enum belong to probe_sync.
        assert_all(run_probe("probe_sync", 0) >> 8, 0x7FFFF >> 8, "probe_sync");
    }

    #[test]
    fn files_open_read_seek_find_and_write() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("hello.txt"), "hello, victory\n").unwrap();
        let wide: Vec<u16> = dir
            .path()
            .to_str()
            .unwrap()
            .encode_utf16()
            .chain([0])
            .collect();
        let result = run_probe("probe_files", wide.as_ptr() as u64);
        assert_all(result, 0x3FF, "probe_files");
        assert_eq!(
            std::fs::read(dir.path().join("written.bin")).unwrap(),
            b"abcd"
        );
    }

    /// Winsock by ordinal (a loopback echo, off-machine refused), WinHTTP set
    /// up and never sent, Media Foundation making nothing, and XAudio2
    /// ordinal 1 played through COM vtables of host stubs, under Rosetta.
    #[test]
    fn network_media_and_audio_imports_work() {
        assert_all(run_probe("probe_netaudio", 0), 0xFFF, "probe_netaudio");
    }

    #[test]
    fn the_c_runtime_serves_a_title_that_links_it() {
        // The probe imports `ucrtbase.dll` and `api-ms-win-crt-math-l1-1-0.dll`:
        // strings, math (doubles in xmm registers), printf and scanf over a
        // `va_list`, qsort with a title comparator, files, heap, time,
        // initializer and exit tables, signals, threads and errno.
        let dir = tempfile::tempdir().unwrap();
        let path: Vec<u8> = dir.path().to_str().unwrap().bytes().chain([0]).collect();
        let result = run_probe("probe_ucrt", path.as_ptr() as u64);
        assert_all(result, 0x1FFFF, "probe_ucrt");
        assert!(
            !dir.path().join("ucrt.bin").exists(),
            "the probe removes its file"
        );
    }

    #[test]
    fn get_proc_address_follows_title_forwarders() {
        assert_all(run_probe("probe_forwarders", 0), 0x3F, "probe_forwarders");
    }

    /// A title's start-up asks for `kernel32.dll` and an API set by name and
    /// looks functions up in them: both answer with a stable handle, a
    /// callable entry (called here through the pointer) and NULL with
    /// `ERROR_PROC_NOT_FOUND` for an unknown name.
    #[test]
    fn system_dll_handles_resolve_functions_through_the_binder() {
        assert_all(run_probe("probe_modules", 0), 0x7FF, "probe_modules");
    }

    /// An HLE object the title got from `QueryApiImpl` is called through its
    /// method table from title code (every slot a bridge stub, `this` still
    /// the object), a slot past the table's end answers `E_NOTIMPL`, and our
    /// runtime calls a title callback back with GS = the TEB.
    #[test]
    fn hle_objects_are_callable_through_their_method_tables() {
        let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        assert_all(run_probe("probe_vtable", 0), 0x1FF, "probe_vtable");
    }
}
