//! Does a residency-set commit wait for a pipeline compile running on
//! another thread? (2026-11-29: five game runs stuck > 8 s in
//! `commit_all` at 3D entry whenever entry got faster; mesh pipelines were
//! compiling at the time.) Measures one commit alone and one while a slow
//! compile runs; prints both, asserts nothing about the outcome.

use std::time::{Duration, Instant};

use crate::{Device, Pool, ResidencySet};

/// A compute kernel the compiler needs seconds for: a long unrolled chain
/// of dependent math with data-dependent branches.
fn slow_kernel(steps: usize) -> String {
    let mut s = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\nkernel void slow(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n float a = float(i), b = 1.0;\n",
    );
    for k in 0..steps {
        s.push_str(&format!(
            " a = fma(a, {:.3}, b); if (a > {k}.0) {{ b = sin(a) * cos(b + {k}.5); }} else {{ b = sqrt(abs(a - b)) + {:.3}; }}\n",
            1.0 + (k % 7) as f32 * 0.001,
            (k % 5) as f32 * 0.25,
        ));
    }
    s.push_str(" o[i] = a + b;\n}\n");
    s
}

fn buffers(device: &Device, n: usize, bytes: usize) -> Vec<crate::Buffer> {
    let zero = vec![0u8; bytes];
    (0..n).map(|_| device.shared_buffer_mapped(&zero).expect("buffer").0).collect()
}

fn commit_new(device: &Device, bufs: &[crate::Buffer]) -> Duration {
    let set = ResidencySet::new(device, bufs.len() as u64).expect("residency set");
    let handles: Vec<_> = bufs.iter().map(|b| b.handle()).collect();
    set.add(&handles);
    let t = Instant::now();
    set.commit();
    t.elapsed()
}

#[test]
#[ignore = "requires Metal"]
fn residency_commit_during_a_pipeline_compile() {
    let _pool = Pool::new();
    let device = Device::first().expect("device");
    let steps: usize = std::env::var("LOCK_TEST_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1500);
    let n: usize = std::env::var("LOCK_TEST_BUFFERS").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let source = slow_kernel(steps);

    // The compile alone.
    let t = Instant::now();
    device.compute_pipeline_msl(&source, "slow").expect("compile");
    let compile_alone = t.elapsed();
    println!("LOCK step compile_alone_ms={}", compile_alone.as_millis());
    // A commit alone (4 MiB buffers).
    let alone = commit_new(&device, &buffers(&device, n, 4 << 20));
    println!("LOCK step commit_alone_ms={}", alone.as_millis());

    // A commit while a fresh compile (another source: no cache hit) runs.
    let other = slow_kernel(steps).replace("b = 1.0", "b = 2.0");
    let dev2 = device.clone();
    let compiling = std::thread::spawn(move || {
        let _pool = Pool::new();
        let t = Instant::now();
        dev2.compute_pipeline_msl(&other, "slow").expect("compile");
        t.elapsed()
    });
    std::thread::sleep(Duration::from_millis(300));
    let bufs = buffers(&device, n, 4 << 20);
    let started = Instant::now();
    let during = commit_new(&device, &bufs);
    let commit_end = started.elapsed();
    let compile_during = compiling.join().expect("compile thread");
    println!(
        "LOCK compile_alone_ms={} commit_alone_ms={} commit_during_ms={} commit_returned_after_ms={} compile_during_ms={} buffers={n} mb={}",
        compile_alone.as_millis(),
        alone.as_millis(),
        during.as_millis(),
        commit_end.as_millis(),
        compile_during.as_millis(),
        n * 4
    );
}

/// Wiring no-copy buffers over memory the process never touched (as title
/// memory freshly mapped at 3D entry) against touched memory: is the commit
/// itself what takes seconds?
#[test]
#[ignore = "requires Metal"]
fn residency_commit_of_untouched_no_copy_memory() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let _pool = Pool::new();
    let device = Device::first().expect("device");
    let mb: usize = std::env::var("LOCK_TEST_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let piece = 16usize << 20;
    let pieces = mb * (1 << 20) / piece;
    for touched in [false, true] {
        // SAFETY: a fresh private allocation, released below after its
        // buffers are gone.
        let base = unsafe { VirtualAlloc(std::ptr::null(), pieces * piece, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!base.is_null());
        if touched {
            // SAFETY: committed above.
            unsafe { std::ptr::write_bytes(base.cast::<u8>(), 1, pieces * piece) };
        }
        let t = Instant::now();
        // SAFETY: the memory outlives the buffers (dropped before VirtualFree).
        let bufs: Vec<_> = (0..pieces).map(|k| unsafe { device.wrap(base.cast::<u8>().add(k * piece).cast(), piece as u64) }.expect("wrap")).collect();
        let wrap_ms = t.elapsed().as_millis();
        let commit = commit_new(&device, &bufs);
        println!("LOCK untouched_test touched={touched} mb={mb} pieces={pieces} wrap_ms={wrap_ms} commit_ms={}", commit.as_millis());
        drop(bufs);
        // SAFETY: allocated above, no buffer left.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }
}

/// Pipelines made from several threads at once into one binary archive,
/// then saved: the 11-29 game runs failed every save ("cannot pack ...
/// missing 'vertex' stage in pipeline no. N") while a one-thread replay of
/// the same 783 pipelines saved fine.
#[test]
#[ignore = "requires Metal; LOCK_TEST_ARCHIVE=<Z: path of a scratch archive>"]
fn archive_adds_from_several_threads_then_save() {
    let Some(path) = std::env::var_os("LOCK_TEST_ARCHIVE") else { return };
    let _pool = Pool::new();
    let device = Device::first().expect("device");
    let path = std::path::PathBuf::from(path);
    let _ = std::fs::remove_file(&path);
    let (archive, _) = crate::archive::PipelineArchive::open(&device, &path).expect("archive");
    crate::archive::install(Some(std::sync::Arc::new(archive)));
    let threads: usize = std::env::var("LOCK_TEST_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let each: usize = std::env::var("LOCK_TEST_EACH").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let device = device.clone();
            std::thread::spawn(move || {
                let _pool = Pool::new();
                for k in 0..each {
                    let src = format!(
                        "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ o[i] = sin(float(i) * {t}.{k}) + {k}.0; }}\n"
                    );
                    let lib = device.library_msl(&src).expect("library");
                    device.compute_pipeline_from_library(&lib, "k").expect("pipeline");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("thread");
    }
    let a = crate::archive::installed().expect("installed");
    let saved = a.save();
    println!("LOCK archive threads={threads} each={each} stats={:?} save={saved:?}", a.stats());
    crate::archive::install(None);
}
