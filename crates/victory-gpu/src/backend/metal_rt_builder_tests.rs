//! A stage of the title's ray-tracing structure builder (`XboxBvhBuilder`)
//! run on Metal as the game runs it: translated with the Metal settings,
//! converted by MSC, its root views (from the spilled user-data table) bound
//! as one-view tables, dispatched through `MetalBackend::run`, and compared
//! with a CPU reference.
//!
//! The container is the title's, so it is read from outside the repository:
//! `VICTORY_RT_PREFIX_SUM=<path of PrefixSum256's .cdxil>` (a wave64 program:
//! each thread takes four counts, a 64-lane scan by `ds_swizzle` and
//! `v_readlane` turns them into an exclusive prefix sum written back in
//! place, and with bit 0 of its constant set lane 63 stores the group's
//! total at `u1 + 4 * group`). The test is ignored without it.

use super::*;
use victory_metal::ir::DescriptorEntry;
use victory_shader::native::RootType;

/// Runs a PrefixSum-shaped builder program over `groups` groups of 256
/// counts; returns (counts after, totals).
fn run_prefix_sum(backend: &MetalBackend, shader: &victory_shader::emit::HostShader, counts: &[u32], groups: u64, flag: u32) -> (Vec<u32>, Vec<u32>, f64) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const BYTES: usize = 64 << 10;
    let alloc = || {
        // SAFETY: a fresh zeroed allocation, never freed (test).
        let mem = unsafe { VirtualAlloc(std::ptr::null(), BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mem.is_null());
        // SAFETY: as above.
        let buffer = unsafe { backend.device.wrap(mem, BYTES as u64) }.unwrap();
        (mem.cast::<u32>(), buffer)
    };
    let (data, data_buf) = alloc();
    let (totals, totals_buf) = alloc();
    // SAFETY: BYTES is more than the counts.
    unsafe { std::ptr::copy_nonoverlapping(counts.as_ptr(), data, counts.len()) };
    // SAFETY: as above; totals start as a marker.
    unsafe { std::slice::from_raw_parts_mut(totals, 64).fill(0xdead_beef) };
    let (heap_mem, heap) = alloc();
    let _ = heap_mem;
    backend.chunks().residency().add(&[data_buf.handle(), totals_buf.handle(), heap.handle()]);
    backend.chunks().residency().commit();
    let (pso, conv) = backend.device.compute_pipeline_dxil(&shader.dxil, &root_params(shader), &static_samplers(shader)).unwrap();
    let mp = Arc::new(MetalCompute {
        cost_ns: Default::default(),
        name: "rt builder PrefixSum256".to_owned(),
        pso,
        threadgroup: conv.threadgroup.map(u64::from),
        top_level: conv.top_level.clone(),
    });
    let mut top = conv.top_level.clone();
    let mut tables = Vec::new();
    for (i, r) in root_layout(shader).into_iter().enumerate() {
        match r {
            RootSlot::Constants(n) => {
                let mut words = vec![0u32; n as usize];
                for u in &shader.user_data {
                    let value = match (u.root, u.slot, u.dword) {
                        (RootType::Constants, 2, 0) => flag,
                        (RootType::Descriptor, 0, d) => (data_buf.gpu_address >> (32 * d)) as u32,
                        (RootType::Descriptor, 1, d) => (totals_buf.gpu_address >> (32 * d)) as u32,
                        other => panic!("unexpected user data {other:?}"),
                    };
                    words[u.index as usize] = value;
                }
                assert!(top.set_constants(victory_shader::emit::USER_DATA_SPACE, 0, &words));
            }
            RootSlot::TableUav(0) => tables.push((top.offset_of(i).unwrap(), DescriptorEntry::buffer(data_buf.gpu_address, BYTES as u64))),
            RootSlot::TableUav(1) => tables.push((top.offset_of(i).unwrap(), DescriptorEntry::buffer(totals_buf.gpu_address, BYTES as u64))),
            RootSlot::Uav(s) if s == victory_shader::emit::SLOT_DIAG => assert!(top.set_u64(i, diag::gpu(backend))),
            other => panic!("unexpected root slot {other:?}"),
        }
    }
    let op = Arc::new(MetalOp::Dispatch(MetalCmd {
        pso: mp,
        heap: Some(heap.clone()),
        sampler_heap: Some(heap.clone()),
        top: top.bytes,
        groups: [groups, 1, 1],
        tables,
        loop_counts: None,
        after_barrier: true,
    }));
    assert!(backend.run(&[op]), "submission failed");
    let ms = diag::LAST_GPU_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
    // SAFETY: the GPU work is done (run waits).
    let after = unsafe { std::slice::from_raw_parts(data, counts.len()) }.to_vec();
    // SAFETY: as above.
    let sums = unsafe { std::slice::from_raw_parts(totals, groups as usize + 1) }.to_vec();
    (after, sums, ms)
}

/// The exclusive prefix sum of each run of 256 counts, and each run's total.
fn prefix_sum_reference(counts: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut out = Vec::with_capacity(counts.len());
    let mut totals = Vec::new();
    for group in counts.chunks(256) {
        let mut sum = 0u32;
        for &c in group {
            out.push(sum);
            sum = sum.wrapping_add(c);
        }
        totals.push(sum);
    }
    (out, totals)
}

#[test]
fn prefix_sum_reference_is_exclusive() {
    let counts: Vec<u32> = (0..512).map(|i| i % 3).collect();
    let (out, totals) = prefix_sum_reference(&counts);
    assert_eq!(&out[..4], &[0, 0, 1, 3]);
    assert_eq!(out[256], 0);
    assert_eq!(totals[0], (0..256).map(|i| i % 3).sum::<u32>());
}

#[test]
#[ignore]
fn builder_prefix_sum_runs_on_metal_as_on_the_console() {
    let Some(path) = std::env::var_os("VICTORY_RT_PREFIX_SUM") else {
        println!("VICTORY_RT_PREFIX_SUM not set: nothing to run");
        return;
    };
    let _pool = victory_metal::Pool::new();
    let backend = MetalBackend::new().unwrap();
    victory_shader::emit::set_metal_host();
    let bytes = crate::read_file(std::path::Path::new(&path)).unwrap();
    let shader = victory_shader::emit::translate(&bytes).unwrap();
    println!("user data {:?}", shader.user_data.iter().map(|u| (u.index, u.root, u.slot, u.dword)).collect::<Vec<_>>());
    println!("root layout {:?}", root_layout(&shader));
    const GROUPS: u64 = 7;
    // Counts that use the whole word now and then (wrapping sums).
    let mut x = 0x1234_5678u32;
    let counts: Vec<u32> = (0..GROUPS as usize * 256)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if i % 97 == 5 { x } else { x % 1000 }
        })
        .collect();
    let (want, want_totals) = prefix_sum_reference(&counts);
    for flag in [1u32, 0] {
        let (got, totals, ms) = run_prefix_sum(&backend, &shader, &counts, GROUPS, flag);
        let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("flag {flag}: {wrong} of {} sums differ, GPU {ms:.3} ms; totals {:?}", got.len(), &totals[..GROUPS as usize]);
        assert_eq!(wrong, 0, "first sums {:?} want {:?}", &got[..8], &want[..8]);
        if flag == 1 {
            assert_eq!(&totals[..GROUPS as usize], &want_totals[..]);
        } else {
            assert!(totals[..GROUPS as usize].iter().all(|&t| t == 0xdead_beef), "totals written without the flag");
        }
        // Past the last group: untouched.
        assert_eq!(totals[GROUPS as usize], 0xdead_beef);
    }
}
