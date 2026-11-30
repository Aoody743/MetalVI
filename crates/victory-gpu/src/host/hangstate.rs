//! For the report of a stall (`crate::hangwatch`): which of the host's locks
//! are held, and where its queues stand.
//!
//! A lock is tried, never waited for: the thread that holds one may be the
//! one that stands, and the report must come out all the same. [`held`]
//! calls nothing of the host's D3D12; [`fences`] does, and so comes last.

use std::fmt::Display;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, TryLockError};

use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

use super::{
    CANARY_STATS, FINISHED, GPU_CANARY, HOST, LINE, Late, MARKS, PRESENT_QUEUE_STATS, QUEUE_GRAVE,
    RETIRED, STARTED, WORK_WAIT, present_queue,
};

/// A line for the lock `name`: `HELD`, or free with what `says` reads
/// behind it (a lock a panicking thread left is free).
fn tried<T, S: Display>(name: &str, lock: &Mutex<T>, says: impl FnOnce(&T) -> S) -> String {
    let free = |how: &str, guarded: &T| {
        let says = says(guarded).to_string();
        if says.is_empty() {
            format!("{name}: {how}")
        } else {
            format!("{name}: {how}; {says}")
        }
    };
    match lock.try_lock() {
        Ok(guarded) => free("free", &guarded),
        Err(TryLockError::Poisoned(guarded)) => {
            free("free (a thread panicked under it)", &guarded.into_inner())
        }
        Err(TryLockError::WouldBlock) => format!("{name}: HELD"),
    }
}

/// The locks, each tried once, and the counts kept beside them.
pub(crate) fn held() -> Vec<String> {
    let mut lines = vec![format!(
        "submissions started {} finished {}; work queues replaced {} (canaries lost {}); present queues replaced {} (copies lost {})",
        STARTED.load(Relaxed),
        FINISHED.load(Relaxed),
        CANARY_STATS[1].load(Relaxed),
        CANARY_STATS[0].load(Relaxed),
        PRESENT_QUEUE_STATS[1].load(Relaxed),
        PRESENT_QUEUE_STATS[0].load(Relaxed),
    )];
    // (Not `host()`: a report makes no device.)
    match HOST.get().and_then(Option::as_ref) {
        Some(host) => {
            lines.push(format!(
                "work queue generation {}",
                host.queue_gen.load(Relaxed)
            ));
            lines.push(tried(
                "Host::submitted (the submission lock)",
                &host.submitted,
                |sent| format!("the last value signalled on the work fence is {sent}"),
            ));
            lines.push(tried("Host::queue", &host.queue, |_| ""));
            lines.push(tried("Host::fence", &host.fence, |_| ""));
            lines.push(tried("Host::presenter", &host.presenter, |presenter| match presenter {
                None => "no swap chain yet".to_string(),
                Some(p) => format!(
                    "swap chain {}x{} made on work queue generation {}, {} present lists sent ahead (flown as {:?}), {}",
                    p.width,
                    p.height,
                    p.queue_gen,
                    p.ahead.len(),
                    p.ahead.iter().map(|a| a.1).collect::<Vec<_>>(),
                    match &p.pq {
                        Some(pq) => format!("a present queue told to signal up to {}", pq.sent()),
                        None => "no present queue".to_string(),
                    }
                ),
            }));
        }
        None => lines.push("no host device yet".to_string()),
    }
    lines.push(tried("LINE (flights in the air)", &LINE, |line| {
        let flights: Vec<u64> = line.line.iter().filter_map(|l| if let Late::Run(f) = l { Some(f.fence) } else { None }).collect();
        format!(
            "{} flights of {} host lists, their fence values {:?}, the last signal to come {}, {} writes and signals behind them, settling {}",
            flights.len(),
            line.lists,
            flights,
            line.target,
            line.line.len() - flights.len(),
            line.settling
        )
    }));
    lines.push(tried("MARKS", &MARKS, |marks| match marks {
        Some(Some(marks)) => format!("{} marker slots taken", marks.in_air),
        _ => "none made".to_string(),
    }));
    lines.push(tried("RETIRED", &RETIRED, |retired| {
        format!("{} host objects wait for a submission", retired.len())
    }));
    lines.push(tried("GPU_CANARY", &GPU_CANARY, |canary| match canary {
        Some(Some(canary)) => format!("canary {} sent, dead {}", canary.seq, canary.dead),
        _ => "none made".to_string(),
    }));
    lines.push(tried("QUEUE_GRAVE", &QUEUE_GRAVE, |grave| {
        format!("{} replaced queues kept", grave.len())
    }));
    lines.push(tried("WORK_WAIT", &WORK_WAIT, |(copy, on_gen)| {
        format!(
            "the work queue was last told to wait for present copy {copy}, on generation {on_gen}"
        )
    }));
    lines.push(match present_queue::sends_tried() {
        Some(sends) => format!("SENDS: free; {sends} present copies remembered"),
        None => "SENDS: HELD".to_string(),
    });
    lines
}

/// Where the fences stand: asked of the host's D3D12, outside our locks
/// (each fence is taken out of its lock first, if that is free).
pub(crate) fn fences() -> Vec<String> {
    let Some(host) = HOST.get().and_then(Option::as_ref) else {
        return Vec::new();
    };
    let mut lines = Vec::new();
    let work: Option<ID3D12Fence> = host.fence.try_lock().ok().map(|fence| fence.clone());
    let sent = host.submitted.try_lock().ok().map(|sent| *sent);
    lines.push(match &work {
        Some(fence) => {
            // SAFETY: a live fence of ours.
            let completed = unsafe { fence.GetCompletedValue() };
            match sent {
                Some(sent) => format!("work fence: completed {completed} of {sent} sent"),
                None => format!("work fence: completed {completed} (what was sent is behind the held submission lock)"),
            }
        }
        None => "work fence: behind the held Host::fence".to_string(),
    });
    let present = host.presenter.try_lock().ok().map(|presenter| {
        presenter
            .as_ref()
            .and_then(|p| p.pq.as_ref())
            .map(|pq| (pq.fence(), pq.sent()))
    });
    lines.push(match present {
        Some(Some((fence, sent))) => {
            // SAFETY: as above.
            let completed = unsafe { fence.GetCompletedValue() };
            format!("present fence: completed {completed} of {sent} sent")
        }
        Some(None) => "present fence: none (no present queue)".to_string(),
        None => "present fence: behind the held Host::presenter".to_string(),
    });
    if let Some(work) = &work
        && present_queue::sends_tried().is_some()
    {
        lines.push(format!(
            "present copies not run:{}",
            present_queue::standing(work)
        ));
    }
    lines
}

/// Diagnostics (`VICTORY_HANG_TEST`): this thread stands still for `lasts`,
/// holding the submission lock.
#[cfg(feature = "diagnostics")]
pub(crate) fn stand(lasts: std::time::Duration) {
    let host = HOST.get().and_then(Option::as_ref);
    let _submitting = host.map(|host| host.submitted.lock().unwrap_or_else(|e| e.into_inner()));
    std::thread::sleep(lasts);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lock_is_tried_and_never_waited_for() {
        let lock = Mutex::new(7u64);
        assert_eq!(tried("A", &lock, |_| ""), "A: free");
        assert_eq!(
            tried("A", &lock, |v| format!("value {v}")),
            "A: free; value 7"
        );
        // Held by a thread that does not let go: said at once.
        let (taken, wait) = std::sync::mpsc::channel();
        let (let_go, held_until) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let lock = &lock;
            scope.spawn(move || {
                let _held = lock.lock().unwrap();
                taken.send(()).unwrap();
                held_until.recv().ok();
            });
            wait.recv().unwrap();
            assert_eq!(tried("A", lock, |v| format!("value {v}")), "A: HELD");
            let_go.send(()).unwrap();
        });
        assert_eq!(
            tried("A", &lock, |v| format!("value {v}")),
            "A: free; value 7"
        );
        // Left by a thread that panicked under it: free, and still read.
        let _ = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _held = lock.lock().unwrap();
                    panic!("on purpose, under the lock");
                })
                .join()
        });
        assert_eq!(
            tried("A", &lock, |v| format!("value {v}")),
            "A: free (a thread panicked under it); value 7"
        );
    }

    /// The whole report with one of the host's locks held by a parked
    /// thread: it comes back, names every lock once, and says which is held.
    #[test]
    fn the_report_comes_back_with_a_lock_held() {
        let (taken, wait) = std::sync::mpsc::channel();
        let (let_go, held_until) = std::sync::mpsc::channel::<()>();
        let parked = std::thread::spawn(move || {
            let _held = WORK_WAIT.lock().unwrap_or_else(|e| e.into_inner());
            taken.send(()).unwrap();
            held_until.recv().ok();
        });
        wait.recv().unwrap();
        let lines = held();
        let _ = fences();
        let_go.send(()).unwrap();
        parked.join().unwrap();
        assert!(lines.iter().any(|l| l == "WORK_WAIT: HELD"), "{lines:#?}");
        for name in [
            "LINE",
            "MARKS",
            "RETIRED",
            "GPU_CANARY",
            "QUEUE_GRAVE",
            "WORK_WAIT",
            "SENDS",
        ] {
            assert_eq!(
                lines.iter().filter(|l| l.starts_with(name)).count(),
                1,
                "{name} in {lines:#?}"
            );
        }
        assert!(lines[0].starts_with("submissions started "), "{lines:#?}");
    }
}
