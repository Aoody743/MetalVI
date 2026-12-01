use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::fence::FenceRef;

enum Entry {
    Wait(FenceRef, u64),
    Signal(FenceRef, u64),
}

type Waiting = HashMap<u64, VecDeque<Entry>>;
static WAITING: Mutex<Option<Waiting>> = Mutex::new(None);

pub(super) struct NativeQueue(u64);

impl NativeQueue {
    pub(super) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }

    pub(super) fn wait(&self, fence: FenceRef, value: u64) {
        self.append(Entry::Wait(fence, value));
    }

    pub(super) fn signal(&self, fence: FenceRef, value: u64) {
        self.append(Entry::Signal(fence, value));
    }

    fn append(&self, entry: Entry) {
        let mut waiting = WAITING.lock().unwrap_or_else(|error| error.into_inner());
        let queues = waiting.get_or_insert_default();
        queues.entry(self.0).or_default().push_back(entry);
        drain(queues);
    }
}

impl Drop for NativeQueue {
    fn drop(&mut self) {
        let mut waiting = WAITING.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(queues) = waiting.as_mut() {
            queues.remove(&self.0);
        }
    }
}

pub(crate) fn release_held() {
    let mut waiting = WAITING.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(queues) = waiting.as_mut() {
        drain(queues);
    }
}

fn drain(queues: &mut Waiting) {
    loop {
        let mut advanced = false;
        queues.retain(|_, pending| {
            while let Some(entry) = pending.front() {
                if let Entry::Wait(fence, value) = entry
                    && fence.completed() < *value
                {
                    return true;
                }
                if let Some(Entry::Signal(fence, value)) = pending.pop_front() {
                    fence.set(value);
                }
                advanced = true;
            }
            false
        });
        if !advanced {
            break;
        }
    }
}
