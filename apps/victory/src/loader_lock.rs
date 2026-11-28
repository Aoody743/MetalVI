use std::sync::{Condvar, Mutex};
use std::thread::{self, ThreadId};

/// Serializes title DLL loads while allowing `DllMain` to load dependencies.
#[derive(Default)]
pub(super) struct LoaderLock {
    owner: Mutex<(Option<ThreadId>, usize)>,
    free: Condvar,
}

impl LoaderLock {
    pub(super) fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = thread::current().id();
        let mut owner = self.owner.lock().unwrap_or_else(|e| e.into_inner());
        while owner.0.is_some_and(|owner| owner != me) {
            owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
        }
        *owner = (Some(me), owner.1 + 1);
        drop(owner);
        let _guard = Guard(self);
        f()
    }
}

struct Guard<'a>(&'a LoaderLock);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        let mut owner = self.0.owner.lock().unwrap_or_else(|e| e.into_inner());
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.0.free.notify_one();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }
}
