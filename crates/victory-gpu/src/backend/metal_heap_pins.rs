//! Keep retired heap pins until their recorded buffer references are gone.

pub(super) struct Retired<B, P> {
    items: Vec<(B, P)>,
}

impl<B, P> Retired<B, P> {
    pub(super) const fn new() -> Self {
        Self { items: Vec::new() }
    }

    pub(super) fn push(&mut self, buffer: B, pins: P) {
        self.items.push((buffer, pins));
    }

    pub(super) fn sweep(&mut self, in_use: impl Fn(&B) -> bool) {
        self.items.retain(|(buffer, _)| in_use(buffer));
    }
}

#[cfg(test)]
mod tests {
    use super::Retired;
    use std::sync::Arc;

    #[test]
    fn pins_outlive_recorded_heap_buffers_and_release_independently() {
        let mut retired = Retired::new();
        let first_buffer = Arc::new(());
        let recorded = first_buffer.clone();
        let first_pin = Arc::new(());
        let first_pin_ref = Arc::downgrade(&first_pin);
        let second_buffer = Arc::new(());
        let second_pin = Arc::new(());
        let second_pin_ref = Arc::downgrade(&second_pin);

        retired.push(first_buffer, vec![first_pin]);
        retired.push(second_buffer, vec![second_pin]);
        retired.sweep(|buffer| Arc::strong_count(buffer) > 1);
        assert!(first_pin_ref.upgrade().is_some());
        assert!(second_pin_ref.upgrade().is_none());

        drop(recorded);
        retired.sweep(|buffer| Arc::strong_count(buffer) > 1);
        assert!(first_pin_ref.upgrade().is_none());
    }
}
