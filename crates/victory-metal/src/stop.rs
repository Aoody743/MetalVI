//! The GPU stop word.
//!
//! A committed Metal command buffer cannot be aborted from the CPU, and its
//! work keeps the GPU after the process is gone. Two runs on 2026-11-29
//! (`INDIRECT_UNCUT=on`, then the RT builder) left a hung command buffer
//! that held the GPU at 100% until a reboot. The fuse and the hang check
//! only stop *later* submissions.
//!
//! This word is one shared `u32` that the GPU reads while it works. Every
//! indirect argument translation (`indirect.metal`) reads it with an atomic
//! load before it hands records to the GPU; once it is non-zero, each record
//! becomes empty (zero groups, zero vertices). Raising it therefore drains
//! the indirect work of command buffers that are already committed: what
//! runs finishes, and what has not started does nothing.
//!
//! The word is raised once and stays raised for the life of the process
//! (every caller is a safety stop). Tests use a word of their own
//! ([`StopWord::new`]) so they do not stop each other.

use crate::{Buffer, Device, Result};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// One stop word: a shared buffer of one `u32` the GPU reads.
pub struct StopWord {
    buffer: Buffer,
    /// The CPU address of the word (a `*mut u32`).
    ptr: usize,
}

// SAFETY: the buffer is a retained Metal object; the word is written only
// with volatile stores of whole aligned `u32`s, read by the GPU atomically.
unsafe impl Send for StopWord {}
// SAFETY: see above.
unsafe impl Sync for StopWord {}

impl StopWord {
    /// A new, lowered word (tests; the process uses [`StopWord::global`]).
    pub fn new(device: &Device) -> Result<Self> {
        let (buffer, ptr) = device.shared_buffer_mapped(&0u32.to_ne_bytes())?;
        Ok(Self { buffer, ptr: ptr as usize })
    }

    /// The process's word, made on first use. If a safety stop came first,
    /// it starts raised.
    pub fn global(device: &Device) -> Result<&'static Self> {
        static WORD: OnceLock<std::result::Result<StopWord, String>> = OnceLock::new();
        let word = WORD.get_or_init(|| {
            let w = StopWord::new(device).map_err(|e| e.0)?;
            GLOBAL.store(w.ptr, Ordering::Release);
            if RAISED.load(Ordering::Acquire) {
                w.set(1);
            }
            Ok(w)
        });
        word.as_ref().map_err(|e| crate::Error(e.clone()))
    }

    /// The buffer kernels bind (one `atomic_uint`).
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Raises this word (tests).
    pub fn raise(&self) {
        self.set(1);
    }

    /// Lowers this word again (tests only: the process word never lowers).
    pub fn lower(&self) {
        self.set(0);
    }

    fn set(&self, value: u32) {
        // SAFETY: `ptr` is the live shared allocation of `buffer` (4 bytes,
        // aligned); the GPU only reads it.
        unsafe { (self.ptr as *mut u32).write_volatile(value) };
        std::sync::atomic::fence(Ordering::SeqCst);
    }
}

static RAISED: AtomicBool = AtomicBool::new(false);
/// The global word's CPU address once it exists (0 before).
static GLOBAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Raises the process's stop word: from now on every indirect translation,
/// including those in command buffers already committed, gives the GPU no
/// work. Safety stops call this first. Idempotent; never lowered.
pub fn raise() {
    if RAISED.swap(true, Ordering::AcqRel) {
        return;
    }
    let ptr = GLOBAL.load(Ordering::Acquire);
    if ptr != 0 {
        // SAFETY: the global word is never freed (a `static`).
        unsafe { (ptr as *mut u32).write_volatile(1) };
    }
    for slot in &ALSO {
        let p = slot.load(Ordering::Acquire);
        if p != 0 {
            // SAFETY: registered words live for the process (`also`).
            unsafe { (p as *mut u32).write_volatile(1) };
        }
    }
    std::sync::atomic::fence(Ordering::SeqCst);
}

/// More words to raise with the process's ([`raise`]): the copy shaders
/// poll (`victory_shader::emit::DIAG_STOP` in the diagnostic buffer). At
/// most 4; raised at once if the stop came first.
///
/// # Safety
/// `word` must be an aligned `u32` that stays valid for the process.
pub unsafe fn also(word: *mut u32) {
    for slot in &ALSO {
        if slot.compare_exchange(0, word as usize, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            if RAISED.load(Ordering::Acquire) {
                // SAFETY: the caller's word lives for the process.
                unsafe { word.write_volatile(1) };
                std::sync::atomic::fence(Ordering::SeqCst);
            }
            return;
        }
    }
}

static ALSO: [std::sync::atomic::AtomicUsize; 4] = [const { std::sync::atomic::AtomicUsize::new(0) }; 4];

/// Whether the process's stop word has been raised.
pub fn raised() -> bool {
    RAISED.load(Ordering::Acquire)
}
