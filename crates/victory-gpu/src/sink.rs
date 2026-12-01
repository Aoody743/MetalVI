//! T2.3b: portable command-sink boundary between the title-facing
//! list/queue code and the host GPU.
//!
//! The Windows target keeps the original D3D12 command sink: [`WindowsSink`]
//! is a thin adapter over the `#[cfg(windows)]` [`crate::host`] singleton.
//! The concrete `crate::host::HostList` command lists and the D3D12 queue stay
//! in the unchanged `#[cfg(windows)]` host module (the card permits the
//! original module to remain Windows-gated). The non-Windows target gets
//! [`RecordingSink`], an empty command sink: recording only accumulates neutral
//! [`SinkCommand`]s, and [`RecordingSink::flush`] hands the translation-shaped
//! commands to the existing portable Metal tables in [`crate::backend::metal_map`]
//! (the pure-Rust subset compiled on every target). The queue submission
//! boundary (`crate::queue::execute`) is the flush timing; list creation/close
//! only record lifecycle markers.
//!
//! Upstream structure reference: BareMetalVI/BareMetalVI@9e4cce9a (GPL-3.0),
//! `crates/baremetal-gpu/src/native/host.rs` (`NativeHost<B: DescriptorBackend>`)
//! and `crates/baremetal-gpu/src/native/list.rs` (`Cmd<B>` / `NativeList<B>`),
//! where the portable command sink lives beside the Windows D3D12 host.

use std::sync::OnceLock;

/// Which command-sink implementation the process is using.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum SinkKind {
    /// Windows D3D12 host queue / `HostList` path (original logic preserved).
    WindowsD3D12,
    /// Non-Windows empty recording sink (neutral commands, no GPU).
    MacRecording,
}

/// A neutral command recorded by the portable sink. These carry only plain
/// data (no `windows` types), so the same enum compiles on every target.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum SinkCommand {
    /// A title command list was created (`kind` is the console list kind).
    ListCreated { kind: u32 },
    /// A title command list was closed (the recording phase ended).
    ListClosed,
    /// A queue submission reached `execute` (`lists` is the submitted count).
    Submit { lists: u32 },
    /// A D3D12/DXGI enum value to translate through the portable Metal tables.
    Translate { kind: TranslateKind, d3d: i32 },
}

/// Which portable Metal translation table a [`SinkCommand::Translate`] names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum TranslateKind {
    Topology,
    PixelFormat,
    CompareFunction,
}

/// Result of one [`CommandSink::flush`]: how many neutral commands were drained
/// and how many reached a portable Metal translation entry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SinkFlushReport {
    pub commands: u64,
    pub metal_translations: u64,
    pub submitted_lists: u64,
}

/// The portable host-command boundary.
///
/// The trait is object-safe and compiled on every target. The Windows
/// implementation delegates to the unchanged D3D12 host; the non-Windows
/// implementation records neutral commands and flushes them to the portable
/// Metal translation layer. Methods returning plain data are the host queries
/// the cross-platform list/queue/resource code needs. D3D12-object access
/// (`ID3D12Device`, `HostList`, the command queue) stays behind the Windows
/// host module and is intentionally not part of this portable trait.
// The query methods are invoked from `#[cfg(windows)]` call sites; on macOS
// only `record`/`flush`/`kind` are live, so silence the target-specific
// dead-code lint for the cross-target trait surface.
#[allow(dead_code)]
pub(crate) trait CommandSink: Send + Sync {
    fn kind(&self) -> SinkKind;
    /// Record one neutral command. Windows records into the native D3D12 list
    /// directly, so the neutral buffer is a no-op there.
    fn record(&self, cmd: SinkCommand);
    /// Drain recorded commands and hand them to the backend.
    fn flush(&self) -> SinkFlushReport;

    /// Host video-memory budget/used/reserved (`None` when no host GPU).
    fn video_memory(&self) -> Option<[u64; 4]>;
    /// Whether a D3D12 host device/queue is present.
    fn d3d12_host_present(&self) -> bool;
    /// The null-GPU submission mode (D3D12 host absent but Metal runs).
    fn null_gpu(&self) -> bool;
    /// Late (un-waited) submission mode.
    fn late(&self) -> bool;
    /// Whether the host honors depth-bounds tests.
    fn depth_bounds(&self) -> bool;
    /// Host wall clock in milliseconds.
    fn now_ms(&self) -> u64;
    /// Idle VRAM time in milliseconds for a video-memory sample.
    fn vram_idle_ms(&self, video_memory: Option<[u64; 4]>) -> u64;
}

/// Windows command sink: a zero-sized adapter over the existing
/// `#[cfg(windows)]` host singleton. Every query method delegates verbatim to
/// the original `crate::host` functions; no D3D12 logic is changed.
#[cfg(windows)]
mod windows_sink {
    use super::*;
    use crate::host;

    pub(crate) struct WindowsSink;

    impl CommandSink for WindowsSink {
        fn kind(&self) -> SinkKind {
            SinkKind::WindowsD3D12
        }

        fn record(&self, _cmd: SinkCommand) {
            // The Windows path records into `host::HostList` directly; the
            // neutral buffer is only for the non-Windows recording sink.
        }

        fn flush(&self) -> SinkFlushReport {
            // Windows submissions are driven by `queue::execute` ->
            // `host::Host::execute`; there is no neutral buffer to flush.
            SinkFlushReport::default()
        }

        fn video_memory(&self) -> Option<[u64; 4]> {
            host::host().and_then(|h| h.video_memory())
        }

        fn d3d12_host_present(&self) -> bool {
            host::host().is_some()
        }

        fn null_gpu(&self) -> bool {
            host::null_gpu()
        }

        fn late(&self) -> bool {
            host::late()
        }

        fn depth_bounds(&self) -> bool {
            host::host().is_some_and(|h| h.depth_bounds())
        }

        fn now_ms(&self) -> u64 {
            host::now_ms()
        }

        fn vram_idle_ms(&self, video_memory: Option<[u64; 4]>) -> u64 {
            host::vram_idle_ms(video_memory)
        }
    }
}

/// Non-Windows empty command sink. Recording only appends neutral commands
/// to a buffer; [`CommandSink::flush`] drains them and hands the
/// translation-shaped commands to the existing portable Metal tables in
/// `backend::metal_map` (compiled on macOS). No Metal FFI is invoked here; the
/// real macOS encoder is a later card.
#[cfg(not(windows))]
mod mac_sink {
    use super::*;
    use std::sync::Mutex;

    use crate::backend::metal_map;

    pub(crate) struct RecordingSink {
        pending: Mutex<Vec<SinkCommand>>,
    }

    impl RecordingSink {
        pub(crate) fn new() -> Self {
            Self {
                pending: Mutex::new(Vec::new()),
            }
        }

        fn translate(&self, kind: TranslateKind, d3d: i32) -> bool {
            match kind {
                TranslateKind::Topology => metal_map::map_topology(d3d).is_some(),
                TranslateKind::PixelFormat => metal_map::map_pixel_format(d3d).is_some(),
                TranslateKind::CompareFunction => metal_map::map_compare_function(d3d).is_some(),
            }
        }
    }

    impl CommandSink for RecordingSink {
        fn kind(&self) -> SinkKind {
            SinkKind::MacRecording
        }

        fn record(&self, cmd: SinkCommand) {
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(cmd);
        }

        fn flush(&self) -> SinkFlushReport {
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let mut report = SinkFlushReport::default();
            for cmd in pending.drain(..) {
                report.commands += 1;
                match cmd {
                    SinkCommand::Translate { kind, d3d } => {
                        if self.translate(kind, d3d) {
                            report.metal_translations += 1;
                        }
                    }
                    SinkCommand::Submit { lists } => {
                        report.submitted_lists += u64::from(lists);
                    }
                    SinkCommand::ListCreated { .. } | SinkCommand::ListClosed => {}
                }
            }
            report
        }

        // Portable defaults for the host queries. These are only reached from
        // `#[cfg(windows)]` call sites on Windows; on macOS the recording sink
        // is the active composition root and reports the absence of a D3D12
        // host.
        fn video_memory(&self) -> Option<[u64; 4]> {
            None
        }
        fn d3d12_host_present(&self) -> bool {
            false
        }
        fn null_gpu(&self) -> bool {
            true
        }
        fn late(&self) -> bool {
            false
        }
        fn depth_bounds(&self) -> bool {
            false
        }
        fn now_ms(&self) -> u64 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
                .unwrap_or(0)
        }
        fn vram_idle_ms(&self, _video_memory: Option<[u64; 4]>) -> u64 {
            0
        }
    }
}

static SINK: OnceLock<Box<dyn CommandSink>> = OnceLock::new();

/// The process-wide command-sink composition root.
///
/// FFI entry points (`list::new_list`/`close`, `queue::execute`) cannot take a
/// generic parameter because their signatures are fixed by the title ABI, so
/// they obtain the sink once here and pass `&dyn CommandSink` into internal
/// helpers where possible. This is a single read-only `OnceLock` (set once at
/// first use), not a mutable global variable. Tests and diagnostics that still
/// need the concrete D3D12 singleton call `crate::host::host()` directly and
/// are named in the T2.3b commit message.
pub(crate) fn command_sink() -> &'static dyn CommandSink {
    SINK.get_or_init(|| {
        #[cfg(windows)]
        {
            Box::new(windows_sink::WindowsSink)
        }
        #[cfg(not(windows))]
        {
            Box::new(mac_sink::RecordingSink::new())
        }
    })
    .as_ref()
}

#[cfg(all(test, not(windows)))]
mod tests {
    use super::*;

    #[test]
    fn recording_sink_records_and_flushes_to_metal_tables() {
        let sink = mac_sink::RecordingSink::new();
        assert_eq!(sink.kind(), SinkKind::MacRecording);
        sink.record(SinkCommand::ListCreated { kind: 0 });
        sink.record(SinkCommand::ListClosed);
        sink.record(SinkCommand::Submit { lists: 3 });
        sink.record(SinkCommand::Translate {
            kind: TranslateKind::Topology,
            d3d: 1,
        });
        sink.record(SinkCommand::Translate {
            kind: TranslateKind::PixelFormat,
            d3d: 1,
        });
        let report = sink.flush();
        assert_eq!(report.commands, 5);
        assert_eq!(report.submitted_lists, 3);
        // d3d topology 1 (POINT_LIST) and pixel format 1 (R8Unorm) both map.
        assert_eq!(report.metal_translations, 2);
        // Flush drains: a second flush sees nothing.
        assert_eq!(sink.flush(), SinkFlushReport::default());
    }

    #[test]
    fn command_sink_accessor_is_the_recording_sink_on_macos() {
        assert_eq!(command_sink().kind(), SinkKind::MacRecording);
        command_sink().record(SinkCommand::Submit { lists: 1 });
        let _ = command_sink().flush();
    }
}
