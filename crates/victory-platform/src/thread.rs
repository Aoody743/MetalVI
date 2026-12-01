//! Threads: start with a chosen stack size, join for an exit code, identify.
//!
//! From LakshanSivakumar/Native-Victory-macOS 2681728 `crates/victory-platform/src/thread.rs`, GPL-3.0.

#[cfg(windows)]
#[path = "win32/thread.rs"]
mod imp;
#[cfg(target_os = "macos")]
#[path = "macos/thread.rs"]
mod imp;

pub use imp::*;

/// Which title threads are promoted to `QOS_CLASS_USER_INTERACTIVE` on macOS
/// (`VICTORY_TITLE_QOS`, upstream #29).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleQos {
    /// Default (`0`, `off`, or unset): leave title threads at the OS default QoS class.
    Off,
    /// `frame`: promote `title-main` and the thread that presents frames.
    Frame,
    /// `all` / `1`: also promote every `CreateThread` worker.
    All,
}

impl TitleQos {
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("frame") => Self::Frame,
            Some(v) if v.eq_ignore_ascii_case("all") || v == "1" => Self::All,
            _ => Self::Off,
        }
    }

    /// Reads the cached mode from `VICTORY_TITLE_QOS`.
    ///
    /// T2.1 adapt: upstream reads `baremetal_core::switches::TITLE_QOS`
    /// (env `BAREMETAL_TITLE_QOS`); victory-core has no switches registry, so
    /// read the environment variable directly (T2.1-platform spec §1-C A).
    pub fn configured() -> Self {
        static MODE: std::sync::OnceLock<TitleQos> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            Self::from_env_value(std::env::var("VICTORY_TITLE_QOS").ok().as_deref())
        })
    }
}
