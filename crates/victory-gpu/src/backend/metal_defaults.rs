//! Defaults of the four switches that pick the native Metal path:
//! `VICTORY_GPU_NULL`, `VICTORY_METAL`, `VICTORY_METAL_DRAW` and
//! `VICTORY_METAL_PRESENT`. Until 2026-11-29 only the launcher
//! (check-intro.sh) set them, and a plain `victory.exe` launch ran the
//! D3D12 path (D3DMetal) on the GPU.
//!
//! Now, when one of them is unset (or empty), it follows
//! [`metal_by_default`]: on where victorymetal.dll loads and gives a Metal
//! device (Wine on macOS with victorymetal installed), off elsewhere and in
//! unit tests (deterministic, as `pass_merge::parse_on`). An explicit value
//! always wins: `VICTORY_METAL=0` (or any value but `compute`) keeps Metal
//! off, `VICTORY_GPU_NULL=0` keeps the host GPU in use, and so on.

/// `VICTORY_METAL`: `compute` on, unset/empty the default, anything else off.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn metal_compute(v: Option<&str>, default: bool) -> bool {
    match v.map(str::trim) {
        Some("compute") => true,
        None | Some("") => default,
        Some(_) => false,
    }
}

/// `VICTORY_GPU_NULL`, `VICTORY_METAL_DRAW`, `VICTORY_METAL_PRESENT`: `1`
/// on, unset/empty the default, anything else off.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn flag(v: Option<&str>, default: bool) -> bool {
    match v.map(str::trim) {
        Some("1") => true,
        None | Some("") => default,
        Some(_) => false,
    }
}

/// Whether the Metal path is what an unset switch means: victorymetal.dll
/// loads and has a Metal device. Read once; false in unit tests.
#[cfg(windows)]
pub(crate) fn metal_by_default() -> bool {
    if cfg!(test) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = victory_metal::sys::available() && {
            let _pool = victory_metal::Pool::new();
            victory_metal::Device::first().is_ok()
        };
        tracing::info!(on, "Metal path by default (a Metal device through victorymetal; explicit VICTORY_METAL / _DRAW / _PRESENT / VICTORY_GPU_NULL win)");
        on
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_values_win_and_unset_follows_the_default() {
        for default in [false, true] {
            assert!(metal_compute(Some("compute"), default));
            assert!(!metal_compute(Some("0"), default));
            assert!(!metal_compute(Some("graphics"), default));
            assert_eq!(metal_compute(None, default), default);
            assert_eq!(metal_compute(Some(" "), default), default);
            assert!(flag(Some("1"), default));
            assert!(!flag(Some("0"), default));
            assert!(!flag(Some("yes"), default));
            assert_eq!(flag(None, default), default);
            assert_eq!(flag(Some(""), default), default);
        }
    }

    #[cfg(windows)]
    #[test]
    fn unit_tests_never_take_the_metal_path_by_default() {
        assert!(!metal_by_default());
    }
}
