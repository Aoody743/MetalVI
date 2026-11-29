//! Startup budgets for the two classes of title-memory wrappers.

const MIB: u64 = 1 << 20;
const MAX_PREWIRE: u64 = 32 * 1024 * MIB;
const MAX_SPAN: u64 = 6 * 1024 * MIB;
const FALLBACK_SPAN: u64 = 512 * MIB;

pub(crate) fn parse_cap_mib(value: &str) -> Option<u64> {
    value.parse::<u64>().ok()?.checked_mul(MIB)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Budgets {
    pub(crate) prewire: u64,
    pub(crate) span: u64,
}

/// The startup sample for opt-in device-aware sizing. The device may omit either query.
#[derive(Clone, Copy)]
pub(crate) struct WorkingSet {
    pub(crate) recommended: Option<u64>,
    pub(crate) startup_allocated: Option<u64>,
}

impl Budgets {
    pub(crate) fn new(
        working_set: Option<WorkingSet>,
        prewire_override: Option<u64>,
        span_override: Option<u64>,
    ) -> Self {
        let Some(working_set) = working_set else {
            return Self {
                prewire: prewire_override.unwrap_or(MAX_PREWIRE),
                span: span_override.unwrap_or(MAX_SPAN),
            };
        };

        let (allowance, prewire_max) = match working_set.recommended {
            // Keep half the recommendation in reserve for growth and other uses of unified
            // memory. Charge the startup sample once, before either class of wrapper exists.
            Some(bytes) if bytes != 0 => (
                (bytes / 2).saturating_sub(working_set.startup_allocated.unwrap_or(0)),
                MAX_PREWIRE,
            ),
            _ => (FALLBACK_SPAN, 0),
        };

        // Reserve half for on-demand spans when both caps are automatic. A fixed cap
        // (including zero) leaves only the rest of the allowance for the automatic cap.
        let span = span_override.unwrap_or_else(|| {
            let available = match prewire_override {
                Some(prewire) => allowance.saturating_sub(prewire),
                None if prewire_max == 0 => allowance,
                None => allowance / 2,
            };
            available.min(MAX_SPAN)
        });
        let prewire =
            prewire_override.unwrap_or_else(|| allowance.saturating_sub(span).min(prewire_max));
        Self { prewire, span }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(recommended: u64, startup_allocated: u64) -> Option<WorkingSet> {
        Some(WorkingSet {
            recommended: Some(recommended),
            startup_allocated: Some(startup_allocated),
        })
    }

    #[test]
    fn default_policy_uses_independent_legacy_caps_and_overrides() {
        assert_eq!(
            Budgets::new(None, None, None),
            Budgets {
                prewire: 32768 * MIB,
                span: 6144 * MIB
            }
        );
        assert_eq!(
            Budgets::new(None, Some(0), None),
            Budgets {
                prewire: 0,
                span: 6144 * MIB
            }
        );
        assert_eq!(
            Budgets::new(None, Some(40000 * MIB), None),
            Budgets {
                prewire: 40000 * MIB,
                span: 6144 * MIB
            }
        );
        assert_eq!(
            Budgets::new(None, None, Some(0)),
            Budgets {
                prewire: 32768 * MIB,
                span: 0
            }
        );
    }

    #[test]
    fn representative_hosts_use_the_reported_working_set() {
        // Illustrative recommendations, in MiB, with 512 MiB allocated at startup.
        for (ram_gib, recommended_mib, prewire_mib, span_mib) in [
            (8, 5120, 1024, 1024),
            (16, 12288, 2816, 2816),
            (18, 13824, 3200, 3200),
            (24, 18432, 4352, 4352),
            (32, 24576, 5888, 5888),
            (64, 49152, 17920, 6144),
        ] {
            assert_eq!(
                Budgets::new(sample(recommended_mib * MIB, 512 * MIB), None, None),
                Budgets {
                    prewire: prewire_mib * MIB,
                    span: span_mib * MIB
                },
                "{ram_gib} GiB host, {recommended_mib} MiB Metal recommendation"
            );
        }
    }

    #[test]
    fn missing_or_zero_recommendation_budgets_only_on_demand_wrappers() {
        for recommended in [None, Some(0)] {
            let working_set = Some(WorkingSet {
                recommended,
                startup_allocated: None,
            });
            assert_eq!(
                Budgets::new(working_set, None, None),
                Budgets {
                    prewire: 0,
                    span: 512 * MIB
                }
            );
            assert_eq!(
                Budgets::new(working_set, Some(256 * MIB), None),
                Budgets {
                    prewire: 256 * MIB,
                    span: 256 * MIB
                }
            );
        }
    }

    #[test]
    fn disabling_prewire_gives_spans_the_allowance_up_to_the_span_ceiling() {
        for (recommended_mib, expected_span_mib) in [(5120, 2048), (49152, 6144)] {
            assert_eq!(
                Budgets::new(sample(recommended_mib * MIB, 512 * MIB), Some(0), None),
                Budgets {
                    prewire: 0,
                    span: expected_span_mib * MIB
                }
            );
        }
    }

    #[test]
    fn byte_arithmetic_preserves_headroom_and_saturates_at_zero() {
        assert_eq!(
            Budgets::new(sample(11, 2), None, None),
            Budgets {
                prewire: 2,
                span: 1
            }
        );
        for allocated in [3, 4, u64::MAX] {
            assert_eq!(
                Budgets::new(sample(6, allocated), None, None),
                Budgets {
                    prewire: 0,
                    span: 0
                }
            );
        }
        assert_eq!(
            Budgets::new(sample(u64::MAX, 0), None, None),
            Budgets {
                prewire: 32 * 1024 * MIB,
                span: 6 * 1024 * MIB
            }
        );
    }

    #[test]
    fn missing_startup_allocation_uses_the_available_recommendation() {
        let working_set = Some(WorkingSet {
            recommended: Some(8 * 1024 * MIB),
            startup_allocated: None,
        });
        assert_eq!(
            Budgets::new(working_set, None, None),
            Budgets::new(sample(8 * 1024 * MIB, 0), None, None)
        );
    }

    #[test]
    fn explicit_caps_take_precedence_and_reserve_space_from_automatic_peers() {
        let working_set = sample(8 * 1024 * MIB, 0);
        for (prewire_override, span_override, prewire_mib, span_mib) in [
            (Some(3072), None, 3072, 1024),
            (None, Some(1024), 3072, 1024),
            (Some(5120), None, 5120, 0),
            (None, Some(7168), 0, 7168),
            (Some(0), None, 0, 4096),
            (None, Some(0), 4096, 0),
            (Some(5120), Some(7168), 5120, 7168),
        ] {
            assert_eq!(
                Budgets::new(
                    working_set,
                    prewire_override.map(|mib| mib * MIB),
                    span_override.map(|mib| mib * MIB),
                ),
                Budgets {
                    prewire: prewire_mib * MIB,
                    span: span_mib * MIB
                }
            );
        }
    }

    #[test]
    fn cap_parser_converts_mib_without_wrapping() {
        assert_eq!(parse_cap_mib("0"), Some(0));
        assert_eq!(parse_cap_mib("6144"), Some(6 << 30));
        let max_mib = u64::MAX / MIB;
        assert_eq!(parse_cap_mib(&max_mib.to_string()), Some(max_mib * MIB));
        assert_eq!(parse_cap_mib(&(max_mib + 1).to_string()), None);
        for invalid in ["", "-1", "1.5", "64 MiB", "18446744073709551616"] {
            assert_eq!(parse_cap_mib(invalid), None);
        }
    }
}
