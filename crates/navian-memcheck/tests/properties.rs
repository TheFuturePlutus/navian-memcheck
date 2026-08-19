//! Property tests for the pure math — the core correctness story. We fuzz the
//! verdict against synthetic sample series whose ground truth we know: flat,
//! linear, super-linear, and noisy-flat. The invariants: never false-FAIL a
//! genuine plateau, never miss a clearly-growing series, and stay deterministic.

use navian_memcheck::{linear_fit, report_from_samples, SoakConfig, Verdict};
use proptest::prelude::*;

/// Build a report from a series sampled at unit ticks (`sample_every = 1`).
fn verdict_of(series: &[u64], slope_budget: f64, cap: Option<u64>) -> Verdict {
    let samples: Vec<(u64, u64)> = series
        .iter()
        .enumerate()
        .map(|(i, b)| (i as u64, *b))
        .collect();
    let mut cfg = SoakConfig::iterations(series.len() as u64)
        .sample_every(1)
        .slope_budget(slope_budget);
    cfg.max_bytes = cap;
    report_from_samples(&cfg, samples, "test").verdict
}

proptest! {
    // A perfectly flat series is always a plateau, whatever the (positive) budget —
    // by default movement is not required, so a bounded (flat) workload never false
    // FAILs. (Set require_movement to demand evidence the run exercised memory.)
    #[test]
    fn flat_series_never_false_fails(level in 1u64..1_000_000_000, n in 10usize..300) {
        let series = vec![level; n];
        prop_assert_eq!(verdict_of(&series, 4096.0, None), Verdict::Pass);
    }

    // With require_movement set, a perfectly flat CONSTANT series moved zero bytes —
    // indistinguishable from a stuck sampler or a workload that never allocated — so
    // it is INCONCLUSIVE, not a pass.
    #[test]
    fn constant_series_is_inconclusive_when_movement_required(
        level in 1u64..1_000_000_000, n in 10usize..300
    ) {
        let samples: Vec<(u64, u64)> = (0..n as u64).map(|i| (i, level)).collect();
        let cfg = SoakConfig::iterations(n as u64)
            .sample_every(1)
            .slope_budget(4096.0)
            .require_movement(1);
        let verdict = report_from_samples(&cfg, samples, "test").verdict;
        prop_assert!(
            matches!(verdict, Verdict::InsufficientSamples { .. }),
            "constant series under require_movement must be inconclusive, got {:?}",
            verdict
        );
    }

    // A steadily rising series whose per-sample step clearly exceeds the budget must
    // be caught as StillGrowing — with the default config (r² floor off).
    #[test]
    fn steep_linear_is_caught(base in 1u64..1_000_000, step in 100_000u64..10_000_000, n in 20usize..200) {
        let series: Vec<u64> = (0..n as u64).map(|i| base + i * step).collect();
        match verdict_of(&series, 4096.0, None) {
            Verdict::StillGrowing { .. } => {}
            other => prop_assert!(false, "expected StillGrowing, got {:?}", other),
        }
    }

    // Regression guard for the r²-gate false-pass: a flat tail with one large jump
    // has an over-budget OLS slope but a low r². With the default config (r² floor
    // off) it MUST be caught — the low r² must not veto a clearly-over-budget slope.
    #[test]
    fn high_slope_low_r2_is_caught(n in 20usize..200) {
        let level = 100_000_000u64;
        let mut series = vec![level; n];
        *series.last_mut().unwrap() = level + 2_000_000_000; // +2 GB jump at the end
        match verdict_of(&series, 4096.0, None) {
            Verdict::StillGrowing { .. } => {}
            other => prop_assert!(false, "high slope with low r² must be caught, got {:?}", other),
        }
    }

    // A struct-literal config with non-finite thresholds must never *disable*
    // detection: a clearly-rising series must still fail.
    #[test]
    fn nonfinite_thresholds_do_not_disable_detection(n in 20usize..100, step in 100_000u64..1_000_000) {
        let samples: Vec<(u64, u64)> = (0..n as u64).map(|i| (i, 1_000_000 + i * step)).collect();
        let cfg = SoakConfig {
            iterations: n as u64,
            sample_every: 1,
            warmup_frac: f64::NAN,
            max_bytes: None,
            slope_bytes_per_sample: f64::NAN,
            min_r2_for_growth: f64::NAN,
            min_movement_bytes: 0,
        };
        match report_from_samples(&cfg, samples, "test").verdict {
            Verdict::StillGrowing { .. } => {}
            other => prop_assert!(false, "non-finite thresholds must not disable detection, got {:?}", other),
        }
    }

    // A hard-cap breach always wins, regardless of slope.
    #[test]
    fn cap_breach_always_fails(level in 2u64..1_000_000, n in 10usize..100) {
        let cap = level - 1;
        match verdict_of(&vec![level; n], 4096.0, Some(cap)) {
            Verdict::ExceededCap { .. } => {}
            other => prop_assert!(false, "expected ExceededCap, got {:?}", other),
        }
    }

    // Determinism: the same series yields the same verdict every time.
    #[test]
    fn verdict_is_deterministic(series in prop::collection::vec(1u64..1_000_000_000, 10..200)) {
        let a = verdict_of(&series, 4096.0, None);
        let b = verdict_of(&series, 4096.0, None);
        prop_assert_eq!(a, b);
    }

    // linear_fit recovers the slope of an exact line to within rounding.
    #[test]
    fn linear_fit_recovers_known_slope(m in -1000.0f64..1000.0, c in -1e6f64..1e6, n in 3usize..100) {
        let xs: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let ys: Vec<f64> = xs.iter().map(|x| m * x + c).collect();
        let fit = linear_fit(&xs, &ys);
        prop_assert!((fit.slope - m).abs() < 1e-6 * m.abs().max(1.0));
        prop_assert!(fit.r2 > 0.999);
    }
}
