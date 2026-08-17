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
    // A perfectly flat series is always a plateau, whatever the (positive) budget.
    #[test]
    fn flat_series_never_false_fails(level in 1u64..1_000_000_000, n in 10usize..300) {
        let series = vec![level; n];
        prop_assert_eq!(verdict_of(&series, 4096.0, None), Verdict::Pass);
    }

    // A steadily rising series whose per-sample step clearly exceeds the budget must
    // be caught as StillGrowing (r² is ~1 for a straight line, so the r² gate passes).
    #[test]
    fn steep_linear_is_caught(base in 1u64..1_000_000, step in 100_000u64..10_000_000, n in 20usize..200) {
        let series: Vec<u64> = (0..n as u64).map(|i| base + i * step).collect();
        match verdict_of(&series, 4096.0, None) {
            Verdict::StillGrowing { .. } => {}
            other => prop_assert!(false, "expected StillGrowing, got {:?}", other),
        }
    }

    // Bounded jitter around a flat level (no real trend) must not be reported as
    // growth — this is the r²-gate guarantee against noisy RSS.
    #[test]
    fn bounded_jitter_is_not_growth(level in 10_000_000u64..20_000_000, n in 40usize..200) {
        // Deterministic zig-zag: +/- a small amount, mean flat, low r².
        let series: Vec<u64> = (0..n as u64)
            .map(|i| if i % 2 == 0 { level } else { level + 4096 })
            .collect();
        prop_assert_ne!(
            std::mem::discriminant(&verdict_of(&series, 1024.0, None)),
            std::mem::discriminant(&Verdict::StillGrowing { slope: 0.0, budget: 0.0 })
        );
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
