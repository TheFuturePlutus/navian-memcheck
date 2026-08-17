//! Precise in-process proof using the optional jemalloc live-heap sampler.
//! Run with: `cargo test -p navian-memcheck --features jemalloc`.
#![cfg(feature = "jemalloc")]

#[global_allocator]
static ALLOC: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

use navian_memcheck::{soak_with, JemallocSampler, SoakConfig, Verdict};

#[test]
fn bounded_workload_plateaus() {
    let cfg = SoakConfig::iterations(200_000).slope_budget(2048.0);
    let report = soak_with(&cfg, JemallocSampler, |i| {
        let tmp = vec![i as u8; 8 * 1024];
        std::hint::black_box(&tmp);
    });
    assert!(report.passed(), "{}", report.summary());
}

#[test]
fn leaky_workload_is_caught() {
    let mut retained: Vec<Vec<u8>> = Vec::new();
    let cfg = SoakConfig::iterations(200_000).slope_budget(2048.0);
    let report = soak_with(&cfg, JemallocSampler, |i| {
        if i % 20 == 0 {
            retained.push(vec![0u8; 4 * 1024]);
        }
    });
    std::hint::black_box(&retained);
    assert!(
        !report.passed(),
        "expected leak caught, got: {}",
        report.summary()
    );
    assert!(matches!(report.verdict, Verdict::StillGrowing { .. }));
}
