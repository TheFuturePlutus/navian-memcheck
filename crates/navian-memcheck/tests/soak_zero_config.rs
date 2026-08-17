//! Proof that the ZERO-CONFIG path works: no `#[global_allocator]`, no features —
//! just `cargo add navian-memcheck` and one soak test, using the default RSS sampler.
use navian_memcheck::{soak, SoakConfig};

#[test]
fn zero_config_catches_leak_and_passes_bounded() {
    // Leaky: retain ~64 MB of dirtied pages over the run — RSS must climb.
    let mut retained: Vec<Vec<u8>> = Vec::new();
    let leaky = soak(
        &SoakConfig::iterations(300_000).slope_budget(16.0 * 1024.0),
        |i| {
            if i % 10 == 0 {
                retained.push(vec![(i as u8) | 1; 4 * 1024]); // non-zero → resident
            }
        },
    );
    std::hint::black_box(&retained);
    eprintln!("leaky:   {}", leaky.summary());

    // Bounded: allocate and free each iteration — RSS must plateau.
    let bounded = soak(
        &SoakConfig::iterations(300_000).slope_budget(16.0 * 1024.0),
        |i| {
            let tmp = vec![(i as u8) | 1; 8 * 1024];
            std::hint::black_box(&tmp);
        },
    );
    eprintln!("bounded: {}", bounded.summary());

    assert!(
        !leaky.passed(),
        "zero-config should catch the leak: {}",
        leaky.summary()
    );
    assert!(
        bounded.passed(),
        "zero-config bounded should plateau: {}",
        bounded.summary()
    );
}
