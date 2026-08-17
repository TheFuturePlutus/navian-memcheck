# Contributing to navian-memcheck

Thanks for your interest. navian-memcheck is part of the Navian AI open-source
family and is licensed under Apache-2.0.

## Before you open a PR

Every change must pass the same gate CI enforces. Run it locally:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace                       # zero-config (RSS) path
cargo test -p navian-memcheck --features jemalloc   # precision path
cargo doc --workspace --no-deps --all-features
```

## Standards

- **No `unsafe`.** The workspace forbids it (`unsafe_code = "forbid"`).
- **Docs.** Every public item carries a doc comment with, where useful, a runnable
  example. `missing_docs` is a warning we treat as an error in CI.
- **Determinism.** The plateau/verdict math must be pure and deterministic — no
  wall-clock, no ambient randomness — so a failing run reproduces from a seed.
- **Tests.** New behavior needs a test. Prefer tests that prove the *property*
  (a leak is caught, a bounded workload passes), not just line coverage.

## Reporting a bug

Open an issue with a minimal reproducer. For a false PASS or false FAIL in the
plateau check, include the sample series if you can — that is the most useful
signal.

## Code of Conduct

By participating you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).
