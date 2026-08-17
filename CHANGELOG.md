# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-08-19

### Added
- `soak` / `soak_with` — drive a workload and assert live memory plateaus after
  warmup (ordinary-least-squares slope through the back half of the samples).
- `assert_bounded` — assert a size metric stays under a cap as a driver scales.
- `assert_linear_in` / `fit_growth` — assert memory grows at most linearly in a
  driver (catches super-linear / wrong-Big-O growth).
- `RssSampler` (default, zero-config) and optional `JemallocSampler` (`jemalloc`
  feature) for live-heap precision.
- `navian-memcheck` CLI — soak any command's RSS over a duration and gate CI on
  the plateau property (JSON or text output, non-zero exit on failure).
