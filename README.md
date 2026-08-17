# navian-memcheck

**Resource-leak / soak testing as a `cargo test` assertion.** Prove a workload's
memory *plateaus* after warmup — catching the reachable-but-unbounded growth that
leak detectors are built to ignore (grows-with-time, grows-with-load, and
super-linear growth).

Part of the [Navian AI](https://opensource.navian.ai) open-source family, alongside
[navian-dst](https://github.com/TheFuturePlutus/navian-dst).

## Crates

| Crate | What it is |
|---|---|
| [`navian-memcheck`](crates/navian-memcheck) | The library: `soak` / `assert_plateau` / `assert_bounded` / `assert_linear_in`, in your test suite. Zero-config by default. |
| [`navian-memcheck-cli`](crates/navian-memcheck-cli) | The `navian-memcheck` CLI: soak any process's RSS over a duration and gate CI. |

## Quickstart

```toml
[dev-dependencies]
navian-memcheck = "0.1"
```

```rust
navian_memcheck::assert_plateau(200_000, |i| engine.handle_event(next_event(i)));
```

See the [library README](crates/navian-memcheck/README.md) for the full story.

## Development

```bash
cargo test --workspace                              # zero-config (RSS) path
cargo test -p navian-memcheck --features jemalloc   # precision path
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --all --check
```

CI enforces all of the above plus a docs build, the MSRV (1.87), a Linux/macOS/
Windows matrix, and `cargo-deny`. See [CONTRIBUTING](CONTRIBUTING.md).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
