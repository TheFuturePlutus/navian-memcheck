//! `navian-memcheck` — command-line soak runner.
//!
//! Runs a target command under sustained conditions, polls its resident memory
//! on a fixed interval, and applies the same plateau assertion the library uses
//! in `cargo test`: after warmup, RSS must level off. Exits non-zero when memory
//! keeps climbing or blows past a cap, so it gates CI directly.
//!
//! ```text
//! navian-memcheck soak --cmd "./target/release/my-server --load" \
//!   --duration 20m --interval 5s --slope-budget 2mb --max 6gb --format json
//! ```

use std::io::Write as _;
use std::process::{Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

use navian_memcheck::{report_from_samples, SoakConfig, Verdict};

const USAGE: &str = "\
navian-memcheck — soak a command and prove its memory plateaus

USAGE:
    navian-memcheck soak --cmd <COMMAND> [OPTIONS]

REQUIRED:
    --cmd <COMMAND>        Command to run under load (executed via `sh -c`)

DURATION (pick one; default --duration 10m):
    --duration <DUR>       Wall-clock budget, e.g. 90s, 20m, 1h
    --samples <N>          Stop after N samples instead of a duration

OPTIONS:
    --interval <DUR>       Time between RSS samples (default 5s)
    --warmup <FRAC>        Fraction discarded before the plateau fit (default 0.5)
    --slope-budget <SIZE>  Max back-half growth per sample, e.g. 2mb (default 1mb)
    --max <SIZE>           Hard ceiling on peak RSS, e.g. 6gb (default: none)
    --format <text|json>   Output format (default text)
    -h, --help             Print this help

EXIT CODES:
    0  memory plateaued (and stayed under --max)
    1  still growing, or exceeded --max
    2  usage / execution error
";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("navian-memcheck: {e}");
            std::process::exit(2);
        }
    }
}

fn run(args: &[String]) -> Result<i32, String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{USAGE}");
        return Ok(if args.is_empty() { 2 } else { 0 });
    }
    if args[0] != "soak" {
        return Err(format!(
            "unknown subcommand `{}` (expected `soak`)",
            args[0]
        ));
    }

    let mut opts = Opts::default();
    let mut it = args[1..].iter();
    while let Some(flag) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--cmd" => opts.cmd = Some(val()?),
            "--duration" => opts.duration = Some(parse_duration(&val()?)?),
            "--samples" => opts.max_samples = Some(parse_u64(&val()?)?),
            "--interval" => opts.interval = parse_duration(&val()?)?,
            "--warmup" => {
                let w = parse_f64(&val()?)?;
                if !w.is_finite() || !(0.0..=0.95).contains(&w) {
                    return Err(format!(
                        "--warmup must be a number in 0.0..=0.95, got `{w}`"
                    ));
                }
                opts.warmup = w;
            }
            "--slope-budget" => opts.slope_budget = parse_size(&val()?)? as f64,
            "--max" => opts.max_bytes = Some(parse_size(&val()?)?),
            "--format" => {
                opts.json = match val()?.as_str() {
                    "json" => true,
                    "text" => false,
                    other => {
                        return Err(format!("--format must be `json` or `text`, got `{other}`"))
                    }
                };
            }
            other => return Err(format!("unknown flag `{other}` (try --help)")),
        }
    }

    let cmd = opts.cmd.clone().ok_or("--cmd is required")?;
    if opts.duration.is_none() && opts.max_samples.is_none() {
        opts.duration = Some(Duration::from_secs(600)); // default 10m
    }

    // Spawn the target under a shell so pipes/flags work as written.
    let mut child = Command::new("sh")
        .arg("-c")
        .arg(&cmd)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn command: {e}"))?;
    let pid = child.id();

    if !opts.json {
        eprintln!("navian-memcheck: soaking pid {pid} — {cmd}");
    }

    let mut samples: Vec<(u64, u64)> = Vec::new();
    let start = Instant::now();
    let mut tick: u64 = 0;
    let mut child_exited: Option<i32> = None;
    let mut consecutive_misses = 0u32;

    loop {
        sleep(opts.interval);

        // Did the target exit on its own? Record and stop.
        match child.try_wait() {
            Ok(Some(status)) => {
                child_exited = Some(status.code().unwrap_or(-1));
                break;
            }
            Ok(None) => {}
            Err(e) => return Err(format!("waiting on child failed: {e}")),
        }

        if let Some(bytes) = read_rss_bytes(pid) {
            consecutive_misses = 0;
            samples.push((tick, bytes));
            tick += 1;
            if !opts.json {
                eprint!("\r  sample {tick}: {:.1} MB   ", bytes as f64 / 1_048_576.0);
                let _ = std::io::stderr().flush();
            }
        } else {
            // A failed read is ambiguous: the child may have exited, or `ps` may
            // have hiccupped transiently. Re-check the child before concluding.
            if let Ok(Some(status)) = child.try_wait() {
                child_exited = Some(status.code().unwrap_or(-1));
                break;
            }
            // Child is still alive — treat as a transient miss and keep going,
            // bounded so a permanently-broken `ps` can't loop forever.
            consecutive_misses += 1;
            if consecutive_misses > 5 {
                return Err(
                    "could not read the target's RSS after repeated attempts (is `ps` available?)"
                        .into(),
                );
            }
        }

        if let Some(max) = opts.max_samples {
            if tick >= max {
                break;
            }
        }
        if let Some(dur) = opts.duration {
            if start.elapsed() >= dur {
                break;
            }
        }
    }
    if !opts.json {
        eprintln!();
    }

    // Stop the target if it's still running.
    let _ = child.kill();
    let _ = child.wait();

    if samples.len() < 3 {
        return Err(format!(
            "collected only {} sample(s) — the command exited too fast or --interval is too large",
            samples.len()
        ));
    }

    let cfg = SoakConfig {
        iterations: tick,
        sample_every: 1, // one tick per sample: slope is already per-sample
        warmup_frac: opts.warmup,
        max_bytes: opts.max_bytes,
        slope_bytes_per_sample: opts.slope_budget,
        min_r2_for_growth: 0.5,
    };
    let report = report_from_samples(&cfg, samples, "rss");

    // A target that exited non-zero (crashed) mid-soak is a failed run even if its
    // memory looked flat until it died — never report that as a pass.
    let crashed = matches!(child_exited, Some(c) if c != 0);

    if opts.json {
        print_json(&report, child_exited);
    } else {
        println!("navian-memcheck: {}", report.summary());
        match child_exited {
            Some(0) => println!("  (target exited cleanly before the budget elapsed)"),
            Some(code) => {
                println!("  FAIL — target exited with code {code} before the budget elapsed");
            }
            None => {}
        }
    }

    // 2 = execution problem (crash or inconclusive), 1 = memory failed, 0 = pass.
    let code = if crashed || matches!(report.verdict, Verdict::InsufficientSamples { .. }) {
        2
    } else {
        i32::from(!report.passed())
    };
    Ok(code)
}

/// Read a process's RSS in bytes via `ps` (portable across macOS and Linux;
/// `ps -o rss=` reports kilobytes).
fn read_rss_bytes(pid: u32) -> Option<u64> {
    let out = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let kb: u64 = s.trim().parse().ok()?;
    Some(kb * 1024)
}

fn print_json(report: &navian_memcheck::SoakReport, child_exited: Option<i32>) {
    let (verdict, detail) = match report.verdict {
        Verdict::Pass => ("pass", String::from("null")),
        Verdict::ExceededCap { peak, cap } => (
            "exceeded_cap",
            format!("{{\"peak_bytes\":{peak},\"cap_bytes\":{cap}}}"),
        ),
        Verdict::StillGrowing { slope, budget } => (
            "still_growing",
            format!(
                "{{\"slope_bytes_per_sample\":{slope:.1},\"budget_bytes_per_sample\":{budget:.1}}}"
            ),
        ),
        Verdict::InsufficientSamples { reason } => (
            "insufficient_samples",
            format!("{{\"reason\":\"{reason}\"}}"),
        ),
    };
    let exited = child_exited.map_or_else(|| "null".into(), |c| c.to_string());
    println!(
        "{{\"passed\":{},\"verdict\":\"{verdict}\",\"detail\":{detail},\
\"sampler\":\"{}\",\"samples\":{},\"baseline_bytes\":{},\"peak_bytes\":{},\
\"back_half_slope_bytes_per_sample\":{:.1},\"back_half_r2\":{:.4},\"child_exit_code\":{exited}}}",
        report.passed(),
        report.sampler_kind,
        report.samples.len(),
        report.baseline,
        report.peak,
        report.back_half_slope,
        report.back_half_r2,
    );
}

struct Opts {
    cmd: Option<String>,
    duration: Option<Duration>,
    max_samples: Option<u64>,
    interval: Duration,
    warmup: f64,
    slope_budget: f64,
    max_bytes: Option<u64>,
    json: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            cmd: None,
            duration: None,
            max_samples: None,
            interval: Duration::from_secs(5),
            warmup: 0.5,
            slope_budget: 1024.0 * 1024.0, // 1 MB/sample
            max_bytes: None,
            json: false,
        }
    }
}

// ── small parsers (no external deps) ──

fn parse_u64(s: &str) -> Result<u64, String> {
    s.trim()
        .parse()
        .map_err(|_| format!("`{s}` is not an integer"))
}

fn parse_f64(s: &str) -> Result<f64, String> {
    s.trim()
        .parse()
        .map_err(|_| format!("`{s}` is not a number"))
}

/// Parse a duration like `90s`, `20m`, `1h`, or a bare number (seconds).
fn parse_duration(s: &str) -> Result<Duration, String> {
    let s = s.trim();
    let (num, mult) = match s.chars().last() {
        Some('s') => (&s[..s.len() - 1], 1),
        Some('m') => (&s[..s.len() - 1], 60),
        Some('h') => (&s[..s.len() - 1], 3600),
        Some(c) if c.is_ascii_digit() => (s, 1),
        _ => return Err(format!("bad duration `{s}` (use 90s, 20m, 1h)")),
    };
    let n: u64 = num
        .trim()
        .parse()
        .map_err(|_| format!("bad duration `{s}`"))?;
    let secs = n
        .checked_mul(mult)
        .ok_or_else(|| format!("duration too large: `{s}`"))?;
    Ok(Duration::from_secs(secs))
}

/// Parse a byte size like `4096`, `500kb`, `2mb`, `6gb` (case-insensitive).
fn parse_size(s: &str) -> Result<u64, String> {
    let s = s.trim().to_ascii_lowercase();
    let (num, mult): (&str, u64) = if let Some(p) = s.strip_suffix("gb") {
        (p, 1024 * 1024 * 1024)
    } else if let Some(p) = s.strip_suffix("mb") {
        (p, 1024 * 1024)
    } else if let Some(p) = s.strip_suffix("kb") {
        (p, 1024)
    } else if let Some(p) = s.strip_suffix('b') {
        (p, 1)
    } else {
        (s.as_str(), 1)
    };
    let n: f64 = num.trim().parse().map_err(|_| format!("bad size `{s}`"))?;
    if !n.is_finite() || n < 0.0 {
        return Err(format!("size must be a finite, non-negative number: `{s}`"));
    }
    Ok((n * mult as f64) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations() {
        assert_eq!(parse_duration("90s").unwrap(), Duration::from_secs(90));
        assert_eq!(parse_duration("20m").unwrap(), Duration::from_secs(1200));
        assert_eq!(parse_duration("1h").unwrap(), Duration::from_secs(3600));
        assert_eq!(parse_duration("45").unwrap(), Duration::from_secs(45));
        assert!(parse_duration("abc").is_err());
    }

    #[test]
    fn sizes() {
        assert_eq!(parse_size("4096").unwrap(), 4096);
        assert_eq!(parse_size("2mb").unwrap(), 2 * 1024 * 1024);
        assert_eq!(parse_size("6GB").unwrap(), 6 * 1024 * 1024 * 1024);
        assert_eq!(parse_size("500kb").unwrap(), 500 * 1024);
        assert!(parse_size("-1mb").is_err());
    }
}
