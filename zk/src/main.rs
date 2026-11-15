//! The prover and verifier of the PoC's elements in zero knowledge (`job.rs`):
//!
//! ```text
//! poc-zk prove JOBS [--workers N] [--timeout S]   one proof per batch of JOBS, from its witness
//! poc-zk check JOBS [--workers N]                 what prove would prove, without the proofs
//! poc-zk verify JOBS [--workers N]                every batch's proof against its statement
//! ```
//!
//! Prints one JSON object, `{"results": [...]}`, one result per batch; progress goes to
//! stderr. `--workers` (default 1) runs that many batches at a time. `prove` proves each
//! batch in a child process (`poc-zk prove-one JOBS I`), and again if it takes more than
//! `--timeout` seconds (default 120; `job::prove_isolated`).

use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use poc_zk::job;

const USAGE: &str = "usage: poc-zk prove|check|verify JOBS [--workers N] [--timeout S]";

/// The command, the job file, and the options --workers and --timeout.
fn parse(args: &[String]) -> Option<(&str, &Path, usize, u64)> {
    let [cmd, jobs, options @ ..] = args else { return None };
    let (mut workers, mut timeout) = (1, 120);
    for pair in options.chunks(2) {
        let value = pair.get(1)?.parse().ok().filter(|&v| v > 0)?;
        match pair[0].as_str() {
            "--workers" => workers = value as usize,
            "--timeout" => timeout = value,
            _ => return None,
        }
    }
    Some((cmd.as_str(), Path::new(jobs), workers, timeout))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let fail = |e: String| {
        eprintln!("{e}");
        ExitCode::from(2)
    };
    // the child process of `prove`: one batch
    if let [cmd, jobs, i] = args.as_slice()
        && cmd == "prove-one"
    {
        let path = Path::new(jobs);
        return match (job::read_jobs(path), i.parse::<usize>()) {
            (Ok(j), Ok(i)) if i < j.batches.len() => {
                println!("{}", job::prove_batch(&j, path.parent().unwrap_or(Path::new(".")), i));
                ExitCode::SUCCESS
            }
            (Err(e), _) => fail(e),
            _ => fail(USAGE.into()),
        };
    }
    let Some((cmd, path, workers, timeout)) = parse(&args) else { return fail(USAGE.into()) };
    let jobs = match job::read_jobs(path) {
        Ok(jobs) => jobs,
        Err(e) => return fail(e),
    };
    let dir = path.parent().unwrap_or(Path::new("."));
    let prove = |_: &job::Jobs, _: &Path, i: usize| job::prove_isolated(path, i, Duration::from_secs(timeout));
    let results = match cmd {
        "prove" => job::run(&jobs, dir, workers, &prove),
        "check" => job::run(&jobs, dir, workers, &job::check_batch),
        "verify" => job::run(&jobs, dir, workers, &job::verify_batch),
        _ => return fail(USAGE.into()),
    };
    println!("{}", serde_json::json!({ "results": results }));
    ExitCode::SUCCESS
}
