//! The prover and verifier of the PoC's elements (`job.rs`):
//!
//! ```text
//! poc-zk prove JOBS [--workers N] [--timeout S]   one proof per bundle of JOBS' batches, from their witnesses
//! poc-zk check JOBS [--workers N]                 what prove would prove, without the proofs
//! poc-zk verify JOBS [--workers N]                every bundle's proof against its statements
//! poc-zk plan JOBS                                the bundles, without the witnesses
//! ```
//!
//! Prints one JSON object, `{"results": [...], "bundles": [[...]]}`: one result per batch, and
//! the batches of every bundle (`job::plan`); progress goes to stderr. `plan` prints the
//! bundles with the compressions of their openings, and what they would be if a bundle's
//! batches shared them (`job::shared`). `--workers` (default 1)
//! runs that many bundles at a time. `prove` proves each bundle in a child process
//! (`poc-zk prove-one JOBS I,J,...`), and again if it takes more than `--timeout` seconds
//! (default 60) for every 4,096 compressions of its openings (`job::timeout`,
//! `job::prove_isolated`). 60 s: the slowest of 528 proofs of 4,096 compressions or fewer took
//! 18.5 s, 16 at a time on 32 cores of a Xeon 8480CL with the build of `.cargo/config.toml`;
//! a slower machine or a generic build (49 s there) needs a larger `--timeout`.

use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use poc_zk::job;

const USAGE: &str = "usage: poc-zk prove|check|verify|plan JOBS [--workers N] [--timeout S]";

/// The command, the job file, and the options --workers and --timeout.
fn parse(args: &[String]) -> Option<(&str, &Path, usize, u64)> {
    let [cmd, jobs, options @ ..] = args else { return None };
    let (mut workers, mut timeout) = (1, 60);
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
    // the child process of `prove`: one bundle, its batches
    if let [cmd, jobs, list] = args.as_slice()
        && cmd == "prove-one"
    {
        let path = Path::new(jobs);
        let list: Option<Vec<usize>> = list.split(',').map(|i| i.parse().ok()).collect();
        return match (job::read_jobs(path), list) {
            (Ok(j), Some(list)) if !list.is_empty() && list.iter().all(|&i| i < j.batches.len()) => {
                println!("{}", serde_json::Value::Array(job::prove_bundle(&j, path.parent().unwrap_or(Path::new(".")), &list)));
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
    let (bundles, sizes): (Vec<Vec<usize>>, Vec<usize>) = job::plan_sized(&jobs).into_iter().unzip();
    let rows = |list: &[usize]| sizes[bundles.iter().position(|b| b == list).expect("a bundle of the plan")];
    if cmd == "plan" {
        let shared: Vec<Option<usize>> = bundles.iter().map(|list| job::shared(&jobs, list)).collect();
        println!("{}", serde_json::json!({ "bundles": bundles, "compressions": sizes, "shared": shared }));
        return ExitCode::SUCCESS;
    }
    let results = match cmd {
        "prove" => job::run(&jobs, &bundles, workers, &|list| job::prove_isolated(path, list, job::timeout(Duration::from_secs(timeout), rows(list)))),
        "check" => job::run(&jobs, &bundles, workers, &|list| job::check_bundle(&jobs, dir, list)),
        "verify" => job::run(&jobs, &bundles, workers, &|list| job::verify_bundle(&jobs, dir, list)),
        _ => return fail(USAGE.into()),
    };
    println!("{}", serde_json::json!({ "results": results, "bundles": bundles }));
    ExitCode::SUCCESS
}
