//! Generates the SiLU table: `gen_silu_table.py` computes `silu` of the reference
//! on every BF16 pattern from its formula, checks the table against the
//! checksum of the one measured on the H100 (`../data/h100_tables.sha256`), and writes it
//! to OUT_DIR, where `silu.rs` includes it. Runs `python3`, or the Python in `POC_PYTHON`;
//! the script needs only the standard library.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    for f in ["gen_silu_table.py", "../data/h100_tables.sha256"] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=POC_PYTHON");
    let python = std::env::var("POC_PYTHON").unwrap_or_else(|_| "python3".into());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("silu_bf16.bin");
    let status = Command::new(&python)
        .args(["gen_silu_table.py", "../data/h100_tables.sha256"])
        .arg(&out)
        .status()
        .unwrap_or_else(|e| panic!("cannot run {python}, which generates the SiLU table: {e}"));
    assert!(status.success(), "gen_silu_table.py failed: {status}");
}
