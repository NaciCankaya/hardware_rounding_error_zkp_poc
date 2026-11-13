//! SiLU on BF16: PyTorch's silu_kernel on the
//! H100, x / (1 + exp(-x)) in FP32 rounded to BF16, for every one of the 65,536 patterns.
//!
//! The table is generated at build time from the formula (`build.rs`, `gen_silu_table.py`),
//! which checks it against the checksum of the table measured on the H100
//! (`../data/h100_tables.sha256`, `silu_bf16.npy`).

/// `silu` of every BF16 pattern, as little-endian 16-bit words indexed by the pattern.
static SILU_TABLE: &[u8; 2 << 16] = include_bytes!(concat!(env!("OUT_DIR"), "/silu_bf16.bin"));

/// `silu(x_bits)` of `gen_silu_table.py`, for every BF16 pattern.
pub fn silu(x: u16) -> u16 {
    let i = 2 * x as usize;
    u16::from_le_bytes([SILU_TABLE[i], SILU_TABLE[i + 1]])
}
