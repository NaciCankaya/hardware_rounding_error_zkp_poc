//! Zero-knowledge proofs of the MLP elements of the sampled-replay PoC (`../poc`,
//! `poc/zk.py`): Plonky3 AIRs proving, bit-exactly as on the H100, RMSNorm, the gate, up and
//! down projections, SiLU, the gated product and the residual add of one layer, with every
//! input and output opened inside the proof from the PoC's keyed BLAKE3 commitments
//! (`poc.rs`). The command line is `main.rs` and `job.rs`.

pub mod air;
pub mod align;
pub mod b3tree;
pub mod bf16_add;
pub mod blake3_open;
pub mod blake3_rows;
pub mod cols;
pub mod decode;
pub mod epilogue;
pub mod ex2;
pub mod fma;
pub mod fp32;
pub mod gadgets;
pub mod hidden;
pub mod job;
pub mod max_exponent;
pub mod mufu;
pub mod norm;
pub mod normalise;
pub mod poc;
pub mod product;
pub mod range;
pub mod rcp;
pub mod rmsnorm;
pub mod rope;
pub mod silu;
pub mod soft;
pub mod stark;
pub mod state;
pub mod table;
pub mod value;
pub mod witness;
