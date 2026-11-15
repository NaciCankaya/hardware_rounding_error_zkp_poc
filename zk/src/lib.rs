//! Zero-knowledge proofs of elements of the sampled-replay PoC (`../poc`, `poc/zk.py`):
//! Plonky3 AIRs proving, bit-exactly as on the H100, the embedding lookup at a private row,
//! the RMSNorms and QK-norm, the projections and the LM head, RoPE, FlashAttention's scores,
//! running state, probabilities, value blocks and final division, SiLU, the gated product and
//! the residual adds, with every input and output opened inside the proof from the PoC's keyed
//! BLAKE3 commitments (`poc.rs`, `plan.rs`).
//! The command line is `main.rs` and `job.rs`.

pub mod air;
pub mod align;
pub mod b3tree;
pub mod bf16_add;
pub mod blake3_open;
pub mod blake3_rows;
pub mod cols;
pub mod decode;
pub mod embed;
pub mod epilogue;
pub mod fa2;
pub mod fa2_norm;
pub mod fa2_soft;
pub mod fa2_state;
pub mod fma32;
pub mod fp32;
pub mod gadgets;
pub mod hidden;
pub mod job;
pub mod layout;
pub mod max_exponent;
pub mod mufu;
pub mod mufu_ex2;
pub mod mufu_rcp;
pub mod normalise;
pub mod plan;
pub mod poc;
pub mod product;
pub mod range;
pub mod rmsnorm;
pub mod rope;
pub mod silu;
pub mod stark;
pub mod table;
pub mod witness;
