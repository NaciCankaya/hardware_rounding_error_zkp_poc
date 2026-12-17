//! Zero-knowledge proofs of the elements of the sampled-replay PoC (`../poc`, `poc/zk.py`):
//! Plonky3 AIRs proving, bit-exactly as on the H100, the operations of a transformer layer.
//! The MLP: RMSNorm, the gate, up and down projections, SiLU, the gated product and the
//! residual add. The attention block: its RMSNorm, the q, k, v and o projections, QK-norm,
//! RoPE, and FlashAttention's scores, running maximum, softmax, output accumulation and
//! final division (`rope.rs`, `state.rs`, `soft.rs`, `value.rs`, `norm.rs`, with the gadgets
//! `fma.rs`, `ex2.rs` and `rcp.rs`). And around the layers: the embedding lookup at a private
//! row (`embed.rs`), the final norm and the LM head. Every input and output is opened inside
//! the proof from the PoC's keyed BLAKE3 commitments (`poc.rs`), the statements of a token
//! share proofs (`bundle.rs`), and the lookups' terminals a proof publishes are masked
//! (`mask.rs`). For a column of a generated batch (`poc::Column`): a GEMM may be split-K, as
//! cuBLAS runs some at decode's batch sizes (`splitk.rs`), and FlashAttention's split-KV kernel
//! ends each split with MUFU.LG2 (`lg2.rs`) and weights the splits in its combine kernel
//! (`splitkv.rs`, `combine.rs`). The command line is `main.rs` and `job.rs`.

pub mod air;
pub mod align;
pub mod argmax;
pub mod b3tree;
pub mod bind;
pub mod bf16_add;
pub mod blake3_open;
pub mod blake3_rows;
pub mod bundle;
pub mod cols;
pub mod combine;
pub mod decode;
pub mod embed;
pub mod epilogue;
pub mod ex2;
pub mod export;
#[cfg(test)]
mod faults;
pub mod fma;
pub mod fp32;
pub mod gadgets;
pub mod hidden;
pub mod job;
pub mod lg2;
pub mod mask;
pub mod max_exponent;
pub mod mufu;
pub mod norm;
pub mod normalise;
pub mod poc;
pub mod product;
pub mod range;
pub mod rcp;
pub mod rmsnorm;
pub mod rmsnorm_tree;
pub mod rope;
pub mod silu;
pub mod soft;
pub mod splitk;
pub mod splitkv;
pub mod stark;
pub mod state;
pub mod table;
pub mod value;
pub mod witness;
