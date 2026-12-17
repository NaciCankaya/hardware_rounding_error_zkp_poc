//! The binding of a sequence's token ids to the client's commitment of them (`poc/tokens.py`).
//!
//! Round one commits a sequence's token ids in R1 under the prover's key, which nobody else
//! holds: a client cannot tell from R1's root whether the ids the proofs are about are the
//! ones it sent and received. So round one also publishes T, a flat commitment of the same
//! bytes (R1's token section: the ids as uint32, padded with zeros to whole chunks) under a key
//! of its own that the prover gives the client with the response. The client recomputes T's
//! root from its tokens and that key; the verifier, who has neither, checks this statement:
//!
//! ```text
//! Tokens       T[j] = R1.tokens[j] for every word j of R1's token section  ("tokens",)
//! ```
//!
//! The AIR has one column, the word, and sends it twice on `hidden::BUS`: as word j of
//! `R1_STREAM` and of `T_STREAM`. A word is on the bus as the openings receive it: its first 16
//! bits (the token id's low half) times 2^16 plus its second. The openings receive every word
//! of the section's chunks once on the first (R1's chunks) and once on the second (T's), with
//! counts that are public (`blake3_open.rs`), so the bus balances only if word j of both
//! messages is the trace's word j: they are equal. There is no other constraint, and so no
//! constraint to test for being needed; `zk/tests/bind.rs` checks that a T that differs from R1
//! in one word, padding included, and a trace word that is neither's are rejected.
//!
//! Zero knowledge: the height and the preprocessed columns depend on the number of token ids
//! only, which the batch's shape gives; the words are in the hidden trace.

use p3_air::{Air, BaseAir, WindowAccess};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;

use crate::hidden::{BUS, MIN_HEIGHT};

/// The streams of R1's words and of T's.
pub const R1_STREAM: usize = 0;
pub const T_STREAM: usize = 1;

#[derive(Clone, Debug)]
pub struct BindAir {
    /// The words of R1's token section: the token ids padded to whole chunks.
    pub words: usize,
}

impl BindAir {
    pub fn height(&self) -> usize {
        self.words.max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace of the words, each as its (first, second) 16 bits; the padding rows send
    /// nothing.
    pub fn trace<F: Field>(&self, words: &[(u16, u16)]) -> RowMajorMatrix<F> {
        assert_eq!(words.len(), self.words, "the words of the token section");
        let mut values = vec![F::ZERO; self.height()];
        for (v, &(first, second)) in values.iter_mut().zip(words) {
            *v = F::from_u32(u32::from(first) << 16 | u32::from(second));
        }
        RowMajorMatrix::new(values, 1)
    }
}

impl<F: Field> BaseAir<F> for BindAir {
    fn width(&self) -> usize {
        1
    }

    /// Per row: its word's index, and 1 if the row is a word of the section.
    fn preprocessed_width(&self) -> usize {
        2
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let values = (0..self.height()).flat_map(|i| [F::from_usize(i), F::from_bool(i < self.words)]).collect();
        Some(RowMajorMatrix::new(values, 2))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(2)
    }
}

impl<AB: InteractionBuilder> Air<AB> for BindAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let word: AB::Expr = builder.main().current_slice()[0].into();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let (index, real) = (schedule[0], schedule[1]);
        for stream in [R1_STREAM, T_STREAM] {
            BUS.send(builder, [AB::Expr::from_usize(stream), index.into(), word.clone()], Count::bounded(real.into(), 1));
        }
    }
}
