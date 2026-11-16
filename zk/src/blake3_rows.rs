//! Rows of `p3_blake3_air::Blake3Air` for given compressions, and its constraints on rows
//! that carry more columns after its own (`embed.rs`).
//!
//! Adapted from p3-blake3-air 0.8.0's `generation.rs` (MIT OR Apache-2.0). Its public
//! `generate_trace_rows` fixes counter = row index, block_len = trace height and flags = 0,
//! as for a benchmark; here every row has its own counter, block length and flags.

use core::array;

use p3_air::utils::u32_to_bits_le;
use p3_air::{Air, AirBuilder, WindowAccess};
use p3_blake3_air::{Blake3Air, Blake3Cols, Blake3State, FullRound, NUM_BLAKE3_COLS};
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;

use crate::b3tree::{self, Compression};

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

/// One row per compression; the number of compressions must be a power of two.
pub fn generate<F: PrimeField64>(inputs: &[Compression]) -> RowMajorMatrix<F> {
    assert!(inputs.len().is_power_of_two());
    let mut trace = RowMajorMatrix::new(F::zero_vec(inputs.len() * NUM_BLAKE3_COLS), NUM_BLAKE3_COLS);
    let (prefix, rows, suffix) = unsafe { trace.values.align_to_mut::<Blake3Cols<F>>() };
    assert!(prefix.is_empty() && suffix.is_empty() && rows.len() == inputs.len());
    rows.par_iter_mut().zip(inputs).for_each(|(row, c)| fill(row, c));
    trace
}

/// `Blake3Air`'s constraints on the first `NUM_BLAKE3_COLS` columns of every row.
pub fn eval<AB: AirBuilder>(builder: &mut AB) {
    Blake3Air {}.eval(&mut Prefix { inner: builder });
}

/// The builder of an AIR whose rows start with `Blake3Air`'s columns, seen with those only.
struct Prefix<'a, AB> {
    inner: &'a mut AB,
}

/// The first `NUM_BLAKE3_COLS` columns of a window.
#[derive(Clone)]
struct PrefixWindow<W>(W);

impl<T, W: WindowAccess<T>> WindowAccess<T> for PrefixWindow<W> {
    fn current_slice(&self) -> &[T] {
        &self.0.current_slice()[..NUM_BLAKE3_COLS]
    }

    fn next_slice(&self) -> &[T] {
        &self.0.next_slice()[..NUM_BLAKE3_COLS]
    }
}

impl<AB: AirBuilder> AirBuilder for Prefix<'_, AB> {
    type F = AB::F;
    type Expr = AB::Expr;
    type Var = AB::Var;
    type PreprocessedWindow = AB::PreprocessedWindow;
    type MainWindow = PrefixWindow<AB::MainWindow>;
    type PublicVar = AB::PublicVar;
    type PeriodicVar = AB::PeriodicVar;

    fn main(&self) -> Self::MainWindow {
        PrefixWindow(self.inner.main())
    }

    fn preprocessed(&self) -> &Self::PreprocessedWindow {
        self.inner.preprocessed()
    }

    fn is_first_row(&self) -> Self::Expr {
        self.inner.is_first_row()
    }

    fn is_last_row(&self) -> Self::Expr {
        self.inner.is_last_row()
    }

    fn is_transition(&self) -> Self::Expr {
        self.inner.is_transition()
    }

    fn assert_zero<I: Into<Self::Expr>>(&mut self, x: I) {
        self.inner.assert_zero(x);
    }
}

fn fill<F: PrimeField64>(row: &mut Blake3Cols<F>, c: &Compression) {
    row.inputs = array::from_fn(|i| u32_to_bits_le(c.block[i]));
    row.chaining_values = array::from_fn(|i| array::from_fn(|j| u32_to_bits_le(c.cv[4 * i + j])));
    row.counter_low = u32_to_bits_le(c.counter as u32);
    row.counter_hi = u32_to_bits_le((c.counter >> 32) as u32);
    row.block_len = u32_to_bits_le(c.block_len);
    row.flags = u32_to_bits_le(c.flags);
    row.initial_row0 = array::from_fn(|i| limbs(c.cv[i]));
    row.initial_row2 = array::from_fn(|i| limbs(b3tree::IV[i]));

    let mut m = c.block;
    let mut state = [
        [c.cv[0], c.cv[1], c.cv[2], c.cv[3]],
        [c.cv[4], c.cv[5], c.cv[6], c.cv[7]],
        [b3tree::IV[0], b3tree::IV[1], b3tree::IV[2], b3tree::IV[3]],
        [c.counter as u32, (c.counter >> 32) as u32, c.block_len, c.flags],
    ];
    for (r, round) in row.full_rounds.iter_mut().enumerate() {
        if r > 0 {
            m = array::from_fn(|i| m[MSG_PERMUTATION[i]]);
        }
        full_round(round, &mut state, &m);
    }

    row.final_round_helpers = array::from_fn(|i| u32_to_bits_le(state[2][i]));
    let out: [u32; 16] = array::from_fn(|i| {
        let k = i % 4;
        match i / 4 {
            0 => state[0][k] ^ state[2][k],
            1 => state[1][k] ^ state[3][k],
            2 => state[2][k] ^ c.cv[k],
            _ => state[3][k] ^ c.cv[4 + k],
        }
    });
    debug_assert_eq!(out, c.output());
    row.outputs = array::from_fn(|i| array::from_fn(|k| u32_to_bits_le(out[4 * i + k])));
}

fn limbs<F: PrimeCharacteristicRing>(x: u32) -> [F; 2] {
    [F::from_u16(x as u16), F::from_u16((x >> 16) as u16)]
}

/// The four column quarter rounds, then the four diagonal ones, each saved after its first
/// and its second half.
fn full_round<F: PrimeField64>(round: &mut FullRound<F>, state: &mut [[u32; 4]; 4], m: &[u32; 16]) {
    let column = |i: usize| [(0, i), (1, i), (2, i), (3, i)];
    let diagonal = |i: usize| [(0, i), (1, (i + 1) % 4), (2, (i + 2) % 4), (3, (i + 3) % 4)];
    for (second, word) in [(false, 0), (true, 1)] {
        for i in 0..4 {
            half_round(state, column(i), m[2 * i + word], second);
        }
        save(if second { &mut round.state_middle } else { &mut round.state_prime }, state);
    }
    for (second, word) in [(false, 0), (true, 1)] {
        for i in 0..4 {
            half_round(state, diagonal(i), m[8 + 2 * i + word], second);
        }
        save(if second { &mut round.state_output } else { &mut round.state_middle_prime }, state);
    }
}

/// Half of a quarter round on the state words at `at`: the first half rotates by 16 and
/// 12, the second by 8 and 7.
fn half_round(state: &mut [[u32; 4]; 4], at: [(usize, usize); 4], m: u32, second: bool) {
    let (rot_1, rot_2) = if second { (8, 7) } else { (16, 12) };
    let [a, b, c, d] = at.map(|(r, i)| state[r][i]);
    let a = a.wrapping_add(b).wrapping_add(m);
    let d = (d ^ a).rotate_right(rot_1);
    let c = c.wrapping_add(d);
    let b = (b ^ c).rotate_right(rot_2);
    for ((r, i), v) in at.into_iter().zip([a, b, c, d]) {
        state[r][i] = v;
    }
}

fn save<F: PrimeCharacteristicRing>(trace: &mut Blake3State<F>, state: &[[u32; 4]; 4]) {
    trace.row0 = array::from_fn(|i| limbs(state[0][i]));
    trace.row1 = array::from_fn(|i| u32_to_bits_le(state[1][i]));
    trace.row2 = array::from_fn(|i| limbs(state[2][i]));
    trace.row3 = array::from_fn(|i| u32_to_bits_le(state[3][i]));
}
