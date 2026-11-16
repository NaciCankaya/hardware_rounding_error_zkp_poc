//! Chunk openings of keyed BLAKE3 commitments, with their paths to public roots: the
//! commitments of the sampled-replay PoC as they are (`poc/b3commit.py`), opened inside
//! the proof.
//!
//! Each row is one compression (`p3_blake3_air::Blake3Air`). A `Builder` lists them:
//! - a key: the unkeyed hash of the 32 key bytes, compared with the public key commitment.
//!   The row sends the key (its message words 0..8) on `KEY_BUS` to every row that starts
//!   from it.
//! - a chunk: its blocks in order, the first from the key, each next one from the
//!   chaining value before it. A data word is free, zero (after the end of the message),
//!   or received from `hidden::BUS`: whole, as the two BF16 values of a K-walk operand
//!   word, or each BF16 value of it alone.
//! - a parent: from the key, over two chaining values. Each is that of an earlier row,
//!   received from `CV_BUS`, or free: a sibling on the path, which only the prover knows.
//! - a digest inside a message one level up (a row digest in its tensor's list, a tensor
//!   digest in the commitment's list): the 8 words of that block are received from
//!   `CV_BUS` like a parent's half. The tensor digest of a matrix opened at a private row
//!   comes from the operation's AIR instead (`embed.rs`), as node `EXTERNAL`, and that
//!   AIR's rows start from the key too (`Builder::share_key`).
//! - a root: its chaining value is compared with the public root.
//!
//! Everything public is in preprocessed columns, which the verifier builds from the
//! statement with the same `Builder` over dummy data. The prover's messages are what its
//! openings give (`b3tree::Message`): the chunks the statement reads, and the siblings on
//! their paths.
//!
//! Values are little-endian, as the PoC stores them: BF16 value 2w is the low half of
//! word w. A whole word is received as `hidden::HiddenKWalkAir` sends it, the first value
//! in the high half.

use core::borrow::Borrow;
use std::collections::BTreeMap;

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_blake3_air::{Blake3Air, Blake3Cols, NUM_BLAKE3_COLS};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder, PermutationCheckBus};
use p3_matrix::dense::RowMajorMatrix;

use crate::b3tree::{self, BLOCK_BYTES, BLOCK_WORDS, CHUNK_BYTES, CHUNK_END, CHUNK_START, Compression, Cv, IV, KEYED_HASH, Message, PARENT, ROOT};
use crate::blake3_rows;
use crate::cols::{view, view_mut};
use crate::gadgets::bits_value;
use crate::hidden::{BUS, MIN_HEIGHT};

/// (key index, the key as 8 little-endian words).
pub const KEY_BUS: PermutationCheckBus<'static> = PermutationCheckBus::new("opening keys");
/// (row, its chaining value as 8 little-endian words).
pub const CV_BUS: PermutationCheckBus<'static> = PermutationCheckBus::new("opening chaining values");
/// The node on `CV_BUS` of a digest that the operation's AIR computes and a chunk of the
/// openings lists (`embed.rs`); every row index is below it, so none of the openings' rows
/// sends it.
pub const EXTERNAL: usize = 1 << 32;

const HALVES: usize = 2 * BLOCK_WORDS;

/// The role of one compression.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Step {
    pub counter: u64,
    pub block_len: u32,
    pub flags: u32,
    /// The row starts from the IV: a key commitment.
    pub iv: bool,
    /// The key the row starts from (`keyed`) or commits to (`iv`).
    pub key: usize,
    /// On a key commitment: how many rows start from the key.
    pub key_uses: usize,
    pub keyed: bool,
    /// The next row starts from this row's chaining value.
    pub chain: bool,
    /// Another row reads this row's chaining value.
    pub send: bool,
    /// The rows whose chaining values are message words 0..8 and 8..16.
    pub left: Option<usize>,
    pub right: Option<usize>,
    /// Per message word: it is zero.
    pub zero: [bool; BLOCK_WORDS],
    /// Per message word: how often it is received whole, as word `base` + w of `stream`.
    pub recv: [usize; BLOCK_WORDS],
    pub stream: usize,
    pub base: usize,
    /// Per BF16 value of the block: it is received as value `index` of `stream`, `value_copies`
    /// times (several elements may read one value).
    pub values: [Option<(usize, usize)>; HALVES],
    pub value_copies: [usize; HALVES],
    /// The row's chaining value is this public root or key commitment.
    pub public: Option<Cv>,
}

/// Preprocessed columns: a `Step`.
#[repr(C)]
pub struct ScheduleCols<T> {
    pub node: T,
    pub counter: T,
    pub block_len: T,
    pub flags: T,
    pub iv: T,
    pub key: T,
    pub key_uses: T,
    pub keyed: T,
    pub chain: T,
    pub send: T,
    pub left_on: T,
    pub left: T,
    pub right_on: T,
    pub right: T,
    pub zero: [T; BLOCK_WORDS],
    pub recv: [T; BLOCK_WORDS],
    pub stream: T,
    pub base: T,
    /// Per BF16 value: how often it is received, and as which value of which stream.
    pub sel: [T; HALVES],
    pub value_stream: [T; HALVES],
    pub value_index: [T; HALVES],
    pub root: T,
    pub digest: [T; 8],
}

pub const NUM_SCHEDULE_COLS: usize = size_of::<ScheduleCols<u8>>();

/// A chunk to open.
pub struct Chunk {
    pub index: usize,
    /// Every word inside the message is received this often as word `base` + its index
    /// in the chunk, of `stream`; 0: none.
    pub copies: usize,
    pub stream: usize,
    pub base: usize,
    /// BF16 values received: (index of the value in the chunk, stream, index), once per entry;
    /// the entries of one value name the same stream and index.
    pub values: Vec<(usize, usize, usize)>,
    /// Digests in the chunk: (byte offset in the chunk, the row with that chaining value, or
    /// `EXTERNAL`).
    pub links: Vec<(usize, usize)>,
    /// Whole blocks of the chunk received as words of a stream: several rows of a tensor in one
    /// chunk, each a K-walk operand of its own. Not together with `copies`.
    pub ranges: Vec<WordRange>,
}

/// Words [first, first + len) of a chunk, whole blocks, each received `copies` times: word
/// first + i as word `base` + i of `stream`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordRange {
    pub first: usize,
    pub len: usize,
    pub stream: usize,
    pub base: usize,
    pub copies: usize,
}

impl Chunk {
    pub fn free(index: usize) -> Self {
        Self { index, copies: 0, stream: 0, base: 0, values: vec![], links: vec![], ranges: vec![] }
    }
}

/// Lists the compressions of a statement, with their inputs.
#[derive(Default)]
pub struct Builder {
    pub steps: Vec<Step>,
    pub rows: Vec<Compression>,
    /// (the row of its commitment, the key, the rows of operation AIRs that start from it).
    keys: Vec<(usize, Cv, usize)>,
}

impl Builder {
    fn push(&mut self, step: Step, cv: Cv, block: [u32; 16]) -> (usize, Cv) {
        let c = Compression { cv, block, counter: step.counter, block_len: step.block_len, flags: step.flags };
        self.steps.push(step);
        self.rows.push(c);
        (self.rows.len() - 1, c.cv_out())
    }

    /// A key with its public commitment. Returns the key's index.
    pub fn key(&mut self, key: Cv, commitment: Cv) -> usize {
        let id = self.keys.len();
        let mut zero = [false; BLOCK_WORDS];
        zero[8..].fill(true);
        let step = Step { block_len: 32, flags: CHUNK_START | CHUNK_END | ROOT, iv: true, key: id, zero, public: Some(commitment), ..Step::default() };
        let block = core::array::from_fn(|w| if w < 8 { key[w] } else { 0 });
        let (row, _) = self.push(step, IV, block);
        self.keys.push((row, key, 0));
        id
    }

    /// `rows` rows of an operation's AIR start from the key (`embed.rs`).
    pub fn share_key(&mut self, key: usize, rows: usize) {
        self.keys[key].2 += rows;
    }

    /// Opens chunks of a message under a key: their compressions and every parent on
    /// their paths. Returns the row of the message's root and its chaining value. Fails if
    /// the message lacks a chunk or a sibling this needs, or if it differs from what the
    /// opened chunks hash to: in a node on a path, or in a digest a chunk links.
    pub fn open(&mut self, key: usize, m: &Message, mut chunks: Vec<Chunk>) -> Result<(usize, Cv), String> {
        let k = self.keys[key].1;
        let sizes = b3tree::level_sizes(m.num_chunks());
        chunks.sort_by_key(|c| c.index);
        let mut known: BTreeMap<usize, (usize, Cv)> = BTreeMap::new();
        for chunk in &chunks {
            let bytes = m.chunk(chunk.index)?;
            let n = b3tree::num_blocks(bytes.len());
            let mut cv = k;
            let mut row = 0;
            for j in 0..n {
                let (mut block, len) = b3tree::block(&bytes, j);
                let mut step = Step { counter: chunk.index as u64, block_len: len, flags: KEYED_HASH, key, keyed: j == 0, chain: j + 1 < n, ..Step::default() };
                if j == 0 {
                    step.flags |= CHUNK_START;
                }
                if j == n - 1 {
                    step.flags |= CHUNK_END | if sizes.len() == 1 { ROOT } else { 0 };
                }
                step.stream = chunk.stream;
                step.base = chunk.base + BLOCK_WORDS * j;
                for w in 0..BLOCK_WORDS {
                    step.zero[w] = 4 * w >= len as usize;
                    if !step.zero[w] {
                        step.recv[w] = chunk.copies;
                    }
                }
                let first = BLOCK_WORDS * j;
                if let Some(r) = chunk.ranges.iter().find(|r| r.first <= first && first < r.first + r.len) {
                    assert!(chunk.copies == 0 && r.first % BLOCK_WORDS == 0 && r.len % BLOCK_WORDS == 0, "a word range is whole blocks, without `copies`");
                    assert!(4 * (first + BLOCK_WORDS) <= bytes.len(), "a word range lies inside the message");
                    (step.stream, step.base) = (r.stream, r.base + first - r.first);
                    step.recv = [r.copies; BLOCK_WORDS];
                }
                for &(v, stream, index) in chunk.values.iter().filter(|v| v.0 / HALVES == j) {
                    assert!(step.values[v % HALVES].is_none_or(|s| s == (stream, index)) && step.recv == [0; BLOCK_WORDS], "value {v} is received as two values");
                    step.values[v % HALVES] = Some((stream, index));
                    step.value_copies[v % HALVES] += 1;
                }
                for &(offset, child) in chunk.links.iter().filter(|l| l.0 / BLOCK_BYTES == j) {
                    let half = match offset % BLOCK_BYTES {
                        0 => &mut step.left,
                        32 => &mut step.right,
                        o => panic!("digest at offset {o} of a block"),
                    };
                    assert!(half.is_none());
                    *half = Some(child);
                    // the operation's AIR sends an external digest; the trace takes the
                    // message's bytes
                    if child == EXTERNAL {
                        continue;
                    }
                    assert!(!self.steps[child].send);
                    self.steps[child].send = true;
                    let (at, digest) = (offset % BLOCK_BYTES / 4, self.rows[child].cv_out());
                    if !m.is_dummy() && block[at..at + 8] != digest {
                        return Err(format!("chunk {} does not hold the opened digest at byte {offset}", chunk.index));
                    }
                    block[at..at + 8].copy_from_slice(&digest);
                }
                (row, cv) = self.push(step, cv, block);
            }
            assert!(known.insert(chunk.index, (row, cv)).is_none(), "chunk {} opened twice", chunk.index);
        }
        for (l, &size) in sizes.iter().enumerate() {
            if let Some((i, _)) = known.iter().find(|&(&i, &(_, cv))| m.given(l, i).is_some_and(|g| g != cv)) {
                return Err(format!("node {i} of level {l} on a path is not what the opened chunks hash to"));
            }
            if l + 1 == sizes.len() {
                break;
            }
            let mut next = BTreeMap::new();
            let parents: Vec<usize> = known.keys().map(|i| i / 2).collect();
            for j in parents {
                if next.contains_key(&j) {
                    continue;
                }
                let (li, ri) = (2 * j, 2 * j + 1);
                if ri >= size {
                    next.insert(j, known[&li]);
                    continue;
                }
                let mut step = Step { block_len: BLOCK_BYTES as u32, flags: KEYED_HASH | PARENT, key, keyed: true, ..Step::default() };
                if sizes[l + 1] == 1 {
                    step.flags |= ROOT;
                }
                let mut block = [0; 16];
                for (i, half, words) in [(li, &mut step.left, 0), (ri, &mut step.right, 8)] {
                    let cv = match known.get(&i) {
                        Some(&(row, cv)) => {
                            *half = Some(row);
                            self.steps[row].send = true;
                            cv
                        }
                        None => m.node(l, i)?,
                    };
                    block[words..words + 8].copy_from_slice(&cv);
                }
                next.insert(j, self.push(step, k, block));
            }
            known = next;
        }
        Ok(known[&0])
    }

    /// The row's chaining value is public.
    pub fn publish(&mut self, row: usize, digest: Cv) {
        self.steps[row].public = Some(digest);
    }

    pub fn finish(mut self) -> (OpenAir, Vec<Compression>) {
        for (id, &(row, _, shared)) in self.keys.iter().enumerate() {
            self.steps[row].key_uses = self.steps.iter().filter(|s| s.keyed && s.key == id).count() + shared;
        }
        (OpenAir { steps: self.steps }, self.rows)
    }
}

/// The compressions of a list of openings.
#[derive(Clone, Debug)]
pub struct OpenAir {
    pub steps: Vec<Step>,
}

impl OpenAir {
    pub fn height(&self) -> usize {
        self.steps.len().max(MIN_HEIGHT).next_power_of_two()
    }

    fn max_key_uses(&self) -> u32 {
        self.steps.iter().map(|s| s.key_uses).max().unwrap_or(0).max(1) as u32
    }

    fn max_copies(&self) -> u32 {
        self.steps.iter().flat_map(|s| s.recv).max().unwrap_or(0) as u32
    }

    fn has_values(&self) -> bool {
        self.steps.iter().any(|s| s.values.iter().any(Option::is_some))
    }

    fn max_value_copies(&self) -> u32 {
        self.steps.iter().flat_map(|s| s.value_copies).max().unwrap_or(0).max(1) as u32
    }

    /// The trace for the compressions of the builder, padded with compressions of zeros.
    pub fn trace<F: PrimeField64>(&self, mut rows: Vec<Compression>) -> RowMajorMatrix<F> {
        assert_eq!(rows.len(), self.steps.len());
        rows.resize(self.height(), Compression::default());
        blake3_rows::generate(&rows)
    }
}

impl<F: Field> BaseAir<F> for OpenAir {
    fn width(&self) -> usize {
        NUM_BLAKE3_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        for (r, (step, cols)) in self.steps.iter().zip(values.chunks_mut(NUM_SCHEDULE_COLS)).enumerate() {
            let s: &mut ScheduleCols<F> = view_mut(cols);
            s.node = F::from_usize(r);
            s.counter = F::from_u64(step.counter);
            s.block_len = F::from_u32(step.block_len);
            s.flags = F::from_u32(step.flags);
            s.iv = F::from_bool(step.iv);
            s.key = F::from_usize(step.key);
            s.key_uses = F::from_usize(step.key_uses);
            s.keyed = F::from_bool(step.keyed);
            s.chain = F::from_bool(step.chain);
            s.send = F::from_bool(step.send);
            if let Some(l) = step.left {
                s.left_on = F::ONE;
                s.left = F::from_usize(l);
            }
            if let Some(rr) = step.right {
                s.right_on = F::ONE;
                s.right = F::from_usize(rr);
            }
            s.zero = step.zero.map(F::from_bool);
            s.recv = step.recv.map(F::from_usize);
            s.stream = F::from_usize(step.stream);
            s.base = F::from_usize(step.base);
            for (half, value) in step.values.iter().enumerate() {
                if let Some((stream, index)) = *value {
                    s.sel[half] = F::from_usize(step.value_copies[half]);
                    s.value_stream[half] = F::from_usize(stream);
                    s.value_index[half] = F::from_usize(index);
                }
            }
            if let Some(d) = step.public {
                s.root = F::ONE;
                s.digest = d.map(F::from_u32);
            }
        }
        Some(RowMajorMatrix::new(values, NUM_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        let idx: Vec<usize> = (0..NUM_BLAKE3_COLS).collect();
        let cols: &Blake3Cols<usize> = idx.as_slice().borrow();
        cols.chaining_values.iter().flatten().flatten().copied().collect()
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

/// Chaining value word w (8 words in 2 groups of 4).
pub fn cv_word<T>(cv: &[[[T; 32]; 4]], w: usize) -> &[T; 32] {
    &cv[w / 4][w % 4]
}

impl<AB: InteractionBuilder> Air<AB> for OpenAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        Blake3Air {}.eval(builder);

        let main = builder.main();
        let local: &Blake3Cols<AB::Var> = main.current_slice().borrow();
        let next: &Blake3Cols<AB::Var> = main.next_slice().borrow();
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &ScheduleCols<AB::Var> = view(&schedule);
        let le = |bits: &[AB::Var; 32]| bits_value::<AB>(bits);
        let h_in: Vec<AB::Expr> = (0..8).map(|w| le(cv_word(&local.chaining_values, w))).collect();
        let h_out: Vec<AB::Expr> = (0..8).map(|w| le(cv_word(&local.outputs, w))).collect();
        let m: Vec<AB::Expr> = local.inputs.iter().map(le).collect();

        builder.assert_eq(le(&local.counter_low), s.counter);
        builder.assert_zero(le(&local.counter_hi));
        builder.assert_eq(le(&local.block_len), s.block_len);
        builder.assert_eq(le(&local.flags), s.flags);

        // what the row starts from: the IV, the chaining value before it, or its key
        for w in 0..8 {
            builder.when(s.iv).assert_eq(h_in[w].clone(), AB::Expr::from_u32(IV[w]));
            builder.when_transition().when(s.chain).assert_eq(le(cv_word(&next.chaining_values, w)), h_out[w].clone());
        }
        let with = |id: AB::Var, words: &[AB::Expr]| core::iter::once(id.into()).chain(words.iter().cloned()).collect::<Vec<_>>();
        KEY_BUS.send(builder, with(s.key, &m[..8]), Count::bounded(s.key_uses.into(), self.max_key_uses()));
        KEY_BUS.receive(builder, with(s.key, &h_in), Count::bounded(s.keyed.into(), 1));

        // chaining values of other rows: a parent's halves, digests in a message
        CV_BUS.send(builder, with(s.node, &h_out), Count::bounded(s.send.into(), 1));
        CV_BUS.receive(builder, with(s.left, &m[..8]), Count::bounded(s.left_on.into(), 1));
        CV_BUS.receive(builder, with(s.right, &m[8..]), Count::bounded(s.right_on.into(), 1));

        // the message words
        let (copies, values) = (self.max_copies(), self.has_values());
        for (w, bits) in local.inputs.iter().enumerate() {
            builder.when(s.zero[w]).assert_zero(m[w].clone());
            let half = |h: usize| bits_value::<AB>(&bits[16 * h..16 * h + 16]);
            if copies > 0 {
                let word = half(0) * AB::Expr::from_u32(1 << 16) + half(1);
                BUS.receive(builder, [s.stream.into(), s.base.into() + AB::Expr::from_usize(w), word], Count::bounded(s.recv[w].into(), copies));
            }
            if values {
                for h in 0..2 {
                    let i = 2 * w + h;
                    BUS.receive(builder, [s.value_stream[i].into(), s.value_index[i].into(), half(h)], Count::bounded(s.sel[i].into(), self.max_value_copies()));
                }
            }
        }

        // public roots and key commitments
        for (h, &d) in h_out.iter().zip(&s.digest) {
            builder.when(s.root).assert_eq(h.clone(), d);
        }
    }
}

/// The chunks that hold bytes [lo, hi) of a message.
pub fn chunks_of(lo: usize, hi: usize) -> core::ops::Range<usize> {
    lo / CHUNK_BYTES..(hi - 1) / CHUNK_BYTES + 1
}
