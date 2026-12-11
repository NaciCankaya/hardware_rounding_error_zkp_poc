//! The embedding lookup: `embed` of `poc/slices.py`, R2's `embed` = row `token_id` of
//! `embed.w`, the token id being R1's at the token's leaf of `tokens`. The token id is private,
//! and so is which row is opened: this AIR opens the row up to `embed.w`'s tensor digest with
//! the same rows and preprocessed columns for every index, and the openings take that digest
//! into W's list of tensor digests, up to W's root (`poc.rs`: `Op::Embed`, whose plan opens
//! `embed.w` at a private row, `Plan::indexed`).
//!
//! `embed.w` is committed row by row (`b3commit.Hier`): row i's digest D = BLAKE3_K(row i),
//! and the tensor digest is BLAKE3_K of the list of the V row digests, entry i at bytes
//! 32i .. 32i + 32. The PoC's verifier reads row i as `b3commit.read_hier` does in row mode,
//! with the chunk of the list that holds entry i hashed up to the tensor digest by
//! `blake3.opening_root`:
//!
//! ```text
//! read_hier, row i of embed.w:
//!     D  = BLAKE3_K(row)                              hash_many: the row's chunks and tree
//!     D == entry i of the list                        in chunk c = i / 32
//!     gd = opening_root(K, chunk c, c, n, path, 32V)  n = ⌈32V / 1024⌉ chunks
//!     gd == entry embed.w of W's list of tensor digests, opened up to W's root
//!
//! opening_root(K, chunk, index, n, path, len):
//!     clen = min(1024, len - 1024 index), q = max(1, ⌈clen / 64⌉)
//!     node = K
//!     for j in 0 .. q:
//!         flags = KEYED_HASH | (CHUNK_START if j = 0)
//!                            | (CHUNK_END | (ROOT if n = 1) if j = q - 1)
//!         node  = compress(node, block j of chunk, counter index, min(64, clen - 64j), flags)
//!     i = index
//!     for level, sib in enumerate(path):              sizes = level_sizes(n), L = len(path)
//!         if (i ^ 1) < sizes[level]:
//!             node = compress(K, (sib, node) if i & 1 else (node, sib), counter 0, 64,
//!                             KEYED_HASH | PARENT | (ROOT if sizes[level + 1] = 1))
//!         i >>= 1                                     else node is carried up
//!     return node
//! ```
//!
//! Of the list's n chunks, entry i is in chunk c = i / 32, block j = i % 32 / 2, half
//! h = i % 2. One row per compression, as in `blake3_open::OpenAir`:
//!
//! ```text
//! the row    its chunks' blocks, then the parents of its tree up to D (`b3tree`), linked on
//!            `LINKS`; each block sends its words as words of stream 1 (the first BF16 value
//!            in the high half), which R2's embed receives
//! chunk c    of the list: its B blocks (16, or a one-chunk list's), counter c; D is received
//!            in block j, half h
//! the path   L rows, one per level of the list's tree, from chunk c to the list's root, which
//!            the last sends as node `EXTERNAL` on `CV_BUS`
//! ```
//!
//! The rows that start from the key receive it on `KEY_BUS` from the openings' row of W's key
//! commitment, which counts them (`blake3_open::Builder::share_key`); `key` is that row's key
//! index, which the openings of the statement, or of its bundle, give (`Statement::airs`,
//! `bundle::Bundle::airs`). The index is in columns
//! that are the same on every row and constrained on row 0 (`IndexCols`): c's bits c_l,
//! e_l = [c >> l = (n - 1) >> l], j one-hot, h, the token id's halves lo and hi, and the bits
//! of V - 1 - i.
//!
//! Soundness: the opened row is row `token_id` and no other.
//!   1. Token id: row 0 sends lo and hi as value 0 of stream 0 (halves 0 and 1), which the
//!      openings receive as the 16-bit halves of the token's leaf of `tokens`: lo + 2^16 hi is
//!      the committed id, and it is i = 32c + 2j + h (integers below 2^32: c < 2^15).
//!      V - 1 - i is a sum of bits, so i < V and c < n.
//!   2. The row: its rows hash the row's bytes as `b3tree` does, with public counters,
//!      lengths and flags, so D = BLAKE3_K(row); its words are R2's embed, bit for bit.
//!   3. Counter binding: every block of chunk c has counter_low = Σ c_l 2^l, counter_hi = 0.
//!      Its lengths, flags and zero words are a full chunk's, or, if c is the list's last
//!      chunk (e_0 = 1), the last chunk's (clen the tail, q blocks; the rows after block
//!      q - 1 compute what they please, and nothing reads them). The chunk's chaining value
//!      is its last block's output (`rise`: block 15, or q - 1): `opening_root`'s first loop.
//!   4. Offset selection: `pick` is block j's one-hot bit times 1 - h or h, so exactly one row
//!      and half receive D from D's row, which sends it once: the 8 words of entry 2j + h of
//!      chunk c are D.
//!   5. Directions and tree shape: `node` carries the chaining value up, level l's row places
//!      it left if c_l = 0 and right if c_l = 1 (`i & 1`, i = c >> l; the other half is free:
//!      a sibling), and the next level's node is this row's output, or the same node where
//!      the level carries it. `opening_root` carries node i up where `(i ^ 1) < sizes[l]`
//!      fails: sizes[l] = ⌈n / 2^l⌉ = ((n - 1) >> l) + 1 and i ≤ (n - 1) >> l, so it fails
//!      iff i is even and i = (n - 1) >> l, that is iff e_l = 1 and (n - 1) >> l is even
//!      (`carry`, preprocessed); e_l = Π_{k ≥ l} [c_k = (n - 1)_k]. A carried level's row
//!      computes a compression that nothing reads. The last level, whose two nodes both
//!      exist (sizes[L - 1] = 2), is never carried and has ROOT: its output is the list's
//!      root, which the openings place at `embed.w`'s entry of W's list of tensor digests.
//!      For n = 1 there is no level, and chunk c = 0 is the list (ROOT on its last block).
//!
//! So every row is the compression BLAKE3's tree applies on chunk c's path, with its counter,
//! length, flags and child on its side: by collision resistance chunk c is the committed
//! list's, its entry i is D, and the row is row i, the token id's.
//!
//! Revealed: nothing about the index. The rows and the preprocessed columns depend on the
//! row's length, V and the key's index only: every index has B block rows and L level rows,
//! dummies where its path carries a node or its chunk ends early; the rest is the hidden
//! trace.
//!
//! The degree is 3: `rise` and `pick` are columns, and the private selections are products of
//! a preprocessed flag, a bit and a linear form.

use core::borrow::Borrow;

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_blake3_air::{Blake3Cols, NUM_BLAKE3_COLS};
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder, PermutationCheckBus};
use p3_matrix::dense::RowMajorMatrix;

use crate::b3tree::{self, BLOCK_BYTES, BLOCK_WORDS, CHUNK_BYTES, CHUNK_END, CHUNK_START, Compression, Cv, KEYED_HASH, Message, PARENT, ROOT};
use crate::blake3_open::{CV_BUS, EXTERNAL, KEY_BUS, cv_word};
use crate::blake3_rows;
use crate::cols::{view, view_mut};
use crate::gadgets::{bits_value, not};
use crate::hidden::{BUS, MIN_HEIGHT};

/// (row, its chaining value): the row's tree, and D to its entry.
pub const LINKS: PermutationCheckBus<'static> = PermutationCheckBus::new("embedding row chaining values");

/// The streams on `hidden::BUS`: the token id, the row's words.
pub const ID_STREAM: usize = 0;
pub const ROW_STREAM: usize = 1;

/// Levels of the list's tree and bits of V - 1 - i, at most: V ≤ 2^20 rows
/// (`poc::Statement::check`), 2^15 chunks.
pub const MAX_LEVELS: usize = 15;
pub const MAX_ID_BITS: usize = 20;

/// The blocks of a chunk; the bytes of an entry of the list (a row digest), and the entries of
/// a chunk: entry i is entry i % ENTRIES of chunk i / ENTRIES.
const CHUNK_BLOCKS: usize = CHUNK_BYTES / BLOCK_BYTES;
const ENTRY_BYTES: usize = 32;
const ENTRIES: usize = CHUNK_BYTES / ENTRY_BYTES;
/// The radix of the token id's halves, which the openings receive as 16-bit values:
/// i = lo + ID_RADIX·hi.
const ID_RADIX: usize = 1 << 16;

/// The index, the same on every row.
#[repr(C)]
pub struct IndexCols<T> {
    /// The token id's halves, as R1 holds it: lo + 2^16·hi = i. **Reference value**
    /// (`aux["token_id"]` in `Token.inputs`).
    pub lo: T,
    pub hi: T,
    /// Bit l of c: the list's chunk, and its node's side at level l. **Proof helper**, and so
    /// are the rest.
    pub chunk: [T; MAX_LEVELS],
    /// e_l, l < L: c >> l = (n - 1) >> l.
    pub last: [T; MAX_LEVELS],
    /// j, one-hot.
    pub block: [T; CHUNK_BLOCKS],
    /// h.
    pub half: T,
    /// The bits of V - 1 - i.
    pub below: [T; MAX_ID_BITS],
}

const NUM_INDEX_COLS: usize = size_of::<IndexCols<u8>>();

#[repr(C)]
pub struct EmbedCols<T> {
    pub index: IndexCols<T>,
    /// The chaining value carried up: on level l's row, node c >> l of level l. **Proof
    /// helper**.
    pub node: [T; 8],
    /// 1 iff the next row's node is this row's output: chunk c's last block, a level that is
    /// not carried. **Proof helper**.
    pub rise: T,
    /// 1 iff the row holds D in its left or its right half: block j of chunk c. **Proof
    /// helper**.
    pub pick: [T; 2],
}

pub const NUM_EMBED_COLS: usize = size_of::<EmbedCols<u8>>();

/// Preprocessed columns: a row's role.
#[repr(C)]
pub struct EmbedScheduleCols<T> {
    /// The row, its node on `LINKS`.
    pub node: T,
    pub counter: T,
    pub block_len: T,
    pub flags: T,
    /// Per message word: it is zero.
    pub zero: [T; BLOCK_WORDS],
    /// On a block of chunk c: what c being the list's last chunk adds to block_len, flags and
    /// zero.
    pub last_block_len: T,
    pub last_flags: T,
    pub last_zero: [T; BLOCK_WORDS],
    pub keyed: T,
    pub chain: T,
    pub send: T,
    pub left_on: T,
    pub left: T,
    pub right_on: T,
    pub right: T,
    /// On a block of the row: per word, it is sent as word base + w of `ROW_STREAM`.
    pub out: [T; BLOCK_WORDS],
    pub base: T,
    /// On block j of chunk c: 1 at j.
    pub block: [T; CHUNK_BLOCKS],
    /// On a block of chunk c: it ends chunk c if c is not the list's last chunk, or if the list
    /// is one chunk (set on its last block, and `last_end` 0); what c being the last adds.
    pub end: T,
    pub last_end: T,
    /// On level l: 1 at l; and 1 at l if (n - 1) >> l is even, so that its node may be carried.
    pub level: [T; MAX_LEVELS],
    pub carry: [T; MAX_LEVELS],
    /// The row of the list's root.
    pub root: T,
    /// Row 0: it sends the token id, and the index columns are constrained there.
    pub id: T,
}

pub const NUM_SCHEDULE_COLS: usize = size_of::<EmbedScheduleCols<u8>>();

#[derive(Clone, Copy, Debug)]
enum Kind {
    /// Block `block` of chunk `chunk` of the row.
    Row { chunk: usize, block: usize },
    /// A parent of the row's tree, of these rows.
    Parent { left: usize, right: usize },
    /// Block j of chunk c: whether it ends the chunk if c is not the list's last chunk (or the
    /// list is one chunk), and if c is the last; its block_len and flags if c is the last
    /// (past the last chunk's end: 64, no chunk flag).
    Block { j: usize, end: bool, last_end: bool, last_len: u32, last_flags: u32 },
    /// Level l of the path, and whether (n - 1) >> l is even.
    Level { l: usize, carry: bool },
}

#[derive(Clone, Copy, Debug)]
struct Role {
    kind: Kind,
    counter: u64,
    block_len: u32,
    flags: u32,
    keyed: bool,
    chain: bool,
    send: bool,
    root: bool,
}

impl Role {
    fn new(kind: Kind, block_len: u32, flags: u32) -> Self {
        Self { kind, counter: 0, block_len, flags, keyed: true, chain: false, send: false, root: false }
    }
}

/// The flags of block j of a chunk of `blocks` blocks; `root`: the chunk is the message.
fn chunk_flags(j: usize, blocks: usize, root: bool) -> u32 {
    let mut flags = KEYED_HASH;
    if j == 0 {
        flags |= CHUNK_START;
    }
    if j + 1 == blocks {
        flags |= CHUNK_END | if root { ROOT } else { 0 };
    }
    flags
}

/// The length of block j of a chunk of `len` bytes.
fn block_len(len: usize, j: usize) -> u32 {
    (len - BLOCK_BYTES * j).min(BLOCK_BYTES) as u32
}

/// The opening of row i of a matrix of W.
#[derive(Clone, Debug)]
pub struct EmbedAir {
    /// V: the matrix's rows.
    pub entries: usize,
    /// The commitment's key on `KEY_BUS`.
    pub key: usize,
    roles: Vec<Role>,
    /// The row of D.
    digest: usize,
}

impl EmbedAir {
    /// The AIR for rows of `row` bytes of a matrix of `entries` rows, under key `key`.
    pub fn new(row: usize, entries: usize, key: usize) -> Self {
        let mut roles: Vec<Role> = vec![];
        // the row: its chunks, then its tree's parents, level by level
        let row_chunks = row.div_ceil(CHUNK_BYTES);
        let mut nodes = vec![];
        for chunk in 0..row_chunks {
            let len = CHUNK_BYTES.min(row - CHUNK_BYTES * chunk);
            let blocks = b3tree::num_blocks(len);
            for block in 0..blocks {
                let role = Role::new(Kind::Row { chunk, block }, block_len(len, block), chunk_flags(block, blocks, row_chunks == 1));
                roles.push(Role { counter: chunk as u64, keyed: block == 0, chain: block + 1 < blocks, ..role });
            }
            nodes.push(roles.len() - 1);
        }
        while nodes.len() > 1 {
            let flags = KEYED_HASH | PARENT | if nodes.len() == 2 { ROOT } else { 0 };
            let mut up = vec![];
            for pair in nodes.chunks(2) {
                if let &[left, right] = pair {
                    roles[left].send = true;
                    roles[right].send = true;
                    roles.push(Role::new(Kind::Parent { left, right }, BLOCK_BYTES as u32, flags));
                    up.push(roles.len() - 1);
                } else {
                    up.push(pair[0]);
                }
            }
            nodes = up;
        }
        let digest = nodes[0];
        roles[digest].send = true;
        // chunk c: a full chunk, or the list's last, of `tail` bytes (`opening_root`'s clen)
        // and q blocks
        let list = ENTRY_BYTES * entries;
        let n = list.div_ceil(CHUNK_BYTES);
        let tail = list - CHUNK_BYTES * (n - 1);
        let (blocks, q) = (b3tree::num_blocks(CHUNK_BYTES.min(list)), b3tree::num_blocks(tail));
        for j in 0..blocks {
            let (last_len, last_flags) = if j < q { (block_len(tail, j), chunk_flags(j, q, n == 1)) } else { (BLOCK_BYTES as u32, KEYED_HASH) };
            let (len, flags) = if n == 1 { (last_len, last_flags) } else { (BLOCK_BYTES as u32, chunk_flags(j, blocks, false)) };
            let end = if n == 1 { j + 1 == q } else { j + 1 == blocks };
            let role = Role::new(Kind::Block { j, end, last_end: j + 1 == q, last_len, last_flags }, len, flags);
            roles.push(Role { keyed: j == 0, chain: j + 1 < blocks, ..role });
        }
        // the path
        let levels = b3tree::level_sizes(n).len() - 1;
        for l in 0..levels {
            let flags = KEYED_HASH | PARENT | if l + 1 == levels { ROOT } else { 0 };
            roles.push(Role::new(Kind::Level { l, carry: (n - 1) >> l & 1 == 0 }, BLOCK_BYTES as u32, flags));
        }
        roles.last_mut().unwrap().root = true;
        Self { entries, key, roles, digest }
    }

    /// n: the list's chunks.
    fn chunks(&self) -> usize {
        (ENTRY_BYTES * self.entries).div_ceil(CHUNK_BYTES)
    }

    /// L: the levels of the list's tree.
    fn levels(&self) -> usize {
        b3tree::level_sizes(self.chunks()).len() - 1
    }

    /// The bits of V - 1.
    fn id_bits(&self) -> usize {
        (usize::BITS - (self.entries - 1).leading_zeros()) as usize
    }

    /// The rows that start from the key.
    pub fn keyed_rows(&self) -> usize {
        self.roles.iter().filter(|r| r.keyed).count()
    }

    pub fn height(&self) -> usize {
        self.roles.len().max(MIN_HEIGHT).next_power_of_two()
    }

    /// The trace for row `index`: the row's message, the list's message with chunk c and its
    /// path opened, and the key. Returns it and the list's root. Fails if the openings lack
    /// a chunk or a sibling, or if chunk c does not hold the row's digest.
    pub fn trace<F: PrimeField64>(&self, key: Cv, index: usize, row: &Message, list: &Message) -> Result<(RowMajorMatrix<F>, Cv), String> {
        if index >= self.entries {
            return Err(format!("row {index} of {}", self.entries));
        }
        // entry i: chunk c, block j, half h
        let (n, c, j, h) = (self.chunks(), index / ENTRIES, index % ENTRIES / 2, index % 2);
        let chunk = list.chunk(c)?;
        let is_last = c + 1 == n;
        let mut rows: Vec<Compression> = Vec::with_capacity(self.height());
        // per row: the node it holds, whether it rises, its picks
        let mut cols = Vec::with_capacity(self.height());
        let mut node = [0; 8];
        for role in &self.roles {
            let start = if role.keyed { key } else { rows.last().unwrap().cv_out() };
            let (mut c_in, mut rise, mut pick) = (Compression { cv: start, counter: role.counter, block_len: role.block_len, flags: role.flags, ..Compression::default() }, false, [false; 2]);
            match role.kind {
                Kind::Row { chunk, block } => c_in.block = b3tree::block(&row.chunk(chunk)?, block).0,
                Kind::Parent { left, right } => c_in.block = core::array::from_fn(|w| if w < 8 { rows[left].cv_out()[w] } else { rows[right].cv_out()[w - 8] }),
                Kind::Block { j: block, end, last_end, last_len, last_flags } => {
                    c_in.block = b3tree::block(&chunk, block).0;
                    c_in.counter = c as u64;
                    if is_last {
                        (c_in.block_len, c_in.flags) = (last_len, last_flags);
                    }
                    rise = if is_last { last_end } else { end };
                    pick = [block == j && h == 0, block == j && h == 1];
                    if block == j && c_in.block[8 * h..8 * h + 8] != rows[self.digest].cv_out() {
                        return Err(format!("chunk {c} of the row digests does not hold the row's digest at entry {index}"));
                    }
                }
                Kind::Level { l, carry } => {
                    let at = c >> l;
                    rise = !(carry && at == (n - 1) >> l);
                    let sibling = if rise { list.node(l, at ^ 1)? } else { [0; 8] };
                    let (left, right) = if at & 1 == 1 { (sibling, node) } else { (node, sibling) };
                    c_in.block = core::array::from_fn(|w| if w < 8 { left[w] } else { right[w - 8] });
                }
            }
            cols.push((node, rise, pick));
            if rise {
                node = c_in.cv_out();
            }
            rows.push(c_in);
        }
        let height = self.height();
        rows.resize(height, Compression::default());
        let blake = blake3_rows::generate::<F>(&rows);
        let width = NUM_BLAKE3_COLS + NUM_EMBED_COLS;
        let mut values = F::zero_vec(height * width);
        for (r, out) in values.chunks_mut(width).enumerate() {
            out[..NUM_BLAKE3_COLS].copy_from_slice(&blake.values[r * NUM_BLAKE3_COLS..(r + 1) * NUM_BLAKE3_COLS]);
            let e: &mut EmbedCols<F> = view_mut(&mut out[NUM_BLAKE3_COLS..]);
            fill_index(&mut e.index, index, self.levels(), n, self.entries);
            let (held, rise, pick) = cols.get(r).copied().unwrap_or((node, false, [false; 2]));
            e.node = held.map(F::from_u32);
            e.rise = F::from_bool(rise);
            e.pick = pick.map(F::from_bool);
        }
        Ok((RowMajorMatrix::new(values, width), node))
    }
}

/// The index columns for entry i of a list of n chunks, L levels, V entries.
fn fill_index<F: Field>(x: &mut IndexCols<F>, i: usize, levels: usize, n: usize, entries: usize) {
    let (c, j, h) = (i / ENTRIES, i % ENTRIES / 2, i % 2);
    (x.lo, x.hi) = (F::from_usize(i % ID_RADIX), F::from_usize(i / ID_RADIX));
    for l in 0..levels {
        x.chunk[l] = F::from_bool(c >> l & 1 == 1);
        x.last[l] = F::from_bool(c >> l == (n - 1) >> l);
    }
    x.block[j] = F::ONE;
    x.half = F::from_bool(h == 1);
    x.below = core::array::from_fn(|k| F::from_bool((entries - 1 - i) >> k & 1 == 1));
}

/// The index's constraints, for the row of `builder`: c's bits (none past L), e_l, j one-hot,
/// h, and i < V. Returns c and e_0.
fn eval_index<AB: AirBuilder>(builder: &mut AB, x: &IndexCols<AB::Var>, levels: usize, n: usize, entries: usize, id_bits: usize) -> (AB::Expr, AB::Expr) {
    for l in 0..MAX_LEVELS {
        if l >= levels {
            builder.assert_zero(x.chunk[l]);
            builder.assert_zero(x.last[l]);
            continue;
        }
        // e_l = e_{l+1} · [c_l = (n - 1)_l], e_L = 1
        builder.assert_bool(x.chunk[l]);
        let same = if (n - 1) >> l & 1 == 1 { x.chunk[l].into() } else { not::<AB>(x.chunk[l]) };
        let above = if l + 1 < levels { x.last[l + 1].into() } else { AB::Expr::ONE };
        builder.assert_eq(x.last[l], above * same);
    }
    let c = bits_value::<AB>(&x.chunk[..levels]);
    let mut j = AB::Expr::ZERO;
    for (k, &bit) in x.block.iter().enumerate() {
        builder.assert_bool(bit);
        j += AB::Expr::from(bit) * AB::Expr::from_usize(k);
    }
    builder.assert_one(x.block.iter().fold(AB::Expr::ZERO, |sum, &bit| sum + bit));
    builder.assert_bool(x.half);
    // lo + 2^16·hi = i = 32c + 2j + h, and V - 1 - i is the value of its bits
    let i = c.clone() * AB::Expr::from_usize(ENTRIES) + j * AB::Expr::TWO + x.half;
    builder.assert_eq(AB::Expr::from(x.lo) + AB::Expr::from(x.hi) * AB::Expr::from_usize(ID_RADIX), i.clone());
    for (k, &bit) in x.below.iter().enumerate() {
        if k < id_bits { builder.assert_bool(bit) } else { builder.assert_zero(bit) }
    }
    builder.assert_eq(AB::Expr::from_usize(entries - 1) - i, bits_value::<AB>(&x.below[..id_bits]));
    let e0 = if levels == 0 { AB::Expr::ONE } else { x.last[0].into() };
    (c, e0)
}

impl<F: Field> BaseAir<F> for EmbedAir {
    fn width(&self) -> usize {
        NUM_BLAKE3_COLS + NUM_EMBED_COLS
    }

    fn preprocessed_width(&self) -> usize {
        NUM_SCHEDULE_COLS
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let mut values = F::zero_vec(self.height() * NUM_SCHEDULE_COLS);
        let diff = |a: u32, b: u32| F::from_u32(a) - F::from_u32(b);
        for (r, (role, cols)) in self.roles.iter().zip(values.chunks_mut(NUM_SCHEDULE_COLS)).enumerate() {
            let s: &mut EmbedScheduleCols<F> = view_mut(cols);
            s.node = F::from_usize(r);
            s.counter = F::from_u64(role.counter);
            (s.block_len, s.flags) = (F::from_u32(role.block_len), F::from_u32(role.flags));
            let (last_len, last_flags) = if let Kind::Block { last_len, last_flags, .. } = role.kind { (last_len, last_flags) } else { (role.block_len, role.flags) };
            (s.last_block_len, s.last_flags) = (diff(last_len, role.block_len), diff(last_flags, role.flags));
            for w in 0..BLOCK_WORDS {
                let (zero, last_zero) = (4 * w as u32 >= role.block_len, 4 * w as u32 >= last_len);
                s.zero[w] = F::from_bool(zero);
                s.last_zero[w] = F::from_bool(last_zero) - F::from_bool(zero);
            }
            (s.keyed, s.chain, s.send) = (F::from_bool(role.keyed), F::from_bool(role.chain), F::from_bool(role.send));
            match role.kind {
                Kind::Row { chunk, block } => {
                    s.base = F::from_usize((CHUNK_BYTES * chunk + BLOCK_BYTES * block) / 4);
                    s.out = core::array::from_fn(|w| F::from_bool((4 * w as u32) < role.block_len));
                }
                Kind::Parent { left, right } => {
                    (s.left_on, s.left, s.right_on, s.right) = (F::ONE, F::from_usize(left), F::ONE, F::from_usize(right));
                }
                Kind::Block { j, end, last_end, .. } => {
                    s.block[j] = F::ONE;
                    (s.end, s.last_end) = (F::from_bool(end), F::from_bool(last_end) - F::from_bool(end));
                }
                Kind::Level { l, carry } => {
                    s.level[l] = F::ONE;
                    s.carry[l] = F::from_bool(carry);
                }
            }
            s.root = F::from_bool(role.root);
            s.id = F::from_bool(r == 0);
        }
        Some(RowMajorMatrix::new(values, NUM_SCHEDULE_COLS))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        let idx: Vec<usize> = (0..NUM_BLAKE3_COLS + NUM_EMBED_COLS).collect();
        let b: &Blake3Cols<usize> = idx[..NUM_BLAKE3_COLS].borrow();
        let e: &EmbedCols<usize> = view(&idx[NUM_BLAKE3_COLS..]);
        let mut cols: Vec<usize> = b.chaining_values.iter().flatten().flatten().copied().collect();
        cols.extend(NUM_BLAKE3_COLS..NUM_BLAKE3_COLS + NUM_INDEX_COLS);
        cols.extend(e.node);
        cols
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB: InteractionBuilder> Air<AB> for EmbedAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        blake3_rows::eval(builder);

        let main = builder.main();
        let (local, next) = (main.current_slice(), main.next_slice());
        let (b, b_next): (&Blake3Cols<AB::Var>, &Blake3Cols<AB::Var>) = (local[..NUM_BLAKE3_COLS].borrow(), next[..NUM_BLAKE3_COLS].borrow());
        let (e, e_next): (&EmbedCols<AB::Var>, &EmbedCols<AB::Var>) = (view(&local[NUM_BLAKE3_COLS..]), view(&next[NUM_BLAKE3_COLS..]));
        let schedule: Vec<AB::Var> = builder.preprocessed().current_slice().to_vec();
        let s: &EmbedScheduleCols<AB::Var> = view(&schedule);
        let le = |bits: &[AB::Var; 32]| bits_value::<AB>(bits);
        let h_in: Vec<AB::Expr> = (0..8).map(|w| le(cv_word(&b.chaining_values, w))).collect();
        let h_out: Vec<AB::Expr> = (0..8).map(|w| le(cv_word(&b.outputs, w))).collect();
        let m: Vec<AB::Expr> = b.inputs.iter().map(le).collect();
        let with = |id: AB::Expr, words: &[AB::Expr]| core::iter::once(id).chain(words.iter().cloned()).collect::<Vec<_>>();

        // the index on row 0, the same on every row: c, i, and e_0, whether c is the list's
        // last chunk
        let (n, levels) = (self.chunks(), self.levels());
        let (c, e0) = eval_index(&mut builder.when(s.id), &e.index, levels, n, self.entries, self.id_bits());
        let index = NUM_BLAKE3_COLS..NUM_BLAKE3_COLS + NUM_INDEX_COLS;
        for (&a, &b) in local[index.clone()].iter().zip(&next[index]) {
            builder.when_transition().assert_eq(b, a);
        }

        // the compression: its counter, length, flags and zero words; on chunk c's blocks
        // `opening_root`'s `counter index` = c, and its `min(64, clen - 64j)` and `flags`: a
        // full chunk's, or the last chunk's if c is it (e_0)
        let private = s.block.iter().fold(AB::Expr::ZERO, |sum, &v| sum + v);
        builder.assert_eq(le(&b.counter_low), AB::Expr::from(s.counter) + private * c);
        builder.assert_zero(le(&b.counter_hi));
        builder.assert_eq(le(&b.block_len), AB::Expr::from(s.block_len) + e0.clone() * s.last_block_len);
        builder.assert_eq(le(&b.flags), AB::Expr::from(s.flags) + e0.clone() * s.last_flags);
        for (w, word) in m.iter().enumerate() {
            builder.assert_zero((AB::Expr::from(s.zero[w]) + e0.clone() * s.last_zero[w]) * word.clone());
        }

        // what it starts from: the key, or the row before
        KEY_BUS.receive(builder, with(AB::Expr::from_usize(self.key), &h_in), Count::bounded(s.keyed.into(), 1));
        for (w, out) in h_out.iter().enumerate() {
            builder.when_transition().when(s.chain).assert_eq(le(cv_word(&b_next.chaining_values, w)), out.clone());
        }

        // the row: its tree, and its words, R2's embed
        LINKS.send(builder, with(s.node.into(), &h_out), Count::bounded(s.send.into(), 1));
        LINKS.receive(builder, with(s.left.into(), &m[..8]), Count::bounded(s.left_on.into(), 1));
        LINKS.receive(builder, with(s.right.into(), &m[8..]), Count::bounded(s.right_on.into(), 1));
        for (w, bits) in b.inputs.iter().enumerate() {
            let word = bits_value::<AB>(&bits[..16]) * AB::Expr::from_u32(1 << 16) + bits_value::<AB>(&bits[16..]);
            BUS.send(builder, [AB::Expr::from_usize(ROW_STREAM), AB::Expr::from(s.base) + AB::Expr::from_usize(w), word], Count::bounded(s.out[w].into(), 1));
        }

        // D in block j, half h of chunk c
        let picked = s.block.iter().zip(&e.index.block).fold(AB::Expr::ZERO, |sum, (&p, &bit)| sum + AB::Expr::from(p) * bit);
        builder.assert_eq(e.pick[0], picked.clone() * not::<AB>(e.index.half));
        builder.assert_eq(e.pick[1], picked * e.index.half);
        let digest = AB::Expr::from_usize(self.digest);
        LINKS.receive(builder, with(digest.clone(), &m[..8]), Count::bounded(e.pick[0].into(), 1));
        LINKS.receive(builder, with(digest, &m[8..]), Count::bounded(e.pick[1].into(), 1));

        // the path: level l's node on c_l's side, `(sib, node) if i & 1 else (node, sib)` with
        // i = c >> l
        let level = |bit: &dyn Fn(usize) -> AB::Expr| (0..levels).fold(AB::Expr::ZERO, |sum, l| sum + AB::Expr::from(s.level[l]) * bit(l));
        let (left, right) = (level(&|l| not::<AB>(e.index.chunk[l])), level(&|l| e.index.chunk[l].into()));
        for w in 0..8 {
            builder.assert_zero(left.clone() * (m[w].clone() - e.node[w]));
            builder.assert_zero(right.clone() * (m[8 + w].clone() - e.node[w]));
        }
        // the next row's node is this row's output on chunk c's last block, and on level l if
        // `(i ^ 1) < sizes[l]`; that fails iff i = (n - 1) >> l, level l's last node, and is
        // even: iff e_l and carry_l (sizes[l] - 1 = (n - 1) >> l)
        let carried = (0..levels).fold(AB::Expr::ZERO, |sum, l| sum + AB::Expr::from(s.carry[l]) * e.index.last[l]);
        builder.assert_eq(e.rise, AB::Expr::from(s.end) + e0 * s.last_end + level(&|_| AB::Expr::ONE) - carried);
        for ((&up, &node), out) in e_next.node.iter().zip(&e.node).zip(&h_out) {
            builder.when_transition().assert_eq(up, AB::Expr::from(node) + AB::Expr::from(e.rise) * (out.clone() - node));
        }

        // the list's root to W's list of tensor digests; the token id to R1's
        CV_BUS.send(builder, with(AB::Expr::from_usize(EXTERNAL), &h_out), Count::bounded(s.root.into(), 1));
        for (h, half) in [e.index.lo, e.index.hi].into_iter().enumerate() {
            BUS.send(builder, [AB::Expr::from_usize(ID_STREAM), AB::Expr::from_usize(h), half.into()], Count::bounded(s.id.into(), 1));
        }
    }
}
