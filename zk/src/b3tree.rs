//! Keyed BLAKE3 as in the sampled-replay PoC (`poc/blake3.py`): the compression function,
//! and the tree of 1024-byte chunks. Parents merge adjacent nodes level by level and an odd
//! last node is carried up, which is BLAKE3's tree; the final compression carries ROOT.
//!
//! The prover does not hold whole messages. An opening (`poc/b3commit.py`) hands over
//! some chunks of a message, each with its path: the sibling chaining values on its way to
//! the root. `Message` collects what the openings of a statement give of one message.

use std::collections::BTreeMap;

pub const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

pub const CHUNK_START: u32 = 1 << 0;
pub const CHUNK_END: u32 = 1 << 1;
pub const PARENT: u32 = 1 << 2;
pub const ROOT: u32 = 1 << 3;
pub const KEYED_HASH: u32 = 1 << 4;

pub const BLOCK_BYTES: usize = 64;
pub const BLOCK_WORDS: usize = 16;
pub const CHUNK_BYTES: usize = 1024;
pub type Cv = [u32; 8];

fn g(s: &mut [u32; 16], [a, b, c, d]: [usize; 4], x: u32, y: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(x);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(y);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

/// The BLAKE3 compression function on little-endian words: all 16 output words, the
/// first 8 of which are the chaining value.
pub fn compress(cv: &[u32; 8], block: &[u32; 16], counter: u64, block_len: u32, flags: u32) -> [u32; 16] {
    let mut s = [0u32; 16];
    s[..8].copy_from_slice(cv);
    s[8..12].copy_from_slice(&IV[..4]);
    s[12..].copy_from_slice(&[counter as u32, (counter >> 32) as u32, block_len, flags]);
    let mut m = *block;
    for round in 0..7 {
        if round > 0 {
            m = core::array::from_fn(|i| m[MSG_PERMUTATION[i]]);
        }
        for (k, abcd) in [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15], [0, 5, 10, 15], [1, 6, 11, 12], [2, 7, 8, 13], [3, 4, 9, 14]]
            .into_iter()
            .enumerate()
        {
            g(&mut s, abcd, m[2 * k], m[2 * k + 1]);
        }
    }
    core::array::from_fn(|i| if i < 8 { s[i] ^ s[i + 8] } else { s[i] ^ cv[i - 8] })
}

/// The input of one compression, little-endian words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Compression {
    pub cv: [u32; 8],
    pub block: [u32; 16],
    pub counter: u64,
    pub block_len: u32,
    pub flags: u32,
}

impl Compression {
    pub fn output(&self) -> [u32; 16] {
        compress(&self.cv, &self.block, self.counter, self.block_len, self.flags)
    }

    /// The chaining value: the first 8 output words.
    pub fn cv_out(&self) -> [u32; 8] {
        self.output()[..8].try_into().unwrap()
    }
}

/// Little-endian words of `bytes`, zero-padded to whole words.
pub fn le_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|c| {
            let mut w = [0; 4];
            w[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(w)
        })
        .collect()
}

pub fn cv_bytes(cv: &Cv) -> [u8; 32] {
    core::array::from_fn(|i| cv[i / 4].to_le_bytes()[i % 4])
}

/// 32 bytes (a key, a digest) as BLAKE3 reads them.
pub fn cv_of(bytes: &[u8; 32]) -> Cv {
    le_words(bytes).try_into().unwrap()
}

/// Block j of a chunk as 16 words, zero-padded, and its length.
pub fn block(chunk: &[u8], j: usize) -> ([u32; 16], u32) {
    let lo = (BLOCK_BYTES * j).min(chunk.len());
    let hi = (lo + BLOCK_BYTES).min(chunk.len());
    let mut padded = [0u8; BLOCK_BYTES];
    padded[..hi - lo].copy_from_slice(&chunk[lo..hi]);
    (le_words(&padded).try_into().unwrap(), (hi - lo) as u32)
}

pub fn num_blocks(chunk_len: usize) -> usize {
    chunk_len.div_ceil(BLOCK_BYTES).max(1)
}

/// The number of nodes on every level, from the chunks to the root.
pub fn level_sizes(chunks: usize) -> Vec<usize> {
    let mut s = vec![chunks];
    while *s.last().unwrap() > 1 {
        s.push(s.last().unwrap().div_ceil(2));
    }
    s
}

/// The chaining value of chunk `index`; `root` iff it is the whole message.
pub fn chunk_cv(key: &Cv, chunk: &[u8], index: usize, root: bool) -> Cv {
    let n = num_blocks(chunk.len());
    let mut cv = *key;
    for j in 0..n {
        let (words, len) = block(chunk, j);
        let mut flags = KEYED_HASH;
        if j == 0 {
            flags |= CHUNK_START;
        }
        if j == n - 1 {
            flags |= CHUNK_END | if root { ROOT } else { 0 };
        }
        cv = compress(&cv, &words, index as u64, len, flags)[..8].try_into().unwrap();
    }
    cv
}

pub fn parent_cv(key: &Cv, left: &Cv, right: &Cv, root: bool) -> Cv {
    let words: [u32; 16] = core::array::from_fn(|w| if w < 8 { left[w] } else { right[w - 8] });
    let flags = KEYED_HASH | PARENT | if root { ROOT } else { 0 };
    compress(key, &words, 0, BLOCK_BYTES as u32, flags)[..8].try_into().unwrap()
}

/// The key commitment: unkeyed BLAKE3 of the 32 key bytes.
pub fn key_commitment(key: &Cv) -> Cv {
    let words: [u32; 16] = core::array::from_fn(|w| if w < 8 { key[w] } else { 0 });
    compress(&IV, &words, 0, 32, CHUNK_START | CHUNK_END | ROOT)[..8].try_into().unwrap()
}

/// A message as far as its openings give it: its length, the opened chunks, and the
/// chaining values of other nodes (the siblings on the opened chunks' paths). A dummy has
/// only the length and reads as zeros: what the verifier builds a schedule from.
#[derive(Clone, Debug)]
pub struct Message {
    len: usize,
    chunks: BTreeMap<usize, Vec<u8>>,
    /// (level, index) -> chaining value; level 0 holds the chunks.
    nodes: BTreeMap<(usize, usize), Cv>,
    dummy: bool,
}

impl Message {
    /// A message of `len` > 0 bytes with nothing opened yet.
    pub fn new(len: usize) -> Self {
        assert!(len > 0);
        Self { len, chunks: BTreeMap::new(), nodes: BTreeMap::new(), dummy: false }
    }

    pub fn dummy(len: usize) -> Self {
        Self { dummy: true, ..Self::new(len) }
    }

    /// A message with every chunk opened.
    pub fn whole(bytes: &[u8]) -> Self {
        let mut m = Self::new(bytes.len());
        m.chunks = bytes.chunks(CHUNK_BYTES).map(<[u8]>::to_vec).enumerate().collect();
        m
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_dummy(&self) -> bool {
        self.dummy
    }

    pub fn num_chunks(&self) -> usize {
        self.len.div_ceil(CHUNK_BYTES)
    }

    fn chunk_len(&self, i: usize) -> usize {
        CHUNK_BYTES.min(self.len - CHUNK_BYTES * i)
    }

    /// Adds chunk `index` with its path: the sibling chaining values from the chunk up,
    /// `None` where the node has no sibling and is carried up. A chunk or a node given
    /// twice must be given the same.
    pub fn add(&mut self, index: usize, bytes: &[u8], path: &[Option<Cv>]) -> Result<(), String> {
        let sizes = level_sizes(self.num_chunks());
        if index >= self.num_chunks() || bytes.len() != self.chunk_len(index) {
            return Err(format!("chunk {index} of {} bytes, in a message of {} bytes", bytes.len(), self.len));
        }
        if path.len() + 1 != sizes.len() {
            return Err(format!("chunk {index}: a path of {} levels, the tree has {}", path.len(), sizes.len() - 1));
        }
        for (l, sibling) in path.iter().enumerate() {
            let j = (index >> l) ^ 1;
            match (sibling, j < sizes[l]) {
                (Some(cv), true) => {
                    if *self.nodes.entry((l, j)).or_insert(*cv) != *cv {
                        return Err(format!("two chaining values for node {j} of level {l}"));
                    }
                }
                (None, false) => {}
                _ => return Err(format!("chunk {index}: the path does not have the tree's shape at level {l}")),
            }
        }
        if *self.chunks.entry(index).or_insert_with(|| bytes.to_vec()) != bytes {
            return Err(format!("chunk {index} opened with different bytes"));
        }
        Ok(())
    }

    /// The bytes of chunk i (zeros for a dummy).
    pub fn chunk(&self, i: usize) -> Result<Vec<u8>, String> {
        if self.dummy {
            return Ok(vec![0; self.chunk_len(i)]);
        }
        self.chunks.get(&i).cloned().ok_or_else(|| format!("chunk {i} is not opened"))
    }

    /// The chaining value of node i of level l, which a path gives (zero for a dummy).
    pub fn node(&self, l: usize, i: usize) -> Result<Cv, String> {
        if self.dummy {
            return Ok([0; 8]);
        }
        self.given(l, i).ok_or_else(|| format!("node {i} of level {l} is not on an opened path"))
    }

    /// The chaining value of node i of level l if a path gives it.
    pub fn given(&self, l: usize, i: usize) -> Option<Cv> {
        self.nodes.get(&(l, i)).copied()
    }
}
