//! What a statement opens (`poc.rs`): the values its operation reads and writes, the
//! chunks of the PoC's messages that hold them (`layout.rs`), and what each chunk receives
//! from the operation's AIR on `hidden::BUS`; then the compressions that open those chunks
//! up to the public roots (`blake3_open::Builder`).
//!
//! An operation lists what each element reads (`slices.Token.inputs`) and writes
//! (`output`), value by value, as `Use`s: values `first .. first + count` of a group, and
//! the stream and index under which its AIR sends each:
//!   * `On::Values`: value i as value `index + i` of the stream. A value of w halves (a
//!     BF16 value 1; an FP32 value and a token id 2; of a soft record, its field p 1 and
//!     its field l 2, `Part`) is w messages on the bus, half h under index w·(index + i) + h.
//!   * `On::Words`: BF16 values 2w and 2w + 1 as word w of the stream, the first in the
//!     high half: a K-walk's operand.
//!   * `On::Indexed`: values of the row of a W matrix at a private index, which the
//!     operation's AIR opens itself up to the matrix's digest (`embed.rs`). The openings
//!     open no row of that matrix and take its digest from that AIR.
//!
//! A use is one send of each of its values, and the openings receive a value as often as
//! uses name it under the same stream and index: a value that k rows of the AIR consume
//! is named by k uses. One named under two streams or indices is a mistake of the
//! operation's table, and so are two values named alike: a value that two elements read, or
//! one writes and another reads, has one name. So are words a block of the openings cannot
//! receive (`check_blocks`).
//!
//! The plan merges the uses of all elements, which may lie anywhere in the commitments
//! (other heads, positions, layers): every message is opened once, with the union of
//! their chunks, so elements in one chunk share it and chunks of one message share the
//! nodes of their paths. A hierarchical commitment opens its groups (a matrix of W: its
//! rows, and the chunks of its row digests that hold theirs) and the chunks of its group
//! digests that hold theirs; a flat one opens its chunks. Each commitment opened has its
//! key, whose row is the public key commitment, and its root, the public root.

use std::collections::{BTreeMap, BTreeSet};

use crate::b3tree::{BLOCK_WORDS, CHUNK_BYTES, Compression, Cv, Message};
use crate::blake3_open::{Builder, Chunk, EXTERNAL, OpenAir, Recv, chunks_of};
use crate::embed::EmbedAir;
use crate::layout::{Dtype, Layouts, Msg, Tree};
use crate::poc::Error;

/// 16-bit halves and words of a chunk.
const CHUNK_HALVES: usize = CHUNK_BYTES / 2;
const CHUNK_WORDS: usize = CHUNK_BYTES / 4;

/// What of a value a use takes: all of it, or a field of a soft record (`slices.SOFT`):
/// the BF16 probability p or the FP32 lane sum l.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    All,
    P,
    L,
}

impl Part {
    /// (byte in the value, halves) of the part of a value of `dtype`.
    fn span(self, dtype: Dtype) -> Option<(usize, usize)> {
        match (self, dtype) {
            (Self::All, _) => Some((0, dtype.bytes() / 2)),
            (Self::P, Dtype::Soft) => Some((0, 1)),
            (Self::L, Dtype::Soft) => Some((2, 2)),
            _ => None,
        }
    }
}

/// How the operation's AIR sends a use's values on `hidden::BUS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum On {
    /// Value i as value `index + i` of `stream`.
    Values { stream: usize, index: usize },
    /// BF16 values 2w and 2w + 1 as word w of `stream`.
    Words { stream: usize },
    /// Values of the row at a private index, opened by the operation's AIR.
    Indexed,
}

/// Values a statement reads or writes: values `first .. first + count` of a group, and how
/// the operation's AIR sends each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Use {
    pub tree: Tree,
    pub group: String,
    pub first: usize,
    pub count: usize,
    pub part: Part,
    pub on: On,
}

/// A group of a commitment, to name values of.
pub struct At {
    tree: Tree,
    group: String,
}

pub fn at(tree: Tree, group: impl Into<String>) -> At {
    At { tree, group: group.into() }
}

impl At {
    /// Values first .. first + count, value i as value index + i of stream.
    pub fn values(&self, first: usize, count: usize, stream: usize, index: usize) -> Use {
        Use { tree: self.tree, group: self.group.clone(), first, count, part: Part::All, on: On::Values { stream, index } }
    }

    /// BF16 values first .. first + count as the words of stream.
    pub fn words(&self, first: usize, count: usize, stream: usize) -> Use {
        Use { tree: self.tree, group: self.group.clone(), first, count, part: Part::All, on: On::Words { stream } }
    }

    /// Values 0 .. count of the row at a private index.
    pub fn indexed(&self, count: usize) -> Use {
        Use { tree: self.tree, group: self.group.clone(), first: 0, count, part: Part::All, on: On::Indexed }
    }
}

impl Use {
    /// The same values, a field of each soft record.
    pub fn part(self, part: Part) -> Self {
        Self { part, ..self }
    }
}

/// The root and key commitment of a commitment, public.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Commitment {
    pub root: Cv,
    pub key: Cv,
}

pub type Roots = BTreeMap<Tree, Commitment>;

/// The messages a statement opens as its openings give them: the keys, the opened chunks
/// of each message with the siblings on their paths, W's rows whole. The verifier's are
/// dummies of the same lengths.
#[derive(Clone, Debug, Default)]
pub struct Opened {
    pub keys: BTreeMap<Tree, Cv>,
    pub messages: BTreeMap<Msg, Message>,
}

/// What a chunk receives, by word and by 16-bit half of the chunk.
#[derive(Clone, Debug, Default)]
struct Receives {
    words: BTreeMap<usize, Recv>,
    values: BTreeMap<usize, Recv>,
}

/// The openings of a list of uses.
#[derive(Clone, Debug)]
pub struct Plan {
    /// The groups read, by commitment.
    pub groups: BTreeMap<Tree, BTreeSet<String>>,
    /// The messages of values (flat messages, R2's groups, W's vectors and rows): their
    /// chunks, and what each receives.
    data: BTreeMap<Msg, BTreeMap<usize, Receives>>,
    /// Where each (stream, index) is received: (message, chunk, a word, the word or half).
    named: BTreeMap<(usize, usize), (Msg, usize, bool, usize)>,
    /// The matrix of W whose row at a private index the operation's AIR opens.
    pub indexed: Option<String>,
}

impl Plan {
    pub fn new(layouts: &Layouts, uses: &[Use]) -> Result<Self, String> {
        let mut plan = Self { groups: BTreeMap::new(), data: BTreeMap::new(), named: BTreeMap::new(), indexed: None };
        for u in uses {
            let layout = layouts.get(u.tree).ok_or_else(|| format!("no commitment {}", u.tree))?;
            let e = layout.entry(&u.group).ok_or_else(|| format!("{} has no group {}", u.tree, u.group))?;
            let (offset, halves) = u.part.span(e.group.dtype).ok_or_else(|| format!("{}: {:?} of a {:?} value", u.group, u.part, e.group.dtype))?;
            if u.on == On::Indexed {
                // one row of one matrix, whole (the AIR sends all of it), none of whose other
                // rows is opened
                if !layout.row_mode(e) || u.first != 0 || u.count != e.group.size || plan.indexed.is_some() || plan.groups.get(&u.tree).is_some_and(|g| g.contains(&u.group)) {
                    return Err(format!("values {}..{} of the row of {} at a private index", u.first, u.first + u.count, u.group));
                }
                plan.indexed = Some(u.group.clone());
            } else if layout.row_mode(e) && plan.indexed.as_ref() == Some(&u.group) {
                return Err(format!("{} is opened at a private row", u.group));
            }
            if u.count == 0 || u.first + u.count > e.group.values() {
                return Err(format!("values {}..{} of {}", u.first, u.first + u.count, u.group));
            }
            plan.groups.entry(u.tree).or_default().insert(u.group.clone());
            if u.on == On::Indexed {
                continue;
            }
            let at = |i: usize| {
                let (msg, byte) = layout.locate(&u.group, e, u.first + i);
                (msg, byte + offset)
            };
            for i in 0..u.count {
                let (msg, byte) = at(i);
                match u.on {
                    On::Values { stream, index } => {
                        for h in 0..halves {
                            let half = byte / 2 + h;
                            let r = Recv { at: half % CHUNK_HALVES, stream, index: halves * (index + i) + h, copies: 1 };
                            plan.receive(&u.group, msg.clone(), half / CHUNK_HALVES, false, r)?;
                        }
                    }
                    On::Words { stream } if i % 2 == 0 => {
                        if e.group.dtype != Dtype::Bf16 || u.part != Part::All || u.count % 2 == 1 || byte % 4 != 0 || at(i + 1) != (msg.clone(), byte + 2) {
                            return Err(format!("values {}..{} of {} are not whole words", u.first, u.first + u.count, u.group));
                        }
                        let word = byte / 4;
                        plan.receive(&u.group, msg, word / CHUNK_WORDS, true, Recv { at: word % CHUNK_WORDS, stream, index: i / 2, copies: 1 })?;
                    }
                    On::Words { .. } | On::Indexed => {}
                }
            }
        }
        plan.check_blocks()?;
        Ok(plan)
    }

    /// One more copy of a word or half of a chunk, under the stream and index it has. A
    /// location has one (stream, index), and a (stream, index) one location: else two rows
    /// that send it could swap the values of two places.
    fn receive(&mut self, group: &str, msg: Msg, chunk: usize, word: bool, r: Recv) -> Result<(), String> {
        let place = (msg.clone(), chunk, word, r.at);
        if let Some(other) = self.named.insert((r.stream, r.index), place.clone())
            && other != place
        {
            return Err(format!("value {} of stream {} is received in {} and in {} (a value of {group})", r.index, r.stream, other.0, place.0));
        }
        let receives = self.data.entry(msg).or_default().entry(chunk).or_default();
        let got = (if word { &mut receives.words } else { &mut receives.values }).entry(r.at).or_insert(Recv { copies: 0, ..r });
        if (got.stream, got.index) != (r.stream, r.index) {
            return Err(format!("a value of {group} is received as value {} of stream {} and value {} of stream {}", got.index, got.stream, r.index, r.stream));
        }
        got.copies += 1;
        Ok(())
    }

    /// What the openings' rows can receive (`blake3_open::Builder::open`): the words a block
    /// receives whole are consecutive words of one stream, word w of the block under an
    /// index of at least w; and no half of a word received whole is received alone.
    fn check_blocks(&self) -> Result<(), String> {
        for (msg, chunks) in &self.data {
            for (c, r) in chunks {
                let mut base = BTreeMap::new();
                for w in r.words.values() {
                    let (block, at) = (w.at / BLOCK_WORDS, w.at % BLOCK_WORDS);
                    if w.index < at || *base.entry(block).or_insert((w.stream, w.index - at)) != (w.stream, w.index - at) {
                        return Err(format!("word {} of chunk {c} of {msg}: not the next word of its block's stream", w.at));
                    }
                }
                if let Some(v) = r.values.values().find(|v| r.words.contains_key(&(v.at / 2))) {
                    return Err(format!("half {} of chunk {c} of {msg} is received alone and in a word", v.at));
                }
            }
        }
        Ok(())
    }

    /// The commitments opened, in order.
    pub fn trees(&self) -> impl Iterator<Item = Tree> + '_ {
        self.groups.keys().copied()
    }

    /// The AIR that opens the row of W's matrix at the private index (`embed.rs`), under W's
    /// key: the keys are numbered as `open` adds them, one per commitment in the order of
    /// `trees`.
    pub fn indexed_air(&self, layouts: &Layouts) -> Option<EmbedAir> {
        let e = layouts.get(Tree::W)?.entry(self.indexed.as_ref()?)?;
        let key = self.trees().position(|t| t == Tree::W)?;
        Some(EmbedAir::new(e.group.leaf_bytes(), e.group.leaves, key))
    }

    /// Every message opened: those of values, the row digests of W's matrices, the group
    /// digests of the hierarchical commitments.
    fn messages(&self) -> BTreeSet<Msg> {
        let mut out: BTreeSet<Msg> = self.data.keys().cloned().collect();
        out.extend(self.trees().filter(|t| t.hierarchical()).map(Msg::Top));
        out.extend(self.data.keys().filter_map(|m| if let Msg::Row(g, _) = m { Some(Msg::Rows(g.clone())) } else { None }));
        out
    }

    pub fn dummy(&self, layouts: &Layouts) -> Opened {
        Opened {
            keys: self.trees().map(|t| (t, [0; 8])).collect(),
            messages: self.messages().into_iter().map(|m| (m.clone(), Message::dummy(layouts.len(&m)))).collect(),
        }
    }

    /// The compressions of the openings, for the messages `o`: per commitment its key,
    /// then its messages from the groups up to its root.
    pub fn open(&self, layouts: &Layouts, roots: &Roots, o: &Opened) -> Result<(OpenAir, Vec<Compression>), Error> {
        let mut b = Builder::default();
        for (&tree, groups) in &self.groups {
            let c = roots.get(&tree).ok_or_else(|| Error::Statement(format!("no root of {tree}")))?;
            let key = b.key(*o.keys.get(&tree).ok_or_else(|| Error::Opening(format!("no opening of {tree}")))?, c.key);
            let root = if tree.hierarchical() {
                let layout = layouts.get(tree).unwrap();
                let mut entries: Vec<_> = groups.iter().map(|g| (g, layout.entry(g).unwrap())).collect();
                entries.sort_by_key(|(_, e)| e.index);
                let mut digests = Vec::with_capacity(entries.len());
                for (g, e) in entries {
                    let digest = if self.indexed.as_ref() == Some(g) {
                        let air = self.indexed_air(layouts).unwrap();
                        assert_eq!(air.key, key, "W's key");
                        b.share_key(key, air.keyed_rows());
                        EXTERNAL
                    } else if layout.row_mode(e) {
                        let rows: Vec<usize> = self.data.keys().filter_map(|m| if let Msg::Row(r, n) = m && r == g { Some(*n) } else { None }).collect();
                        let mut digests = Vec::with_capacity(rows.len());
                        for n in rows {
                            digests.push((n, self.open_message(&mut b, key, o, &Msg::Row(g.clone(), n), vec![])?));
                        }
                        self.open_message(&mut b, key, o, &Msg::Rows(g.clone()), listed(&digests))?
                    } else {
                        self.open_message(&mut b, key, o, &Msg::Values(tree, g.clone()), vec![])?
                    };
                    digests.push((e.index, digest));
                }
                self.open_message(&mut b, key, o, &Msg::Top(tree), listed(&digests))?
            } else {
                self.open_message(&mut b, key, o, &Msg::Flat(tree), vec![])?
            };
            b.publish(root, c.root);
        }
        Ok(b.finish())
    }

    /// Opens a message: its chunks of the plan with what they receive, and `links`, the
    /// chunks with the digests it lists. Returns the row of its root.
    fn open_message(&self, b: &mut Builder, key: usize, o: &Opened, msg: &Msg, links: Vec<Chunk>) -> Result<usize, Error> {
        let m = o.messages.get(msg).ok_or_else(|| Error::Opening(format!("{msg} is not opened")))?;
        let mut chunks = links;
        for (&c, r) in self.data.get(msg).into_iter().flatten() {
            chunks.push(Chunk { words: r.words.values().copied().collect(), values: r.values.values().copied().collect(), ..Chunk::free(c) });
        }
        Ok(b.open(key, m, chunks).map_err(|e| Error::Opening(format!("{msg}: {e}")))?.0)
    }
}

/// The chunks of a list of digests that hold the digests `index` of the rows `row`.
fn listed(digests: &[(usize, usize)]) -> Vec<Chunk> {
    let mut chunks: Vec<Chunk> = Vec::new();
    for &(index, row) in digests {
        let c = chunks_of(32 * index, 32 * index + 32).start;
        if !chunks.iter().any(|x| x.index == c) {
            chunks.push(Chunk::free(c));
        }
        chunks.iter_mut().find(|x| x.index == c).unwrap().links.push((32 * index - 1024 * c, row));
    }
    chunks
}

/// The row of a matrix of W that the prover opened at the private index: the index and the
/// row (`job::opened` names it by its index; the opening at a private index has one row).
pub fn indexed<'a>(o: &'a Opened, group: &str) -> Result<(usize, &'a Message), String> {
    let mut rows = o.messages.iter().filter_map(|(m, row)| if let Msg::Row(g, n) = m && g == group { Some((*n, row)) } else { None });
    match (rows.next(), rows.next()) {
        (Some(row), None) => Ok(row),
        _ => Err(format!("not one row of {group} is opened")),
    }
}

/// The values of a use in the opened messages, each its halves as one integer: a BF16
/// value, the bits of an FP32 value or a token id.
pub fn read(layouts: &Layouts, o: &Opened, u: &Use) -> Result<Vec<u32>, String> {
    let layout = layouts.get(u.tree).ok_or_else(|| format!("no commitment {}", u.tree))?;
    let e = layout.entry(&u.group).ok_or_else(|| format!("{} has no group {}", u.tree, u.group))?;
    let (offset, halves) = u.part.span(e.group.dtype).ok_or_else(|| format!("{:?} of a {:?} value", u.part, e.group.dtype))?;
    (0..u.count)
        .map(|i| {
            let (msg, byte) = match u.on {
                On::Indexed => (Msg::Row(u.group.clone(), indexed(o, &u.group)?.0), e.group.dtype.bytes() * (u.first + i)),
                _ => layout.locate(&u.group, e, u.first + i),
            };
            let m = o.messages.get(&msg).ok_or_else(|| format!("{msg} is not opened"))?;
            (0..halves).try_fold(0, |v, h| Ok(v | u32::from(half(m, byte + offset + 2 * h)?) << (16 * h)))
        })
        .collect()
}

/// The 16-bit half at an even byte of an opened message.
fn half(m: &Message, byte: usize) -> Result<u16, String> {
    let chunk = m.chunk(byte / CHUNK_BYTES)?;
    let i = byte % CHUNK_BYTES;
    Ok(u16::from_le_bytes([chunk[i], chunk[i + 1]]))
}
