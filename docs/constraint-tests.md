# Testing the circuits' constraints

Whether each constraint of the [circuits](zero-knowledge-proofs.md) is needed, and whether any is missing.

## How the circuits' constraints are tested

Three kinds of tests, each for another question:

- **Is the function right?** The witness generators reproduce `poc/slices.py` on every element of
  the test-vector package (`tests/test_zk_mlp.py`). MUFU.EX2 and MUFU.RCP: the closed forms
  against the measured tables on every input in scope (`research/`), and the circuits' tables
  against the closed forms over all 2^23 fractions (`zk/tests/mufu.rs`). The fused multiply-add:
  4.3 million triples against `f32::mul_add` (`zk/tests/fma.rs`).
- **Is every constraint needed, and does a test notice when it is gone?** For each constraint
  there is a witness that a cheating prover could give: one false value, every other column
  fitted to it. The test checks that it breaks this constraint and nothing else, so without the
  constraint it would pass (`zk/src/faults.rs`; the `tests` module of `state.rs`, `soft.rs`,
  `value.rs`, `norm.rs`, `rope.rs`, `rmsnorm.rs` and `fma.rs`, and of the gadgets they share with the MLP,
  `fp32.rs`, `bf16_add.rs`, `epilogue.rs` and `decode.rs`; `zk/tests/mufu.rs` for EX2 and RCP;
  `every_constraint_is_needed` in `zk/tests/embed.rs` for the embedding lookup, whose witnesses
  are of the whole statement, the openings with W committing what the forged trace hashes to, so
  that every bus balances too but where named; for decode, the `tests` module of `splitkv.rs`,
  `combine.rs`, `lg2.rs`, `splitk.rs` and `argmax.rs`). Some of
  these are real attacks: a sign "bit" of 1/2 hides a score from the running maximum, a flag of
  1/2 makes any sum cancel to zero, an exponent of -5 with the sign bit passes 2^124 off as tiny;
  a pick of the lookup's digest at another entry of its chunk than the token id's opens another
  row. Mutation testing confirms it: with each constraint removed in turn, a test fails.

  | Circuit | Constraints removed in turn | A test fails | Implied by the others |
  |---|---|---|---|
  | `state.rs` | 20 | 20 | |
  | `soft.rs` | 10 | 10 | |
  | `norm.rs` | 9 | 9 | |
  | `value.rs` | 5 | 5 | |
  | `rope.rs` | 8 | 8 | |
  | `rmsnorm.rs` (a row) | 17 | 16 | 1: the square's NaN flag of x_j (both operands are x_j, and the multiply refuses two NaNs) |
  | `ex2.rs` | 37 | 35 | 2: the middle case is a bit; the 7 bits of n |
  | `rcp.rs` | 9 | 8 | 1: the 8 bits of the exponent |
  | `fma.rs` | 50 | 45 | 5: the three modes are bits; a cap only in its mode (two) |
  | name separation of bundles | 5 | 5 | |
  | `fp32.rs` (rounding, multiply, add) | 61 | 61 | 7: bits of the cases, an overflow only of a normal result, not two NaNs |
  | `bf16_add.rs` | 36 | 36 | 3: bits of the cases |
  | `epilogue.rs` | 7 | 7 | |
  | `decode.rs` | 13 | 13 | 1: the accumulator's inf flag is a bit |
  | `embed.rs` (the embedding lookup) | 24 | 24 | none; but j one-hot also follows from the bus of the row's digest (received once) with the bits of j and h, and 3 fix columns nothing else reads (bits of c and e past the tree's levels, of V − 1 − i past its width) |
  | Decode: `splitkv.rs`, a split's end | 21 | 21 | |
  | Decode: `combine.rs`, the weights; the outputs | 27; 4 | 26; 4 | 1: the start's sign bit (a sign of 0 would start the maximum at the NaN 0x7FFFFFFF, which the FMAs refuse) |
  | Decode: `lg2.rs` | 15 | 15 | |
  | Decode: `splitk.rs` | 8 | 8 | |
  | Decode: `argmax.rs` | 13 | 13 | |

  For the four shared gadgets the tests the MLP came with noticed 9 of 61, 4 of 37, 0 of 7 and 0
  of 4 (of the first 4 tried) removals: they compare results with the reference, which a missing
  constraint does not change. Their new tests name each constraint's place in `eval`, so they
  also notice the removal of an implied one. The embedding lookup's forged witnesses (the other
  tests of `zk/tests/embed.rs`) noticed 20 of its 24 removals: not j one-hot, nor the three on
  columns nothing else reads. RMSNorm's own tests (`zk/tests/rmsnorm.rs`) noticed 1 of its 17:
  they build every trace with the honest generator, while the witnesses in `rmsnorm.rs` forge it
  with one lie each, every later gadget refilled.

  A constraint in the last column follows from the others, so no witness breaks it alone; each
  has its argument in the circuit's test, and for the multiply-add's alignment a solver checks
  it (`research/fma_alignment_check.py`: over every exponent distance the constraints fix the
  mode, the caps and the shift, and 11 of the 17 are needed for that).

  The bind statement (`bind.rs`, the token ids against T) has no constraint, only its bus messages.
  `rmsnorm_tree.rs` has none of its own: its AIR is `rmsnorm.rs`'s with another preprocessed
  schedule, so the witnesses of `rmsnorm.rs`'s row (the table above) are those of its constraints.
- **Do the pieces fit?** Tampered openings, statements the proof is not for, masks of the
  terminals that do not balance, and the package's cheat and tamper sets through the real
  prover and verifier (`zk/tests/poc.rs`, `zk/tests/bundle.rs`, `zk/tests/mask.rs`,
  `tests/test_zk_mlp.py`); for decode's statements and the binding of the token ids,
  `zk/tests/decode.rs` and `zk/tests/bind.rs`, with the masks of their terminals.

## Are the constraints complete? One output per input

The tests above show that each constraint is needed. That none is missing is another question: a
circuit with a constraint missing accepts a witness with the right inputs and a wrong output, and
no test of the honest witness sees it. `research/constraint_uniqueness.py` looks for such a
witness in the circuits themselves:

- `zk/src/export.rs` writes an AIR's constraints and bus messages as expressions over its
  columns, taken from the AIR's `eval` by Plonky3's symbolic builder (nothing is modelled by
  hand), with the tables and honest rows (the tests named `export`).
- For each row, z3 is asked for an assignment of the row's columns that satisfies every
  constraint and lookup over the field, agrees with the honest row on the inputs and differs in
  an output. If there is none, the constraints fix the outputs for these inputs.
- A gadget's inputs and outputs are columns. An operation's inputs are the committed values it
  reads and what the row before hands it, its outputs the committed values it writes and what it
  hands on. The schedule of an operation's rows is preprocessed, so with every row's outputs
  fixed by its inputs the trace's are.
- The check's own test: with `--without` a constraint is left out, and the check must find
  another output where the constraint is needed. It does for each constraint of the rounding and
  ten of its eleven range lookups (without the eleventh, of a limb whose top bits are looked up
  as well, the outputs stay fixed on these rows), and for the constraint the residual add was
  missing (below): without it, the four forged rows are back.

**It found a missing constraint** in the residual add (`bf16_add.rs`): its flag "the exact sum is
not 0" was tied to the sum in one direction only. A zero sum taken as non-zero and subnormal has
fraction 0 and the big operand's sign, so +0 + -0, and x - x for |x| < 2^-105, were accepted with
the result -0 in place of +0. The flag is now `is_nonzero` of the sum (one more column), with a
test of the forged witness.

| Circuit | Rows checked | Outputs fixed by the inputs |
|---|---|---|
| `fp32.rs`: rounding, multiply, add | 192, 426, 370 | all |
| `bf16_add.rs` | 642 | all (before the fix: all but 4) |
| `epilogue.rs` | 298 | all |
| `decode.rs`: FP32 operand, accumulator | 300, 259 | all |
| `fma.rs` | 424 | all |
| `ex2.rs`, `rcp.rs` | 419, 406 | all |
| SiLU, product, the two residual adds (`PointAir`) | 4 each | all |
| RoPE of q and of k (`rope.rs`) | 4, 4 | all |
| GEMM: gate, up, down, q, k, o, v, and the scores (`hidden.rs`, `air.rs`) | 10, 6, 10, 10, 6, 8, 7, 7 | all |
| RMSNorm: both of a layer, and q's and k's norm (`rmsnorm.rs` with MUFU.RSQ) | 15, 15, 5, 5 | all |
| state, soft, norm, value (`state.rs`, `soft.rs`, `norm.rs`, `value.rs`) | 9, 7, 7, 7 | all |
| Decode: MUFU.LG2 (`lg2.rs`) | 414 | all |
| Decode: split-K GEMM, `o_proj` in 2 chains and `down_proj` in 3 (`splitk.rs`) | 16, 22 | all |
| Decode: split-KV state, soft, value at 128-key tiles; a split's end; the combine's weights and output (`splitkv.rs`, `combine.rs`) | 7, 6, 6, 8, 13, 8 | all (one soft row with longer solver queries, below) |
| Decode: a column's split-KV statements as `zk/tests/decode.rs` builds them (state, soft, value, a split's end, the combine's weights and output, the scores), of a long and a short row | 9, 8, 8, 7, 11, 7, 7; 9, 6, 6, 7, 10, 6 | all |
| Decode: RMSNorm under 16 rows, by its reduction tree (`rmsnorm_tree.rs`): a layer's norms at 64, 128, 256 and 512 threads, the final norm, k's norm; the tree's own tests at 512 and 64 | 15, 15, 14, 13, 15, 5; 13, 15 | all |
| Decode: the next token (`argmax.rs`): a column of 4 and of 7,404 rows; the maximum last, a NaN, ties, all zeros | 6, 6; 6, 6, 6, 6 | all |

A gadget's rows are all the rows of its `export` test. An operation's rows are one of every
*kind* of row of its test statement (`--kinds 1`): a kind is a setting of the selectors of the
preprocessed schedule, the row's own and those of the row before (a chain's first row, one
inside, its last, RMSNorm's tail row with MUFU.RSQ, padding). That is 3,735 rows of gadgets and
158 rows of operations. No row returned another output, and none was left without a verdict.

The decode circuits add 414 rows of a gadget and 328 rows of operations. No row returned another output. One row
needs more time per solver query than the default 120 s: the soft circuit's row for a tile with a single key. That
key's score is its own maximum, so the exponent's fused multiply-add, score × c − RN(score × c), cancels down to the
product's rounding error (here −1.03 · 10⁻⁸). With queries of up to an hour (`--timeout 3600`) the row is unique,
in 29 minutes. Split along that multiply-add it is fixed in about a minute, a second proof of the same:

1. the row's inputs fix the multiply-add's operands (`--ask` of their columns: fixed, 49 s);
2. on these operands the multiply-add's output is unique (the gadget's own export, which has this row's triple: 9 s);
3. that output is EX2's input, whose sign, exponent and mantissa columns it fixes (they are a bit, 8 bits and 23
   bits, range-checked, so the number they make is below 2^32 and decomposes one way);
4. with those columns given (`--pin`), the row's outputs are fixed (1 s).

The multiply-add's constraints in the soft row are the gadget's own (the same `fma::eval`), so the four steps prove
the row's outputs fixed by its inputs.

One fix to an export: in the short row's state statement every read of the tile before's maximum read a tile the
export also writes, so the check, which tells a read by an entry that no exported row writes, took that read for a
write, and asked of the row that it fix a value it only reads. The statement now also has the row's first tile,
which reads a maximum no exported row writes; with that, all its rows are fixed.

Most rows need no search: the values follow one from another (a constraint with one unknown, a
lookup with a known key, a number's digits). Where they do not, the check pins intermediate
values by proofs of their own before it asks about the outputs: an operand that a table decodes,
a bit whose other value leads to a contradiction, a column that a part of the system fixes. A
row of the GEMM (386 columns, 16 products, 17 aligned terms) takes about 20 seconds, the slowest
rows (of the value circuit) up to 400; the whole table takes about half an hour on 12 cores.

Limits, in the order of their weight:

- It is a statement about the rows checked, not about all inputs. The gadgets' rows cover their
  cases (zeros, subnormal numbers, ties, overflow, infinities, the caps of every shift); the
  operations' rows are those of the test statements, whose values are ordinary numbers.
- An operation is checked row by row. That the rows compose (every row's input is another's
  output or a committed value, under the name the schedule gives it) is by the preprocessed
  schedule and the bus. The check of a first row takes a value that every row repeats (RMSNorm's
  r) from the row after it. So does the first row of a segment, where the row before hands such a
  value nothing: the split-KV combine's weights circuit has one segment per head row, whose
  log-sum-exp is the same on every row and fixed on one of them (the circuit's cheat test checks
  that row's constraint). Without this rule the check reported that column as another output on
  the second head row's first row.
- The openings are not checked: Plonky3's BLAKE3 circuit and `blake3_open.rs` around it (the
  chaining of compressions, the tree, the keys), nor the embedding lookup's AIR (`embed.rs`),
  which is an opening too. The final norm, the LM head and the last layer's residual add are the
  circuits of `rms`, `gate` and `res` ([Zero-knowledge proofs](zero-knowledge-proofs.md)), of the same shapes; the check was not run again for
  them.
- It says nothing about the honest value being the right one. That is what the comparisons with
  the reference and the hardware are for.
