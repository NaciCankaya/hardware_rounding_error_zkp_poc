# Third-party code and data

This repository is licensed under the Apache License 2.0 (`LICENSE`). It contains the following
third-party material under its own terms.

## Bit-exact emulator — `emulator/`

Unmodified copy of four files from
[hardware_rounding_error_predictor](https://github.com/NaciCankaya/hardware_rounding_error_predictor)
at commit `c21146d` (see `emulator/VENDORED.txt`). Apache License 2.0 (`emulator/LICENSE`).

## Plonky3 p3-fri 0.8.0 — `zk/vendor/p3-fri/`

The crates.io package of p3-fri 0.8.0 from [Plonky3](https://github.com/Plonky3/Plonky3) (commit
`a21e3ed4`), with one modified file, `src/hiding_pcs.rs`: it takes Plonky3 0.9.0-rc.2's fix of a
deadlock in the hiding PCS (see `zk/vendor/p3-fri/VENDORED.txt` and the note at the top of that
file). MIT License or Apache License 2.0 (`zk/vendor/p3-fri/LICENSE-MIT`,
`zk/vendor/p3-fri/LICENSE-APACHE`), Copyright (c) 2022 The Plonky3 Authors.

## BLAKE3 round function — `poc/b3gpu.py`, `poc/blake3.py`

The BLAKE3 G function, its round order and the message permutation in the GPU kernel
(`poc/b3gpu.py`) follow Pearl Research Labs' CUDA implementation in
[pearl](https://github.com/pearl-research-labs/pearl), `miner/pearl-gemm/csrc/blake3/blake3.cuh`,
commit `d7c517d`; the CPU code (`poc/blake3.py`) uses the same round order and permutation. That
code is under the ISC License:

```
ISC License

Copyright (c) 2025-2026 Pearl Research Labs
Copyright (c) 2015-2016 The Decred developers

Permission to use, copy, modify, and distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

## BLAKE3 test vectors — `data/blake3_test_vectors.json`

The official test vectors (`test_vectors/test_vectors.json`) of the
[BLAKE3 reference repository](https://github.com/BLAKE3-team/BLAKE3), released into the public
domain (CC0 1.0) and alternatively under Apache License 2.0.

## Prompt text — `data/moby_dick.txt`

Herman Melville, *Moby-Dick; or, The Whale* (1851). Public domain.
