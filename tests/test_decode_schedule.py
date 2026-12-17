"""A generated batch's forward schedule (poc/decode_column.Shape.forward), against what the H100 NVL ran.  No GPU.

  - FlashAttention's splits in the prompt forward: one prompt of 1 to 512 tokens through the dense entry point
    (1-128: 1, 129-256: 2, 257-320: 3, 321-512: 1, profiled on the H100 NVL with FlashAttention 2.8.3); equal-length
    batches of 2, 4 and 8 (dense, 1); padded batches (the variable-length entry point, which splits decode only: 1).
  - cuBLAS's split-K: the measured table up to 256 rows, none above (research/decode/splitk_rows.py found none at
    257-512 rows, and reproduced the table at 1-256).
  - A column's model takes the forward's schedule.

    python -m pytest tests/test_decode_schedule.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poc import decode as DC, decode_column as DCOL, slices as S  # noqa: E402

MEASURED_ONE_PROMPT = {**{P: 1 for P in range(1, 129)}, **{P: 2 for P in range(129, 257)},
                       **{P: 3 for P in range(257, 321)}, **{P: 1 for P in range(321, 513)}}


def test_prompt_splits_one_prompt():
    for P, want in MEASURED_ONE_PROMPT.items():
        assert DCOL.Shape((P,), 2).forward(0)["fa2_splits"] == want, P


def test_prompt_splits_equal_and_padded_batches():
    for B in (2, 4, 8):
        for P in (64, 129, 192, 257, 320, 1000, 4096):
            assert DCOL.Shape((P,) * B, 2).forward(0)["fa2_splits"] == 1, (B, P)
    for lens in ((63, 64), (129, 192), (520, 962, 1379, 1851)):
        assert DCOL.Shape(lens, 2).padded
        assert DCOL.Shape(lens, 2).forward(0)["fa2_splits"] == 1, lens


def test_decode_steps_unchanged():
    d = S.Dims()
    for lens in ((192,), (520, 962, 1379, 1851), (64, 64)):
        sh = DCOL.Shape(lens, 24)
        for step in (1, 10, 23):
            assert sh.forward(step)["fa2_splits"] == DC.fa2_num_splits(len(lens), d.kv_heads, sh.t_max(step))


def test_split_k_rows():
    sk = DC.SplitK()
    sh = DCOL.Shape((63, 64), 2)                          # a padded prompt forward of 128 rows: the table's
    assert sh.forward(0)["rows"] == 128
    assert sh.forward(0)["split_k"]["down"] == sk.splits("down_proj", 128) > 1
    assert all(s == 1 for s in DCOL.Shape((300,), 2).forward(0)["split_k"].values())      # 300 rows: none


def test_column_takes_the_schedule():
    d, cos, sin = S.Dims(), [0] * 128, [0] * 128
    col = DCOL.Column(d, DCOL.Shape((192,), 2), 0, 191, cos, sin)
    assert (col.ns, col.t_max, col.sp is not None) == (2, 192, True)
    assert col.zk_column()["fa2"] == {"splits": 2, "t_max": 192, "tile": DCOL.W}
    col = DCOL.Column(d, DCOL.Shape((63, 64), 2), 1, 63, cos, sin)
    assert col.ns == 1 and col.sp is None and col.splits["down"] > 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(name, "ok")
