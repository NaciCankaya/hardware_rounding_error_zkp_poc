"""What the two levels of sampling bound (poc/sampling.py).  No GPU, no data.

  - request_evasion is the mean over all n-column subsets of the product of the columns' miss probabilities
    (brute force on small requests), and with K lying columns at q = 0 the hypergeometric miss.
  - columns_for_detection is the smallest such K.
  - Within a column, a lie's miss probability is at most exp(-lam * its work) under work weighting.
  - A concentrated lie defeats a bound on total work: the reason the per-request bound was withdrawn.

    python -m pytest tests/test_sampling.py
"""
import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poc import sampling  # noqa: E402


def _brute(q, n):
    subsets = list(itertools.combinations(range(len(q)), n))
    return sum(math.prod(q[i] for i in s) for s in subsets) / len(subsets)


def test_request_evasion_is_the_mean_over_subsets():
    rng = np.random.default_rng(1)
    for M in range(1, 9):
        for n in range(0, M + 1):
            q = rng.random(M).tolist()
            assert math.isclose(sampling.request_evasion(q, n), _brute(q, n), rel_tol=1e-12, abs_tol=1e-15), (M, n)


def test_lying_columns_hypergeometric():
    M, n = 500, 2
    for K in (1, 10, 46, 200):
        q = [0.0] * K + [1.0] * (M - K)
        want = math.comb(M - K, n) / math.comb(M, n)
        assert math.isclose(sampling.request_evasion(q, n), want, rel_tol=1e-12)


def test_columns_for_detection():
    for M, n, ev in ((500, 2, 0.2), (4804, 4, 0.2), (100, 30, 0.01), (10, 10, 0.5)):
        K = sampling.columns_for_detection(M, n, ev)
        miss = lambda k: math.comb(M - k, n) / math.comb(M, n)
        assert miss(K) <= ev and (K == 1 or miss(K - 1) > ev), (M, n, ev, K)


class _Families:
    def __init__(self, fam):
        self.fam = fam

    def families(self):
        return self.fam


def test_within_a_column():
    rng = np.random.default_rng(2)
    fam = [((f"k{i}",), int(rng.integers(1, 50)), float(rng.integers(1, 10_000)), 16.0) for i in range(30)]
    pl = sampling.plan(_Families(fam), 0.01)
    p = {f[0]: p for f, p in zip(pl["families"], pl["p"])}
    for _ in range(200):                                  # a lie in some elements of some families
        lie = [(f[0], f[2], int(rng.integers(0, f[1] + 1))) for f in fam if rng.random() < 0.3]
        miss = math.prod((1 - p[k]) ** m for k, _, m in lie)
        work = sum(w * m for _, w, m in lie)
        assert miss <= math.exp(-pl["lam"] * work) * (1 + 1e-12)
    w = sampling.skipped_work_bound(pl, 0.2)
    assert math.isclose(math.exp(-pl["lam"] * w), 0.2)


def test_concentrated_lie_defeats_a_total_work_bound():
    # the per-request figure ln(1/evasion) / (lam * n / M) treated the columns' work as if spread: a lie of that much
    # work, all in one column, evades whenever that column is not drawn
    M, n, ev, lam, column_work = 500, 2, 0.2, 2.4e-7, 4.2e9
    old_bound = math.log(1 / ev) / (lam * n / M)
    assert column_work > old_bound
    q = [math.exp(-lam * column_work)] + [1.0] * (M - 1)
    assert sampling.request_evasion(q, n) > 0.99


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(name, "ok")
