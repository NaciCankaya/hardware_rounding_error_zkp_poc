"""Second-round sampling: which elements of a challenged token get proven.

Every element is sampled independently with probability p = min(1, lam * weight), where weight is
the element's work (default), its output bits, or 1.  lam is set so that the expected proven work
is a fraction phi of the token's total work.  With work weighting, a cheater gains the same skipped
work per unit of detection risk wherever they cheat within a column, and the work they can skip in
one challenged column while evading detection with probability `evasion` is at most
ln(1/evasion) / lam (`skipped_work_bound`).

Across a request the two levels do not combine into a bound on total work: the columns are a sample
of n of M drawn without replacement, and a lie concentrated in few columns evades whenever none of
them is drawn, however large it is.  `request_evasion` gives the exact probability for a given
spread of a lie over the columns, and `columns_for_detection` how many columns a lie must reach.

weighting="combined": p = min(1, max(lam * work, lam_bits * bits)).  lam is set as for work
weighting (the work rule alone proves a fraction phi of the work) and lam_bits so that the bits rule
alone samples a fraction phi_bits of the token's output bits.  Both bounds then hold at once: skipped
work at most ln(1/evasion) / lam, and falsified output bits at most ln(1/evasion) / lam_bits.  Work
and output bits are public (shapes and dtypes), so the probabilities reveal nothing about values.
"""
import math

import numpy as np


def _solve(target, f):
    """Smallest lam with f(lam) >= target (f increasing)."""
    lo, hi = 0.0, 1.0
    while f(hi) < target and hi < 1e30:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return hi


def plan(tok, phi, weighting="work", phi_bits=None, bound=None, confidence=None):
    """bound, confidence (work weighting): instead of phi, lam = ln(1 / (1 - confidence)) / (bound * total work),
    so a cheater who fakes a share `bound` of the token's work is caught with probability at least `confidence`."""
    fam = tok.families()
    count = np.array([f[1] for f in fam], np.float64)
    work = np.array([f[2] for f in fam], np.float64)
    bits = np.array([f[3] for f in fam], np.float64)
    total, total_bits = float((count * work).sum()), float((count * bits).sum())
    lam_bits = None
    if weighting == "combined":
        lam = _solve(phi * total, lambda x: float((count * np.minimum(1.0, x * work) * work).sum()))
        lam_bits = _solve(phi_bits * total_bits, lambda x: float((count * np.minimum(1.0, x * bits) * bits).sum()))
        p = np.minimum(1.0, np.maximum(lam * work, lam_bits * bits))
    elif bound is not None:
        assert weighting == "work" and 0 < bound <= 1 and 0 < confidence < 1, (weighting, bound, confidence)
        lam = math.log(1 / (1 - confidence)) / (bound * total)
        p = np.minimum(1.0, lam * work)
        phi = float((count * p * work).sum()) / total
    else:
        weight = {"work": work, "bits": bits, "uniform": np.ones(len(fam))}[weighting]
        lam = _solve(phi * total, lambda x: float((count * np.minimum(1.0, x * weight) * work).sum()))
        p = np.minimum(1.0, lam * weight)
    return {"families": fam, "p": p, "lam": lam, "lam_bits": lam_bits, "weighting": weighting, "phi": phi,
            "phi_bits": phi_bits, "total_work": total, "expected_elements": float((count * p).sum()),
            "elements": int(count.sum()),
            "proven_work_fraction": float((count * p * work).sum()) / total,
            "sampled_bits_fraction": float((count * p * bits).sum()) / total_bits,
            "work_weighted_mean_element": float((count * work * work).sum() / total)}


def draw(tok, pl, rng, min_per_kind=0):
    """Sample elements.  min_per_kind > 0 (a test aid; it only ever adds checks) makes up to min_per_kind more draws
    of each kind short of that many, with replacement and duplicates dropped, so a kind may end with fewer: a kind
    with one element (the embedding lookup, the argmax) gets at most one."""
    specs = []
    for (prefix, count, _, _), p in zip(pl["families"], pl["p"]):
        k = rng.binomial(count, p)
        for i in sorted(rng.choice(count, size=k, replace=False).tolist()) if k else []:
            specs.append(tok.spec(prefix, i, count))
    if min_per_kind:
        by_kind = {}
        for f in pl["families"]:
            by_kind.setdefault(f[0][0], []).append(f)
        have = {}
        for s in specs:
            have[s[0]] = have.get(s[0], 0) + 1
        for kind, fams in by_kind.items():
            for _ in range(max(0, min_per_kind - have.get(kind, 0))):
                prefix, count, _, _ = fams[rng.integers(len(fams))]
                specs.append(tok.spec(prefix, int(rng.integers(count)), count))
    return list(dict.fromkeys(specs))


def skipped_work_bound(pl, evasion):
    """Work (in multiply-accumulates) a cheater can fake in one column and still evade detection with probability
    `evasion` once that column is challenged.  Faked elements are each sampled independently, so all of them are
    missed with probability prod(1 - p_e) <= exp(-lam * their work).  Work weighting, or the work rule of combined
    weighting.  Conditional on the column being challenged: across a request see request_evasion."""
    return math.log(1.0 / evasion) / pl["lam"]


def falsified_bits_bound(pl, evasion):
    """Output bits a cheater can falsify in one column and still evade detection with probability `evasion` once
    that column is challenged (bits weighting, or the bits rule of combined weighting).  Conditional, as
    skipped_work_bound."""
    lam_bits = pl["lam_bits"] if pl["weighting"] == "combined" else pl["lam"]
    return math.log(1.0 / evasion) / lam_bits


def request_evasion(q, n):
    """The exact probability that a lie evades both levels: n of the request's M = len(q) columns are challenged,
    uniformly without replacement, and column i's lie is then missed with probability q[i] (1 for an honest column;
    for a lie of w multiply-accumulates at most exp(-lam_i * w), with that column's own lam).  It is the mean, over all
    n-column subsets, of the product of their q: the degree-n coefficient of prod(1 + q_i x) over C(M, n), kept here
    as a running mean over the columns seen so far (O(M n); every update is a convex combination).  Columns forced
    into the challenge are not modelled."""
    if n > len(q):
        return 0.0
    a = [1.0] + [0.0] * n                     # a[j]: the mean product over j-subsets of the columns seen so far
    for m, qi in enumerate(q, start=1):
        for j in range(min(n, m), 0, -1):
            a[j] = ((m - j) * a[j] + j * float(qi) * a[j - 1]) / m
    return a[n]


def request_record(positions, challenged, forced, evasion):
    """What a request's first challenge bounds, for challenge2.json: `challenged` positions of `positions`, of which
    `forced` (a test aid) are always taken and the rest drawn uniformly without replacement from the others.  A lie must
    reach at least positions_for_detection of the unforced positions to be caught with probability 1 - evasion, even
    if each of them is caught once challenged (None: no random draw)."""
    M, n = positions - forced, max(0, challenged - forced)
    return {"positions": positions, "challenged": challenged, "forced": forced, "evasion": evasion,
            "positions_for_detection": columns_for_detection(M, n, evasion) if n else None}


def columns_for_detection(M, n, evasion):
    """The fewest of M columns a lie must reach to be caught with probability at least 1 - evasion when n columns are
    challenged and a challenged lying column always gets caught: the smallest K with C(M - K, n) / C(M, n) <= evasion
    (request_evasion with K columns at q = 0).  A lie in fewer columns evades more often, however large."""
    miss = 1.0
    for K in range(1, M + 1):
        miss = math.prod((M - K - i) / (M - i) for i in range(n)) if M - K >= n else 0.0
        if miss <= evasion:
            return K
    return M
