"""Second-round sampling: which elements of a challenged token get proven.

Every element is sampled independently with probability p = min(1, lam * weight), where weight is
the element's work (default), its output bits, or 1.  lam is set so that the expected proven work
is a fraction phi of the token's total work.  With work weighting, a cheater gains the same skipped
work per unit of detection risk wherever they cheat, and the work they can skip while evading
detection with probability `evasion` is at most ln(1/evasion) / lam.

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
    """Sample elements.  min_per_kind > 0 adds random elements so every element kind is exercised
    (useful for tests; it only ever adds checks)."""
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


def skipped_work_bound(pl, evasion, token_rate=1.0):
    """Work (in multiply-accumulates) a cheater can skip while evading detection with probability
    `evasion`, when each token is challenged with probability token_rate.  Work weighting only."""
    return math.log(1.0 / evasion) / (pl["lam"] * token_rate)


def falsified_bits_bound(pl, evasion, token_rate=1.0):
    """Output bits a cheater can falsify while evading detection with probability `evasion`
    (combined or bits weighting)."""
    lam_bits = pl["lam_bits"] if pl["weighting"] == "combined" else pl["lam"]
    return math.log(1.0 / evasion) / (lam_bits * token_rate)
