"""The blog figures: proving cost against the detection threshold, from the cost model and real proofs.

    python research/proving_cost/plot_costs.py        (from the repository root)  -> research/proving_cost/plots/

Detection threshold (work-weighted sampling, p = min(1, lam x work)): within a challenged token, faking more than a
share f = ln(1/(1-c)) / (lam W) of its computation is caught with probability at least c (with n samples expected,
f = ln(1/(1-c)) / n while no element is certain to be sampled).  Across tokens: n_tok challenged tokens at a fixed
per-token budget bound the share of deviating tokens at 1 - (1-c)^(1/n_tok), whatever the number served.  Serving:
each served token challenged with probability r caps the total number of deviating tokens at ln(1/(1-c)) / (-ln(1 - c_in r)),
c_in the within-token confidence, however many tokens are served.

Cost: compressions (costs.py: the Qwen3-4B fit, rescaled by row length for Qwen3-32B) x K.  K is
measured: the CPU time of real prove phases (data/measured/*.json; the proof processes and the Python prover, from
getrusage; AVX-512 build, patched p3-fri, the Python prover's thread pools at 1) per BLAKE3 compression, pooled over
the context-500 runs on 64 CPUs (32 cores, 16 proofs x 4 threads).  Physical core-seconds = CPU-seconds / 2 (two
hardware threads per core, both busy); CPU-hours = core-hours / 56, one Xeon Platinum 8480CL (the PoC's server has
two).  Busy time only: the jobs held their cores for longer (a proof's 4 threads are idle part of the time).
Figure 1 at context 500; figure 2 at context 32,000 (the last token of a 32,000-token prefill), with the attention
replay before proving; figure 3: serving H100s per proving CPU against the number of deviating tokens caught at 90%, for
Qwen3-32B and Qwen3-4B prefill (2,302 samples per challenged token: 0.1% of its computation at 90%)."""
import csv, glob, json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "plots")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)
import costs  # noqa: E402
from poc import sampling, slices as S  # noqa: E402

DELTAS = (0.70, 0.90)
COLORS = {0.70: "#86b6ef", 0.90: "#3987e5"}            # blue, light -> dark (ordinal; validated)
Q32_COLORS = {0.70: "#1baf7a", 0.90: "#0e7f5a"}        # aqua, light -> dark (ordinal; validated vs the blues)
Q32_DASH = (0, (6, 2, 1.5, 2))
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
                     "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

# ---- measured runs: CPU of the prove phase, per challenged token
measured = []
for f in sorted(glob.glob(os.path.join(HERE, "data", "measured", "*.json"))):
    r = json.load(open(f))
    ru = r["rusage"]
    assert r.get("accepted", True) and not r["hangs"], f
    lw = list(r["lamW"].values())
    m = dict(model=r["model"], run=r["run"], context=r["context"], confidence=r["confidence"], cpus=r.get("cpus", 64),
             tokens=len(lw), compressions=r["compressions_total"], cpu_s=ru["python_cpu_s"] + ru["children_cpu_s"],
             python_cpu_s=ru["python_cpu_s"], wall_s=ru["wall_s"], lamW=float(np.mean(lw)),
             elements=sum(r["sampled"].values()) / len(lw))
    if "predicted" in r:
        m["predicted"] = r["predicted"]["sampled"]
    measured.append(m)
for m in measured:
    m["cpu_s_per_compression"] = m["cpu_s"] / m["compressions"]
    m["core_h"] = m["cpu_s"] / 2 / 3600 / m["tokens"]                       # physical core-hours per challenged token
    m["reserved_core_h"] = m["cpus"] / 2 * m["wall_s"] / 3600 / m["tokens"]  # the job's cores held for its wall time
    m["cpu_h"] = m["core_h"] / 56                                           # hours of a whole 56-core CPU
    m["faked_share"] = math.log(1 / (1 - m["confidence"])) / m["lamW"]
at500 = [m for m in measured if m["context"] == 500 and m["cpus"] == 64]   # K: the 64-CPU layout (16 proofs x 4 threads)
K_CPU = sum(m["cpu_s"] for m in at500) / sum(m["compressions"] for m in at500)
K_CORE = K_CPU / 2
CORES = 56                                               # one Xeon Platinum 8480CL
K_PLOT = K_CORE / CORES                                  # seconds of a whole CPU per compression
for m in measured:
    print(f"{m['model']:9s} context {m['context']:>6} conf {m['confidence']:.0%}: {m['compressions']:>10,} compressions, "
          f"{m['cpu_s']:8,.0f} CPU-s ({m['python_cpu_s']:5,.0f} Python) = {m['cpu_s_per_compression']:.4f} per compression; "
          f"{m['core_h']:.2f} core-h per challenged token busy, {m['reserved_core_h']:.2f} reserved; bound {m['faked_share']:.3%}"
          + (f"; predicted compressions {m['predicted'] / m['compressions'] - 1:+.1%}" if "predicted" in m else ""))
print(f"K = {K_CPU:.4f} CPU-s = {K_CORE:.4f} physical core-s per compression (pooled, context 500, 64 CPUs: "
      + ", ".join(f"{m['model']} {m['cpu_s_per_compression']:.4f}" for m in at500) + ")")


# ---- model curves, context 500 (the last token of a 500-token prefill)
C4 = {op: (costs.A[op], costs.B[op]) for op in costs.A}                  # Qwen3-4B: the fit itself
D32 = S.Dims(layers=64, hidden=5120, ffn=25600, heads=64, kv_heads=8, head_dim=128, vocab=151936, tied=False)
C32, _ = costs.costs(D32)


def comp(tok, pl, C):
    return sum(c for _, c in costs.expected_compressions(tok, pl, C).values())


def replay_dims(d, keys):
    return costs.replay_s(d.heads, d.layers, keys, d.head_dim, d.head_dim)


z = np.zeros(128, np.uint16)
tok = S.Token(S.Dims(), 500, 499, z, z)
curve = []
for phi in np.logspace(-5, np.log10(0.03), 36):
    pl = sampling.plan(tok, phi, "work")
    curve.append((pl["expected_elements"], K_PLOT * comp(tok, pl, C4) / 3600, pl["lam"] * pl["total_work"]))
curve = np.array(curve)                                   # n, CPU-hours, lam * W
dense = K_PLOT * comp(tok, sampling.plan(tok, 1.0, "work"), C4) / 3600

tok32 = S.Token(D32, 500, 499, z, z)
curve32 = []
for phi in np.logspace(-6, np.log10(0.03), 48):
    pl = sampling.plan(tok32, phi, "work")
    curve32.append((pl["expected_elements"], K_PLOT * comp(tok32, pl, C32) / 3600, pl["lam"] * pl["total_work"]))
curve32 = np.array(curve32)
curve32 = curve32[curve32[:, 2] >= curve[0, 2]]
dense32 = K_PLOT * comp(tok32, sampling.plan(tok32, 1.0, "work"), C32) / 3600
curve32 = curve32[curve32[:, 1] <= 0.8]                    # far enough for the 0.01% run (0.56 CPU-h per token)


def at(c, lw):
    """CPU-hours of a model curve at lam * W = lw."""
    return float(np.exp(np.interp(np.log(lw), np.log(c[:, 2]), np.log(c[:, 1]))))


x_ex, x_ex32 = at(curve, 2302.6), at(curve32, 2302.6)
print(f"0.1% at 90% (2,302 samples), context 500: Qwen3-4B {x_ex:.4f}, Qwen3-32B {x_ex32:.4f} CPU-hours per challenged "
      f"token; dense {dense:,.1f} / {dense32:,.1f} CPU-hours (model)")

# ---- figure 1: within a challenged token
pct = FuncFormatter(lambda v, _: f"{v * 100:g}%")
fig, ax = plt.subplots(figsize=(7.4, 5.9), dpi=200)
ax.grid(True, which="major", color=GRID, linewidth=0.7)
ax.set_axisbelow(True)
for d in DELTAS:
    f = math.log(1 / (1 - d)) / curve[:, 2]
    ax.plot(curve[:, 1], f, color=COLORS[d], lw=1.6, solid_capstyle="round")
for d in (0.70, 0.90):
    ax.plot(curve32[:, 1], math.log(1 / (1 - d)) / curve32[:, 2], color=Q32_COLORS[d], lw=1.6, ls=Q32_DASH, dash_capstyle="round")
shapes = {500: "o", 4000: "D", 8000: "s", 16000: "v", 32000: "^"}
for m in measured:
    face = INK if m["model"] == "Qwen3-4B" else Q32_COLORS[m["confidence"]]
    ax.plot(m["cpu_h"], m["faked_share"], shapes[m["context"]], ms=7 if shapes[m["context"]] != "D" else 6,
            mec=INK if m["model"] == "Qwen3-4B" else SURFACE, mew=1.0, mfc=face, zorder=5)
ax.annotate(f"2,302 samples: threshold 0.1% at 90%\nconfidence: {x_ex:.3f} CPU-hours ({x_ex * 3600:.0f} s)\n"
            f"(Qwen3-32B {x_ex32:.3f})", (x_ex, 1e-3), xytext=(0.025, 0.05), textcoords="axes fraction", fontsize=8.2, va="bottom",
            color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=0))
ax.axvline(dense, color=MUTED, lw=1)
ax.annotate(f"proving every element of the\ntoken: {dense:,.0f} CPU-hours for\nQwen3-4B, {dense32:,.0f} for Qwen3-32B", (dense, 0.12), xytext=(-6, 0),
            textcoords="offset points", ha="right", va="top", fontsize=8.5, color=INK2)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(curve[0, 1] * 0.6, dense * 3)                # Qwen3-32B's dense proof is off to the right (text)
ax.set_ylim(1.5e-5, 0.3)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
ax.yaxis.set_major_formatter(pct)
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("CPU-hours of proving per challenged token (one CPU: 56-core Xeon Platinum 8480CL)")
ax.set_ylabel("detection threshold\n(share of the token's computation)")


def loglog(x, xs, ys):
    lx, lxs, lys = np.log(np.clip(np.asarray(x, float), 1e-12, None)), np.log(xs), np.log(ys)
    out = np.interp(lx, lxs, lys)
    lo, hi = lx < lxs[0], lx > lxs[-1]
    out = np.where(lo, lys[0] + (lx - lxs[0]) * (lys[1] - lys[0]) / (lxs[1] - lxs[0]), out)
    out = np.where(hi, lys[-1] + (lx - lxs[-1]) * (lys[-1] - lys[-2]) / (lxs[-1] - lxs[-2]), out)
    return np.exp(out)


handles = [Line2D([], [], color=COLORS[d], lw=1.6, label=f"Qwen3-4B, {d:.1%}".replace(".0%", "%") + " confidence") for d in DELTAS]
handles += [Line2D([], [], color=Q32_COLORS[d], lw=1.6, ls=Q32_DASH, label=f"Qwen3-32B, {d:.0%} confidence") for d in (0.70, 0.90)]
handles += [Line2D([], [], ls="", marker=shapes[c], ms=6.5 if c != 4000 else 5.5, mec=INK, mfc=MUTED, label=f"proven run, context {c:,}")
            for c in sorted({m["context"] for m in measured})]
handles += [Line2D([], [], ls="", marker="o", ms=6.5, mec=INK, mfc=INK, label="black: Qwen3-4B, green: Qwen3-32B")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), fontsize=7.6, labelcolor=INK2, ncol=3,
           columnspacing=1.4, handlelength=2.6)
fig.suptitle("Proving cost per challenged token vs. detection threshold", x=0.02, ha="left",
             fontsize=12, color=INK, y=0.985)
fig.subplots_adjust(left=0.135, right=0.965, bottom=0.27, top=0.935)
for ext in ("png", "svg"):
    fig.savefig(os.path.join(OUT, f"within_token.{ext}"))

# ---- figure 2: across tokens, fixed per-token budget (1,000 samples per challenged token)
N_PER_TOKEN = 1000
lw_at = lambda c: float(np.exp(np.interp(np.log(N_PER_TOKEN), np.log(c[:, 0]), np.log(c[:, 2]))))
CTX2 = 32000                                             # figure 2: the last token of a 32,000-token prefill
replay_core_h = lambda s: s / 2 / 3600 / CORES            # single-threaded CPU-s -> CPU-hours (2 threads per core, 56 cores)
plan_n = lambda tk: sampling.plan(tk, None, "work", None, math.log(10) / N_PER_TOKEN, 0.9)    # lam W = N_PER_TOKEN
tok4_2, tok32_2 = S.Token(S.Dims(), CTX2, CTX2 - 1, z, z), S.Token(D32, CTX2, CTX2 - 1, z, z)
c_tok = K_PLOT * comp(tok4_2, plan_n(tok4_2), C4) / 3600 + replay_core_h(replay_dims(S.Dims(), CTX2))
c_tok32 = K_PLOT * comp(tok32_2, plan_n(tok32_2), C32) / 3600 + replay_core_h(replay_dims(D32, CTX2))
ntok = np.logspace(0, 6, 61)
fig2, ax2 = plt.subplots(figsize=(7.4, 4.3), dpi=200)
ax2.grid(True, which="major", color=GRID, linewidth=0.7)
ax2.set_axisbelow(True)
rows2 = []
for d in DELTAS:
    f = 1 - (1 - d) ** (1 / ntok)
    ax2.plot(ntok * c_tok, f, color=COLORS[d], lw=1.6, solid_capstyle="round")
    rows2 += [("Qwen3-4B", d, int(round(t)), t * c_tok, v) for t, v in zip(ntok, f)]
f90 = 1 - (1 - 0.90) ** (1 / ntok)
ax2.plot(ntok * c_tok32, f90, color=Q32_COLORS[0.90], lw=1.6, ls=Q32_DASH, dash_capstyle="round")
rows2 += [("Qwen3-32B", 0.90, int(round(t)), t * c_tok32, v) for t, v in zip(ntok, f90)]
ax2.set_xscale("log"); ax2.set_yscale("log")
ax2.set_ylim(1e-6, 1.05)
ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
ax2.yaxis.set_major_formatter(pct)
ax2.yaxis.set_major_locator(LogLocator(numticks=8))
ax2.yaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel("CPU-hours of proving in total (one CPU: 56-core Xeon Platinum 8480CL)")
ax2.set_ylabel("detection threshold\n(share of tokens)")
h2 = [Line2D([], [], color=COLORS[d], lw=1.6, label=f"Qwen3-4B, {d:.0%} confidence ({c_tok:.4f} CPU-h per token)") for d in DELTAS]
h2 += [Line2D([], [], color=Q32_COLORS[0.90], lw=1.6, ls=Q32_DASH, label=f"Qwen3-32B, 90% confidence ({c_tok32:.4f} CPU-h per token)")]
ax2.legend(handles=h2, loc="lower left", fontsize=8, labelcolor=INK2)
fig2.suptitle("Total proving budget vs. detection threshold across tokens", x=0.02, ha="left",
              fontsize=12, color=INK, y=0.985)
fig2.text(0.02, 0.925, f"Cost model, {N_PER_TOKEN:,} sampled elements per challenged token, context {CTX2:,}.",
          fontsize=8.5, color=INK2, va="top")
fig2.subplots_adjust(left=0.165, right=0.965, bottom=0.12, top=0.87)
for ext in ("png", "svg"):
    fig2.savefig(os.path.join(OUT, f"across_tokens.{ext}"))

# ---- figure 3: serving GPUs per proving CPU, Qwen3 prefill on H100.  Each served token is challenged with probability
# r and its 2,302 samples (lam W = ln(10) / 0.1%) catch a token deviating in more than 0.1% of its computation with
# probability >= 0.9, so it is caught with probability >= 0.9 r; D deviating tokens all go undetected with probability
# (1 - 0.9 r)^D, at most 10% for D >= ln(10) / -ln(1 - 0.9 r).  The number caught at 90% therefore fixes r, however many
# tokens are served, and r fixes the ratio: one proving CPU keeps up with G = 1 / (r x tokens/s per GPU x c_tok) GPUs,
# c_tok in seconds of a whole CPU per challenged token.
# Qwen3-32B: 10,000 prefill tokens/s per H100 (Naci), c_tok from the cost model at context 500.  Qwen3-4B: Naci's figures,
# 85,000 tokens/s (the same FLOP rate) and 60 s per challenged token (the model gives 64 s; its work ratio, 7.8x, would
# give 78,000 tokens/s: the product, which is all that matters here, is within 2%).
tok32_3 = S.Token(D32, 500, 499, z, z)
c_tok32_3 = K_PLOT * comp(tok32_3, sampling.plan(tok32_3, None, "work", None, 0.001, 0.9), C32)
SERVE = {"Qwen3-32B": (10_000, c_tok32_3), "Qwen3-4B": (85_000, 60.0)}  # tokens/s per H100, CPU-s per challenged token
SERVE_STYLE = {"Qwen3-4B": dict(color=COLORS[0.90], ls="-"), "Qwen3-32B": dict(color=Q32_COLORS[0.90], ls=Q32_DASH)}
dev = np.logspace(6, 13, 141)                            # deviating tokens caught at 90%
r_of = lambda D: -np.expm1(-math.log(10) / D) / 0.9      # share of tokens proven for that threshold
rows3 = []
fig3, ax3 = plt.subplots(figsize=(7.4, 4.9), dpi=200)
ax3.grid(True, which="major", color=GRID, linewidth=0.7)
ax3.set_axisbelow(True)
for name in ("Qwen3-4B", "Qwen3-32B"):
    tps, cs = SERVE[name]
    g = 1 / (r_of(dev) * tps * cs)
    ax3.plot(dev, g, lw=1.6, solid_capstyle="round", dash_capstyle="round", **SERVE_STYLE[name])
    rows3 += [(name, tps, f"{cs:.4g}", f"{x:.6g}", f"{y:.6g}", f"{r:.6g}") for x, y, r in zip(dev, g, r_of(dev))]
ax3.set_xscale("log"); ax3.set_yscale("log")
ax3.set_xlim(1e7, 1e12); ax3.set_ylim(10, 1e5)
big = lambda v, _: (f"{v / 1e12:g}T" if v >= 1e12 else f"{v / 1e9:g}B" if v >= 1e9 else f"{v / 1e6:g}M" if v >= 1e6 else f"{v:,.0f}")
ax3.xaxis.set_major_formatter(FuncFormatter(big))
ax3.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
for a in (ax3.xaxis, ax3.yaxis):
    a.set_minor_formatter(NullFormatter())
ax3.set_xlabel("number threshold of deviating tokens caught at 90% probability")
ax3.set_ylabel("serving H100 GPUs per proving CPU")
k32 = SERVE["Qwen3-32B"][0] * SERVE["Qwen3-32B"][1]      # fraction proven (Qwen3-32B) = 1 / (G x k32)
sec = ax3.secondary_yaxis("right", functions=(lambda g: 1 / (np.asarray(g, float) * k32), lambda r: 1 / (np.asarray(r, float) * k32)))
sec.yaxis.set_major_locator(LogLocator(numticks=10))
sec.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{round(math.log10(v))}}}$"))
sec.yaxis.set_minor_formatter(NullFormatter())
sec.spines["right"].set_color(AXIS)
sec.set_ylabel("fraction of tokens proven (Qwen3-32B)")
ax3.spines["right"].set_visible(False)
ax3.legend(handles=[Line2D([], [], lw=1.6, label=n, **SERVE_STYLE[n]) for n in ("Qwen3-4B", "Qwen3-32B")],
           loc="upper left", fontsize=8.5, labelcolor=INK2, handlelength=2.6)
fig3.suptitle("Serving GPUs per proving CPU", x=0.02, ha="left", fontsize=12, color=INK, y=0.985)
fig3.text(0.02, 0.925, "Cost model at 2,302 FLOP-weighted elements proven per token. ~60 CPU seconds for Qwen3-4B, ~150 for "
          "Qwen3-32B.\nServing: 10,000 tokens/s per H100 for Qwen3-32B, about 85,000 for Qwen3-4B (same FLOP rate).\n"
          "Proving CPU: 56-core Xeon Platinum 8480CL. Deviating token: more than 0.1% of its compute deviates.",
          fontsize=8, color=INK2, va="top", linespacing=1.45)
fig3.subplots_adjust(left=0.13, right=0.87, bottom=0.11, top=0.80)
for ext in ("png", "svg"):
    fig3.savefig(os.path.join(OUT, f"serving_ratio.{ext}"))

# ---- the plotted numbers (table view)
for name, c, ds in (("within_token.csv", curve, DELTAS), ("within_token_qwen3_32b.csv", curve32, (0.70, 0.90))):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["elements_sampled", "cpu_hours_per_token_56_core_cpu"] + [f"deviating_share_ruled_out_at_{d}" for d in ds])
        for n, ch, lw in c:
            w.writerow([f"{n:.1f}", f"{ch:.6g}"] + [f"{math.log(1 / (1 - d)) / lw:.6g}" for d in ds])
with open(os.path.join(OUT, "measured_runs.csv"), "w", newline="") as fh:
    keys = ["model", "run", "context", "confidence", "cpus", "tokens", "elements", "lamW", "faked_share", "compressions", "cpu_s",
            "python_cpu_s", "cpu_s_per_compression", "core_h", "cpu_h", "wall_s", "reserved_core_h", "predicted"]
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    for m in measured:
        w.writerow(m)
with open(os.path.join(OUT, "across_tokens.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["model", "confidence", "tokens_challenged", "cpu_hours_total_56_core_cpu", "deviating_token_share_ruled_out"])
    w.writerows(rows2)
with open(os.path.join(OUT, "serving_ratio.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["model", "serving_tokens_per_s_per_h100", "proving_cpu_s_per_challenged_token_56_core_cpu",
                "deviating_tokens_caught_at_90pct", "serving_h100_per_proving_cpu", "fraction_of_tokens_proven"])
    w.writerows(rows3)
print(f"per-token budget for figure 2 (context {CTX2:,}, {N_PER_TOKEN:,} samples): {c_tok:.4f} CPU-hours (Qwen3-32B {c_tok32:.4f}); written to {OUT}")
for name, (tps, cs) in SERVE.items():
    for g in (10, 100, 1000):
        r = 1 / (g * tps * cs)
        print(f"figure 3, {name} ({tps:,} tokens/s per H100, {cs:.1f} CPU-s per challenged token): {g:,} H100s per CPU -> "
              f"fraction proven {r:.3g}, {math.log(10) / -math.log1p(-0.9 * r):,.0f} deviating tokens caught at 90%")
