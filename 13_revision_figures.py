"""Revision step 13 - figures of the revised manuscript (Figures 1-5) and Figure S1.

Reads only results/ (steps 06-11) and writes PNG files (600 dpi) to figures/revision/.
Run:  python 13_revision_figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from scipy.stats import spearmanr

import revision_data as D

OUT = os.path.join(D.HERE, "figures", "revision")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
# Okabe-Ito colours, one per entity in all figures
CAT, CNN, TAB, BETW = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
RND, GRID = "#8c8c8c", "#d9d9d9"
VIS, MIRC = "#4d4d4d", "#ffffff"      # spectral domain: filled circle / open triangle
CAT_ = CAT
GR = "#555555"
W = D.WIDTHS
X = list(range(6))

R = D.stability("raw"); T = D.task_means(R)
r0 = R[R.rep == 0].set_index(["dataset", "target"])
T2 = T.set_index(["dataset", "target"])
for p in ["snv", "sg1"]:
    T2 = T2.join(D.stability(p).set_index(["dataset", "target"])[["stab_100", "null_100"]].add_suffix("_" + p))
T2 = T2.join(r0[["stab_100", "null_100"]].add_suffix("_r0"))
O = D.ossl(); AG = D.agreement("raw"); PA = D.alignment()


def grid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)


def title(ax, t):
    ax.set_title(t, loc="left", fontsize=9.5, fontweight="bold")


# ======================= Figure 1: overview
fig, ax = plt.subplots(figsize=(7.2, 4.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis("off")
def box(x, y, w, h, title, lines, ec=GR, fc="white", tsize=7.6, lsize=6.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", ec=ec, fc=fc, lw=1.0))
    ax.text(x + w/2, y + h - 2.2, title, ha="center", va="top", fontsize=tsize, fontweight="bold")
    yy = y + h - 6.6
    for ln in lines:
        if isinstance(ln, tuple): t, c = ln
        else: t, c = ln, "#222222"
        ax.text(x + w/2, yy, t, ha="center", va="top", fontsize=lsize, color=c); yy -= 3.3
def arrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=GR))
BW, H, Y = 17.5, 50, 10
xs = [0.8, 20.8, 40.8, 60.8, 80.8]
box(xs[0], Y, BW, H, "(a) Data", ["LimeSoDa", "15 datasets", "42 tasks", "SOC · pH · clay", "vis-NIR and MIR", "", "OSSL v1.2", "16 library–property", "combinations", "nested n = 50–500", "(64 tasks)"])
box(xs[1], Y, BW, H, "(b) Spectra", ["Raw", "", "SNV", "", "Savitzky–Golay", "first derivative", "window ±10 nm", "or ±10 cm⁻¹"])
box(xs[2], Y, BW, H, "(c) Models", [("CatBoost", CAT), ("boosted trees", CAT), "", ("1D-CNN", CNN), ("convolutional net", CNN), "", "10 × 10-fold CV,", "new seeds in", "each repetition", "", ("TabPFN", TAB), ("(supplement)", TAB)])
box(xs[3], Y, BW, H, "(d) Explanations", ["TreeSHAP", "(exact; CatBoost)", "bands and regions", "of 10–200 units", "", "Grouped", "Kernel SHAP", "(same estimator", "for all models)", "100-unit regions"])
box(xs[4], Y, BW, H, "(e) Reliability", ["RQ1 Stability S", "vs random groups", "", "RQ2 Drivers:", "samples, bands,", "accuracy", "", "RQ3 Agreement A", "vs seed consistency", "and noise ceiling", "", "RQ4 Enrichment E", "in reference windows"])
for i in range(4): arrow(xs[i] + BW + 0.6, xs[i+1] - 0.6, Y + H/2)
ax.text(50, 5.5, "Each measure is compared with a baseline: random groups (RQ1), seed consistency and estimator noise ceiling (RQ3)",
        ha="center", fontsize=6.6, color="#333333")
ax.text(50, 2.2, "and the share of the spectrum in reference windows (RQ4). Higher S, A and E mean more reliable explanations.",
        ha="center", fontsize=6.6, color="#333333")
fig.savefig(f"{OUT}/fig1_overview.png", dpi=600, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# ======================= Figures 2 and 3: RQ1 and RQ2

# ---------- Figure 2: RQ1
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axs[0]
S = np.column_stack([T.raw_stability] + [T[f"stab_{w}"] for w in W])
N = np.column_stack([T.raw_stability] + [T[f"null_{w}"] for w in W])
for s in S: ax.plot(X, s, color=CAT, lw=0.4, alpha=0.25)
for M, c, lab, ls, mk in [(S, CAT, "Contiguous regions", "-", "o"), (N, RND, "Random groups", "--", "s")]:
    ax.fill_between(X, np.percentile(M, 25, 0), np.percentile(M, 75, 0), color=c, alpha=0.15, lw=0)
    ax.plot(X, np.median(M, 0), color=c, lw=2, ls=ls, marker=mk, ms=4, label=lab)
ax.set_xticks(X); ax.set_xticklabels(["band"] + [str(w) for w in W])
ax.set_xlabel("Aggregation width (nm or cm$^{-1}$)"); ax.set_ylabel("Inter-fold stability S\n(higher = more reproducible)")
ax.set_ylim(0, 1); grid(ax); ax.legend(frameon=False, fontsize=7.5, loc="lower right"); title(ax, "(a) Stability across scales")
rng = np.random.default_rng(1)
def boxes(ax, data, labels, colors, marks):
    for i, (v, c, m) in enumerate(zip(data, colors, marks)):
        v = np.asarray(v, float)
        ax.boxplot(v, positions=[i], widths=0.55, showfliers=False, patch_artist=True,
            boxprops=dict(facecolor="white", edgecolor=c, lw=1.1), medianprops=dict(color=c, lw=2),
            whiskerprops=dict(color=c, lw=0.9), capprops=dict(color=c, lw=0.9))
        ax.scatter(i + rng.uniform(-.17, .17, len(v)), v, s=9, marker=m, facecolor=c, edgecolor="white", lw=0.4, alpha=0.8, zorder=3)
    ax.set_xticks(range(len(data))); ax.set_xticklabels(labels)
ax = axs[1]
boxes(ax, [T[f"gain_{w}"] for w in W], [str(w) for w in W], [CAT]*5, ["o"]*5)
for i, w in enumerate(W): ax.text(i, 0.66, f"{(T[f'gain_{w}'] > 0).sum()}", ha="center", fontsize=7)
ax.axhline(0, color="#333333", lw=0.7, ls=":"); ax.set_ylim(-0.25, 0.72); grid(ax)
ax.set_xlabel("Region width (nm or cm$^{-1}$)"); ax.set_ylabel("Contiguity gain ΔS\n(> 0: regions beat random groups)"); title(ax, "(b) Gain over random groups")
ax = axs[2]
g = [T2.stab_100 - T2.null_100, T2.stab_100_snv - T2.null_100_snv, T2.stab_100_sg1 - T2.null_100_sg1]
boxes(ax, g, ["Raw", "SNV", "SG 1st\nderiv."], [CAT]*3, ["o", "s", "D"])
for i, v in enumerate(g): ax.text(i, 0.66, f"{(v > 0).sum()}", ha="center", fontsize=7)
ax.axhline(0, color="#333333", lw=0.7, ls=":"); ax.set_ylim(-0.25, 0.72); grid(ax)
ax.set_ylabel("ΔS at 100 units"); title(ax, "(c) Pre-treatments")
fig.text(0.99, 0.005, "Numbers above boxes: tasks (of 42) with ΔS > 0", ha="right", fontsize=7, color="#555555")
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(f"{OUT}/fig2_scale.png", dpi=600); plt.close(fig)

# ---------- Figure 3: RQ2
fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.4))
from matplotlib.ticker import NullLocator
from scipy.stats import spearmanr
def dom_scatter(ax, x, y, logx=False, ticks=None):
    for d, c, m in [("vis-NIR", VIS, "o"), ("MIR", MIRC, "^")]:
        s = T.dom == d
        ax.scatter(x[s], y[s], s=20, marker=m, facecolor=c, edgecolor="#1a1a1a", lw=0.7, label=d, zorder=3)
    if logx:
        ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
    grid(ax)
def rho(ax, x, y, loc="top"):
    r, p = spearmanr(x, y); ptxt = "p < 0.001" if p < 0.001 else (f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}")
    ax.text(0.97, 0.95 if loc == "top" else 0.05, f"ρ = {r:.2f}\n{ptxt}".replace("-", "−"), transform=ax.transAxes,
            ha="right", va="top" if loc == "top" else "bottom", fontsize=7.5)
def t(ax, s): ax.set_title(s, loc="left", fontsize=8.5, fontweight="bold")
ax = axs[0, 0]; dom_scatter(ax, T.n_features, T.raw_stability, True, [300, 1000, 2000]); rho(ax, T.n_features, T.raw_stability)
ax.set_xlabel("Number of bands"); ax.set_ylabel("Band-level stability\n(higher = more reproducible)"); t(ax, "(a) Bands"); ax.legend(frameon=False, fontsize=7, loc="lower left")
ax = axs[0, 1]; dom_scatter(ax, T.zero_frac, T.raw_stability); rho(ax, T.zero_frac, T.raw_stability)
ax.set_xlabel("Share of unused bands"); t(ax, "(b) Sparsity")
ax = axs[0, 2]; dom_scatter(ax, T.r2_cat, T.raw_stability); rho(ax, T.r2_cat, T.raw_stability)
ax.set_xlabel("CatBoost R²"); t(ax, "(c) Accuracy")
ax = axs[1, 0]; dom_scatter(ax, T.n_samples, T.stab_100, True, [30, 100, 400]); rho(ax, T.n_samples, T.stab_100, "bottom")
ax.set_xlabel("Number of samples"); ax.set_ylabel("Region-level stability\n(higher = more reproducible)"); t(ax, "(d) Samples")
ax = axs[1, 1]; dom_scatter(ax, T.r2_cat, T.stab_100); rho(ax, T.r2_cat, T.stab_100, "bottom")
ax.set_xlabel("CatBoost R²"); t(ax, "(e) Accuracy")
for a in [axs[0,1], axs[0,2]]: a.set_ylim(axs[0,0].get_ylim())
axs[1,1].set_ylim(axs[1,0].get_ylim())
ax = axs[1, 2]
O["grp"] = O.library + "_" + O.property
ns = [50, 100, 200, 500]
for y, c, ls, mk, lab in [("stab_100", CAT, "-", "o", "Regions (100 units)"), ("r2_cat", "#000000", ":", "D", "CatBoost R²"), ("raw_stability", RND, "--", "s", "Single bands")]:
    for _, g in O.groupby("grp"): ax.plot(g.n, g[y], color=c, lw=0.4, alpha=0.3)
    med = O.groupby("n")[y].median(); ax.plot(med.index, med.values, color=c, lw=2, ls=ls, marker=mk, ms=3.5, label=lab)
ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
ax.set_xlabel("Samples (OSSL, nested)"); ax.set_ylabel("Stability or R²\n(higher is better)"); ax.set_ylim(-0.1, 1.0); grid(ax)
ax.legend(frameon=False, fontsize=6.5, loc="lower right"); t(ax, "(f) OSSL subsamples")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_drivers.png", dpi=600); plt.close(fig)


# ======================= Figures 4 and 5: RQ3 and RQ4
a, o = AG, O


# ---------------- RQ3 figure
def strip(ax, data, title):
    cols = [("CatBoost", data[0], CAT, "o"), ("1D-CNN", data[1], CNN, "s"),
            ("CatBoost", data[2], CAT, "o"), ("1D-CNN", data[3], CNN, "s"),
            ("CatBoost–\n1D-CNN", data[4], BETW, "D")]
    rng = np.random.default_rng(1)
    for i, (lab, v, c, m) in enumerate(cols):
        v = np.asarray(v)
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="white", edgecolor=c, linewidth=1.2),
                   medianprops=dict(color=c, linewidth=2), whiskerprops=dict(color=c, linewidth=1),
                   capprops=dict(color=c, linewidth=1))
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=14, marker=m, facecolor=c, edgecolor="white",
                   linewidth=0.5, alpha=0.85, zorder=3)
        ax.text(i, 1.08, f"{np.median(v):.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[0] for c in cols], fontsize=7)
    ax.axvline(1.5, color=GRID, lw=0.8); ax.axvline(3.5, color=GRID, lw=0.8)
    for xg, g in [(0.5, "Noise ceiling\n(same model)"), (2.5, "Seed consistency\n(same family)"), (4, "Between\nfamilies")]:
        ax.text(xg, -0.24, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, fontweight="bold")
    ax.set_ylim(-0.45, 1.18); ax.set_yticks(np.arange(-0.4, 1.01, 0.2))
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True)
strip(axs[0], [a.ceiling_cat, a.ceiling_cnn, a.cat_seed, a.cnn_seed, a.cross], "(a) LimeSoDa, 42 tasks")
strip(axs[1], [o.ceiling_cat, o.ceiling_cnn, o.cat_seed_consistency, o.cnn_seed_consistency, o.cross2],
      "(b) OSSL, 64 subsamples")
axs[0].set_ylabel("Spearman ρ of region importances\n(higher = more similar explanations)")
fig.text(0.5, 0.005, "Medians are printed above each group.", ha="center", fontsize=7.5, color="#555555")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.subplots_adjust(bottom=0.26); fig.savefig(f"{OUT}/fig4_agreement.png", dpi=600); plt.close(fig)

# ---------------- RQ4 figure
pa = PA
WIN = {("visnir", "SOC"): [(400, 1000), (1650, 1800), (2200, 2400)],
       ("visnir", "Clay"): [(1350, 1450), (1850, 1950), (2150, 2400)],
       ("visnir", "pH"): [(2300, 2400)],
       ("mir", "SOC"): [(2800, 3000), (1500, 1750)], ("mir", "Clay"): [(3600, 3700), (900, 1100)],
       ("mir", "pH"): [(2450, 2550), (1750, 1850)]}
PROP = {"SOC_target": "SOC", "pH_target": "pH", "Clay_target": "Clay", "oc": "SOC", "ph.h2o": "pH", "clay.tot": "Clay"}
MIR = ("H.138", "NRW.115", "NRW.42", "NRW.62", "O.32")
expl = []  # (domain, prop, model, starts, imp)
for _, r in a.iterrows():
    dom = "mir" if r.dataset in MIR else "visnir"
    for c, n in zip(r.imp_cat_reps, r.imp_cnn_reps):
        expl += [(dom, PROP[r.target], "CatBoost", r.region_start, c), (dom, PROP[r.target], "1D-CNN", r.region_start, n)]
for _, r in o.iterrows():
    expl += [(r.spectra, PROP[r.property], "CatBoost", r.region_start, r.imp_cat),
             (r.spectra, PROP[r.property], "1D-CNN", r.region_start, r.imp_cnn)]
freq = {}
for dom, p, m, st, imp in expl:
    top = set(np.asarray(st)[np.argsort(-np.asarray(imp))[:3]])
    for s in st:
        k = (dom, p, m, s); n, t = freq.get(k, (0, 0)); freq[k] = (n + 1, t + (s in top))
F = pd.DataFrame([(*k, t / n, n) for k, (n, t) in freq.items()], columns=["dom", "prop", "model", "start", "freq", "n"])
F = F[F.n >= 20]

fig = plt.figure(figsize=(7.2, 8.6))
gs = fig.add_gridspec(4, 2, height_ratios=[1.15, 1, 1, 1], hspace=0.55, wspace=0.22)
for j, src in enumerate(["LimeSoDa", "OSSL"]):
    ax = fig.add_subplot(gs[0, j])
    for i, p in enumerate(["SOC", "Clay", "pH"]):
        for k, (m, c, mk) in enumerate([("CatBoost", CAT, "o"), ("1D-CNN", CNN, "s")]):
            v = pa[(pa.source == src) & (pa.target == p) & (pa.model == m)].E.dropna().values
            x = i + (k - 0.5) * 0.36
            ax.boxplot(v, positions=[x], widths=0.28, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="white", edgecolor=c, lw=1.1), medianprops=dict(color=c, lw=2),
                       whiskerprops=dict(color=c, lw=0.9), capprops=dict(color=c, lw=0.9))
            ax.scatter(x + np.random.default_rng(i * 2 + k).uniform(-0.07, 0.07, len(v)), v, s=10, marker=mk,
                       facecolor=c, edgecolor="white", lw=0.4, alpha=0.85, zorder=3)
    ax.axhline(1, color="#555555", lw=0.8, ls="--")
    ax.text(2.42, 0.62, "E = 1: no\nenrichment", fontsize=7, va="center", ha="left", color="#555555")
    ax.set_yscale("log"); ax.set_ylim(0.09, 8)
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.125", "0.25", "0.5", "1", "2", "4", "8"])
    ax.set_xticks(range(3)); ax.set_xticklabels(["SOC", "Clay", "pH"]); ax.set_xlim(-0.5, 3.1)
    ax.set_title(f"({'ab'[j]}) {src}", loc="left", fontsize=9.5, fontweight="bold")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    if j == 0: ax.set_ylabel("Enrichment E (log scale;\nhigher = more importance in\nabsorption regions)", fontsize=8)
letters = iter("cdefgh")
for i, p in enumerate(["SOC", "Clay", "pH"]):
    for j, (dom, unit, xl) in enumerate([("visnir", "nm", (300, 2500)), ("mir", "cm$^{-1}$", (4000, 500))]):
        ax = fig.add_subplot(gs[i + 1, j])
        for lo, hi in WIN[(dom, p)]:
            ax.axvspan(lo, hi, color="#e8e8e8", lw=0, zorder=0)
        for m, c, mk, ls in [("CatBoost", CAT, "o", "-"), ("1D-CNN", CNN, "s", "--")]:
            d = F[(F.dom == dom) & (F.prop == p) & (F.model == m)].sort_values("start")
            ax.plot(d.start + 50, d.freq, color=c, lw=1.6, ls=ls, marker=mk, ms=3, markeredgewidth=0)
        ax.set_xlim(*xl); ax.set_ylim(0, 0.85); ax.set_yticks([0, 0.4, 0.8])
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        lab = {"visnir": "vis-NIR", "mir": "MIR"}[dom]
        ax.set_title(f"({next(letters)}) {p}, {lab}" + (" (indirect)" if p == "pH" else ""), loc="left", fontsize=9, fontweight="bold")
        if i == 2: ax.set_xlabel(f"Region centre ({unit})")
        if j == 0: ax.set_ylabel("Share of explanations\nwith region in top 3", fontsize=8)
handles = [Line2D([], [], color=CAT, marker="o", lw=1.6, label="CatBoost"),
           Line2D([], [], color=CNN, marker="s", ls="--", lw=1.6, label="1D-CNN"),
           Patch(facecolor="#e8e8e8", label="Reference absorption windows (Table 2)")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.005))
fig.subplots_adjust(top=0.97, bottom=0.08, left=0.14, right=0.98)
fig.savefig(f"{OUT}/fig5_alignment.png", dpi=600); plt.close(fig)


# ======================= Figure S1: illustrative profiles (SSP.460, clay)
d = json.load(open(os.path.join(D.RES, "figure4_profiles.json")))
rs = np.array(d["region_start"]); c = np.array(d["cat"]); n = np.array(d["cnn"]); c = c / c.sum(); n = n / n.sum()
fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.3]))
for a_ in ax:
    for lo, hi in [(1350, 1450), (1850, 1950), (2150, 2400)]:
        a_.axvspan(lo, hi, color="#e8e8e8", lw=0, zorder=0)
    grid(a_)
ax[0].plot(d["wl"], d["mean_spec"], color="#333333", lw=1.4); ax[0].set_ylabel("Mean reflectance (%)")
w = 38
ax[1].bar(rs + 50 - w / 2, c, width=w, color=CAT, label="CatBoost")
ax[1].bar(rs + 50 + w / 2, n, width=w, color=CNN, hatch="///", edgecolor="white", lw=0, label="1D-CNN")
ax[1].set_ylabel("Share of total importance\n(higher = more important)"); ax[1].set_xlabel("Wavelength (nm)")
h, l = ax[1].get_legend_handles_labels(); h.append(Patch(facecolor="#e8e8e8", label="Clay reference windows (Table 2)"))
ax[1].legend(handles=h, frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/figS1_profile.png", dpi=600); plt.close(fig)
print("Figures written to", OUT)
