"""Step 4 - Merge results and compute all statistics reported in the manuscript.

Output: results/merged_results.csv and a printed summary.
"""
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, spearmanr, wilcoxon

os.chdir(os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

stab = pd.read_json("results/stability_results.jsonl", lines=True)
cross = pd.read_json("results/crossmodel_results.jsonl", lines=True).drop(columns=["n_regions"])
m = stab.merge(cross, on=["dataset", "target"])
m["log_ratio"] = np.log10(m.ratio)
m["tgt"] = m.target.str.replace("_target", "")
m["mir"] = (m.unit == "cm-1").astype(int)
WIDTHS = [10, 20, 50, 100, 200]


def min_width(row, threshold):
    for w in WIDTHS:
        if row[f"stab_{w}"] >= threshold:
            return w
    return np.nan


m["wmin_0_7"] = m.apply(min_width, axis=1, threshold=0.7)
m["wmin_0_8"] = m.apply(min_width, axis=1, threshold=0.8)
m.to_csv("results/merged_results.csv", index=False)


def pr(x, y, d=m):
    r, p = pearsonr(d[x], d[y])
    return f"r = {r:.2f}, p = {p:.2g}"


print(f"Tasks: {len(m)} from {m.dataset.nunique()} datasets "
      f"({(m.unit == 'nm').sum()} vis-NIR/NIR, {(m.unit == 'cm-1').sum()} MIR)")

print("\nPredictive accuracy (out-of-fold R2)")
for c in ["r2_cat", "r2_cnn"]:
    print(f"  {c}: median {m[c].median():.2f}, range {m[c].min():.2f} to {m[c].max():.2f}")
print(f"  tasks with |dR2| < 0.10: {((m.r2_cat - m.r2_cnn).abs() < 0.1).sum()}")

print("\nStability and random-grouping baseline")
print(f"  single bands: {m.raw_stability.mean():.2f} (excluding shared zeros: {m.raw_stability_nonzero.mean():.2f}); "
      f"zero-importance share {m.zero_frac.mean():.2f}")
for w in WIDTHS:
    diff = m[f"stab_{w}"] - m[f"null_{w}"]
    print(f"  {w:>3} units: contiguous {m[f'stab_{w}'].mean():.2f}, random {m[f'null_{w}'].mean():.2f}, "
          f"difference {diff.mean():.2f}, contiguous higher in {(diff > 0).sum()}/42, "
          f"Wilcoxon p = {wilcoxon(diff).pvalue:.1e}")

print("\nData geometry and accuracy")
print("  band stability vs log ratio:", pr("log_ratio", "raw_stability"))
print("  region (50) stability vs log ratio:", pr("log_ratio", "stab_50"))
print("  band stability vs R2:", pr("r2_cat", "raw_stability"))
ds = m.groupby("dataset").agg(log_ratio=("log_ratio", "first"), raw=("raw_stability", "mean"),
                              r2=("r2_cat", "mean"))
print(f"  dataset level (n = {len(ds)}): geometry {pr('log_ratio', 'raw', ds)}; accuracy {pr('r2', 'raw', ds)}")
for formula in ["raw_stability ~ log_ratio", "raw_stability ~ log_ratio + mir",
                "raw_stability ~ r2_cat", "raw_stability ~ log_ratio + r2_cat"]:
    fit = smf.mixedlm(formula, m, groups=m.dataset).fit(reml=True)
    terms = [k for k in fit.params.index if k not in ("Intercept", "Group Var")]
    print(f"  mixed model {formula}: " + ", ".join(f"{k} = {fit.params[k]:.3f} (p = {fit.pvalues[k]:.2g})" for k in terms))
for unit, g in m.groupby("unit"):
    print(f"  within {unit}: {pr('log_ratio', 'raw_stability', g)}")
ratio = m.groupby("dataset").ratio.first().sort_values()
trimmed = m[~m.dataset.isin([ratio.index[0], ratio.index[-1]])]
print("  without the datasets at both ends of the ratio range:", pr("log_ratio", "raw_stability", trimmed))

print("\nMinimum reliable aggregation width")
print("  rho >= 0.7:", m.wmin_0_7.value_counts(dropna=False).sort_index().to_dict())
print("  rho >= 0.8:", m.wmin_0_8.value_counts(dropna=False).sort_index().to_dict())
print("  vs log ratio:", spearmanr(m.wmin_0_7.fillna(400), m.log_ratio))

print("\nCross-model agreement (100-unit regions)")
for c in ["cross_agreement", "ceiling_cat", "ceiling_cnn", "cnn_seed_consistency", "cnn_seed7_vs_cat"]:
    print(f"  {c}: mean {m[c].mean():.2f}, median {m[c].median():.2f}, range {m[c].min():.2f} to {m[c].max():.2f}")
print(f"  agreement below both noise ceilings: {(m.cross_agreement < m[['ceiling_cat', 'ceiling_cnn']].min(1)).sum()}/42")
print(f"  agreement below CNN seed consistency: {(m.cross_agreement < m.cnn_seed_consistency).sum()}/42, "
      f"Wilcoxon p = {wilcoxon(m.cnn_seed_consistency - m.cross_agreement).pvalue:.1e}")
print(f"  top-5 overlap: {m.top5_overlap_fold1.mean():.1f} (chance {(25 / m.n_regions_100).mean():.1f})")
print("  agreement vs mean R2:", pearsonr((m.r2_cat + m.r2_cnn) / 2, m.cross_agreement))

print("\nTable 1 (means by target)")
cols = ["r2_cat", "r2_cnn", "raw_stability", "stab_50", "stab_100", "null_100", "cross_agreement"]
table = m.groupby("tgt")[cols].mean()
table.loc["All"] = m[cols].mean()
print(table.round(2).to_string())
