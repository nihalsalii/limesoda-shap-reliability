"""Revision step 10 - Physical alignment of region importances with known absorption features (RQ4).

Uses the region importances (100-unit regions, shared grouped Kernel SHAP estimator) of
step 8 (LimeSoDa, raw spectra, five repetitions per model) and step 9 (OSSL).
A region is a reference region if it overlaps one of the windows of Table 2.
Enrichment E = (share of importance in reference regions) / (share of regions that are
reference regions); E = 1 means no preferential use of the reference regions.

Output: results/physical_alignment.csv (one row per task, model and repetition)
        results/top_regions.csv (how often each region is among the three most important)
"""
import glob
import json
import os

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))

MIR_DATASETS = {"H.138", "NRW.115", "NRW.42", "NRW.62", "O.32"}
WINDOWS = {  # Table 2: (domain, property) -> list of (low, high)
    ("visnir", "SOC"): [(400, 1000), (1650, 1800), (2200, 2400)],
    ("visnir", "Clay"): [(1350, 1450), (1850, 1950), (2150, 2400)],
    ("visnir", "pH_carbonate"): [(2300, 2400)],
    ("mir", "SOC"): [(2800, 3000), (1500, 1750)],
    ("mir", "Clay"): [(3600, 3700), (900, 1100)],
    ("mir", "pH_carbonate"): [(2450, 2550), (1750, 1850)],
}
PROP = {"SOC_target": "SOC", "pH_target": "pH", "Clay_target": "Clay",
        "oc": "SOC", "ph.h2o": "pH", "clay.tot": "Clay"}
WIDTH = 100


def windows(domain, prop):
    if prop == "pH":  # indirect: carbonates and covariation with SOC and clay
        return (WINDOWS[(domain, "pH_carbonate")] + WINDOWS[(domain, "SOC")]
                + WINDOWS[(domain, "Clay")])
    return WINDOWS[(domain, prop)]


def reference_mask(starts, domain, prop):
    w = windows(domain, prop)
    return np.array([any(s < hi and s + WIDTH > lo for lo, hi in w) for s in starts])


def enrichment(imp, mask):
    imp = np.asarray(imp, dtype=float)
    if mask.sum() == 0 or mask.all() or imp.sum() <= 0:
        return np.nan
    return (imp[mask].sum() / imp.sum()) / mask.mean()


rows, tops = [], []


def add(source, dataset, target, domain, model, rep, starts, imp):
    prop = PROP[target]
    mask = reference_mask(starts, domain, prop)
    imp = np.asarray(imp, dtype=float)
    rows.append(dict(source=source, dataset=dataset, target=prop, domain=domain, model=model,
                     rep=rep, n_regions=len(starts), share_ref_regions=mask.mean(),
                     share_ref_importance=imp[mask].sum() / imp.sum() if imp.sum() > 0 else np.nan,
                     E=enrichment(imp, mask)))
    for g in np.argsort(-imp)[:3]:
        tops.append(dict(source=source, dataset=dataset, target=prop, domain=domain, model=model,
                         rep=rep, region_start=starts[g], is_reference=bool(mask[g])))


for path in sorted(glob.glob("results/repeated_agreement_raw_shard*.jsonl")):
    for r in map(json.loads, open(path, encoding="utf-8")):
        domain = "mir" if r["dataset"] in MIR_DATASETS else "visnir"
        for rep, (c, n) in enumerate(zip(r["imp_cat_reps"], r["imp_cnn_reps"])):
            add("LimeSoDa", r["dataset"], r["target"], domain, "CatBoost", rep, r["region_start"], c)
            add("LimeSoDa", r["dataset"], r["target"], domain, "1D-CNN", rep, r["region_start"], n)

for path in sorted(glob.glob("results/ossl_validation_shard*.jsonl")):
    for r in map(json.loads, open(path, encoding="utf-8")):
        name = f"OSSL.{r['spectra']}.{r['library']}.n{r['n']}"
        add("OSSL", name, r["property"], r["spectra"], "CatBoost", 0, r["region_start"], r["imp_cat"])
        add("OSSL", name, r["property"], r["spectra"], "1D-CNN", 0, r["region_start"], r["imp_cnn"])

pd.DataFrame(rows).to_csv("results/physical_alignment.csv", index=False)
pd.DataFrame(tops).to_csv("results/top_regions.csv", index=False)
print(f"{len(rows)} explanations written to results/physical_alignment.csv")
