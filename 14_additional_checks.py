"""Step 14 - Additional checks on accuracy, the zero-exclusion null and enrichment.

Uses only the stored results of steps 7-9 and 15 (no model fitting; runs in seconds):
  A. null value of band-level stability after excluding jointly unused bands (Section 3.2)
  B. agreement and seed consistency versus accuracy (Section 3.4)
  C. enrichment at dataset and library-property level, by property and domain (Section 3.5)
  D. enrichment against circularly shifted reference windows (Section 3.5)
  E. enrichment versus accuracy in LimeSoDa and the OSSL (Section 3.5)
  F. stability between halves without common samples (Sections 3.2 and S3; needs step 15)

Output: results/additional_checks.txt
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr, t, wilcoxon

os.chdir(os.path.dirname(os.path.abspath(__file__)))

MIR_DATASETS = {"H.138", "NRW.115", "NRW.42", "NRW.62", "O.32"}
WINDOWS = {  # Table 2
    ("visnir", "SOC"): [(400, 1000), (1650, 1800), (2200, 2400)],
    ("visnir", "Clay"): [(1350, 1450), (1850, 1950), (2150, 2400)],
    ("visnir", "pH"): [(2300, 2400)],
    ("mir", "SOC"): [(2800, 3000), (1500, 1750)],
    ("mir", "Clay"): [(3600, 3700), (900, 1100)],
    ("mir", "pH"): [(2450, 2550), (1750, 1850)],
}
PROP = {"SOC_target": "SOC", "pH_target": "pH", "Clay_target": "Clay",
        "oc": "SOC", "ph.h2o": "pH", "clay.tot": "Clay"}
WIDTH = 100
lines = []


def say(text=""):
    lines.append(text)
    print(text)


def read(pattern):
    out = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as fh:
            out.extend(json.loads(line) for line in fh if line.strip())
    return out


def rho(a, b):
    r, p = spearmanr(a, b)
    return f"rho={r:.2f} p={p:.2g} n={len(a)}"


def partial_rho(a, b, covariates):
    """Spearman correlation of a and b after removing the ranks of the covariates."""
    C = np.column_stack([np.ones(len(a))] + [rankdata(c) for c in covariates])

    def residual(v):
        v = rankdata(v)
        return v - C @ np.linalg.lstsq(C, v, rcond=None)[0]

    r = np.corrcoef(residual(a), residual(b))[0, 1]
    df = len(a) - 2 - len(covariates)
    return f"partial rho={r:.2f} p={2 * t.sf(abs(r) * np.sqrt(df / (1 - r ** 2)), df):.2g}"


def signed_rank(d):
    d = np.asarray(d, dtype=float)
    w = wilcoxon(d)
    r = norm.isf(w.pvalue / 2) / np.sqrt(len(d))
    return f"n={len(d)} median={np.median(d):.3f} V={w.statistic:.0f} p={w.pvalue:.2g} r={r:.2f}"


stability = pd.DataFrame(read("results/repeated_stability_raw_shard*.jsonl"))
agreement = read("results/repeated_agreement_raw_shard*.jsonl")
ossl = read("results/ossl_validation_shard*.jsonl")

# ---- A. null of the zero-exclusion measure
say("=== A. Band-level stability without jointly unused bands: null for unrelated folds")
tasks = stability.groupby(["dataset", "target"]).agg(
    zero=("zero_frac", "mean"), bands=("n_features", "first"),
    nonzero=("raw_stability_nonzero", "mean"), r2=("r2_cat", "mean"),
    r2n=("r2_cnn", "mean")).reset_index()
rng = np.random.default_rng(0)


def null_value(p, zero, n_sim=50):
    out = []
    for _ in range(n_sim):
        a = rng.lognormal(0, 1.5, p) * (rng.random(p) > zero)
        b = rng.lognormal(0, 1.5, p) * (rng.random(p) > zero)
        keep = (a > 0) | (b > 0)
        out.append(spearmanr(a[keep], b[keep])[0])
    return np.mean(out)


null = np.array([null_value(int(p), z) for p, z in zip(tasks.bands, tasks.zero)])
say(f"observed mean={tasks.nonzero.mean():.2f} median={tasks.nonzero.median():.2f} | "
    f"null mean={null.mean():.2f} median={np.median(null):.2f} | "
    f"observed > null in {(tasks.nonzero.values > null).sum()} of {len(tasks)} tasks")

# ---- B. agreement and seed consistency versus accuracy
say("\n=== B. Agreement and seed consistency versus accuracy (LimeSoDa)")
agr = pd.DataFrame([dict(dataset=r["dataset"], target=r["target"], A=np.mean(r["cross_reps"]),
                         c_cat=np.mean(r["cat_seed_pairs"]), c_cnn=np.mean(r["cnn_seed_pairs"]))
                    for r in agreement])
m = tasks.merge(agr, on=["dataset", "target"])
m["low"] = m[["r2", "r2n"]].min(axis=1)
by_dataset = m.groupby("dataset")[["A", "low"]].mean()
say(f"A vs lower R2: {rho(m.A, m.low)} | dataset level: {rho(by_dataset.A, by_dataset.low)}")
say(f"1D-CNN seed consistency vs R2: {rho(m.c_cnn, m.r2n)} | CatBoost: {rho(m.c_cat, m.r2)}")
both = m[m.low >= 0.5]
say(f"both R2 >= 0.5: {len(both)} tasks, medians A={both.A.median():.2f} "
    f"CatBoost seed={both.c_cat.median():.2f} 1D-CNN seed={both.c_cnn.median():.2f}")


# ---- C, D. enrichment
def reference_mask(starts, domain, prop):
    w = WINDOWS[(domain, prop)]
    if prop == "pH":
        w = w + WINDOWS[(domain, "SOC")] + WINDOWS[(domain, "Clay")]
    return np.array([any(s < hi and s + WIDTH > lo for lo, hi in w) for s in starts])


def mean_enrichment(vectors, mask):
    return np.mean([(np.asarray(v)[mask].sum() / np.sum(v)) / mask.mean() for v in vectors])


rows = []


def add(source, unit, prop, domain, model, starts, vectors, r2, n):
    mask = reference_mask(starts, domain, prop)
    e = mean_enrichment(vectors, mask)
    shifted = np.array([mean_enrichment(vectors, np.roll(mask, k)) for k in range(1, len(mask))])
    rows.append(dict(source=source, unit=unit, prop=prop, domain=domain, model=model, E=e,
                     above=np.mean(shifted < e), r2=r2, n=n))


r2 = tasks.set_index(["dataset", "target"])
n_task = stability.groupby(["dataset", "target"]).n_samples.first()
for r in agreement:
    key = (r["dataset"], r["target"])
    domain = "mir" if r["dataset"] in MIR_DATASETS else "visnir"
    for model, field, col in (("CatBoost", "imp_cat_reps", "r2"), ("1D-CNN", "imp_cnn_reps", "r2n")):
        add("LimeSoDa", r["dataset"], PROP[r["target"]], domain, model, r["region_start"],
            r[field], r2.loc[key, col], n_task[key])
for r in ossl:
    unit = f"{r['spectra']}|{r['library']}|{r['property']}"
    for model, field, col in (("CatBoost", "imp_cat", "r2_cat"), ("1D-CNN", "imp_cnn", "r2_cnn")):
        add("OSSL", unit, PROP[r["property"]], r["spectra"], model, r["region_start"],
            [r[field]], r[col], r["n"])
e = pd.DataFrame(rows)

say("\n=== C. Enrichment E: dataset (LimeSoDa) or library-property (OSSL) means, test of E - 1")
for source, g in e.groupby("source"):
    means = g.groupby("unit").E.mean()
    say(f"{source}: median E={means.median():.2f} | {signed_rank(means - 1)}")
say(e.groupby(["domain", "prop", "source", "model"]).E.median().round(2).to_string())
wide = e.pivot_table(index=["source", "unit", "prop", "domain", "n"], columns="model",
                     values="E").reset_index()
for domain, g in wide.groupby("domain"):
    say(f"CatBoost - 1D-CNN, {domain}: {signed_rank(g['CatBoost'] - g['1D-CNN'])}")

say("\n=== D. Share of circularly shifted reference windows with a lower E")
for source, g in e.groupby("source"):
    say(f"{source}: median={g.above.median():.2f} | unit means - 0.5: "
        f"{signed_rank(g.groupby('unit').above.mean() - 0.5)}")

say("\n=== E. Enrichment versus R2")
for (source, model), g in e.groupby(["source", "model"]):
    text = f"{source} {model}: {rho(g.E, g.r2)}"
    if source == "OSSL":
        u = g.groupby("unit")[["E", "r2"]].mean()
        text += (f" | adjusted for samples and domain: "
                 f"{partial_rho(g.E, g.r2, [g.n, (g.domain == 'mir').astype(int)])}"
                 f" | library-property means: {rho(u.E, u.r2)}")
    say(text)

halves = read("results/disjoint_halves_shard*.jsonl")
if halves:
    say("\n=== F. Halves without common samples versus sets that overlap as folds do")
    h = pd.DataFrame(halves)
    h = h[h.split == 0]
    for w in ("band", "50", "100", "200"):
        d, o = h[f"disjoint_{w}"], h[f"overlap_{w}"]
        say(f"{w}: halves median={d.median():.2f} ({d.quantile(.25):.2f}-{d.quantile(.75):.2f}) "
            f">=0.7 in {(d >= 0.7).sum()} | overlapping {o.median():.2f} "
            f"({o.quantile(.25):.2f}-{o.quantile(.75):.2f}) >=0.7 in {(o >= 0.7).sum()} | {signed_rank(d - o)}")
    say(f"100-unit regions above bands in {(h.disjoint_100 > h.disjoint_band).sum()} tasks | "
        f"halves vs size: {rho(h.disjoint_100, h.n_half)}")

with open("results/additional_checks.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
