"""Loaders for the revision analyses (steps 12 and 13).

All functions read only the files in results/ that steps 06-11 write, so the statistics
and figures of the revised manuscript can be recomputed without rerunning the models.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
WIDTHS = [10, 20, 50, 100, 200]
MIR_DATASETS = ("H.138", "NRW.115", "NRW.42", "NRW.62", "O.32")
PROP = {"SOC_target": "SOC", "pH_target": "pH", "Clay_target": "Clay",
        "oc": "SOC", "ph.h2o": "pH", "clay.tot": "Clay"}


def read_jsonl(pattern):
    files = sorted(glob.glob(os.path.join(RES, pattern)))
    if not files:
        raise FileNotFoundError(f"no files match results/{pattern}")
    return pd.DataFrame([json.loads(l) for f in files for l in open(f) if l.strip()])


def stability(prep="raw"):
    """One row per task and repetition (step 7)."""
    r = read_jsonl(f"repeated_stability_{prep}_shard*.jsonl")
    r = r.drop_duplicates(["dataset", "target", "rep"], keep="last")
    r["prop"] = r.target.str.replace("_target", "", regex=False)
    r["dom"] = np.where(r.unit == "nm", "vis-NIR", "MIR")
    for w in WIDTHS:
        r[f"gain_{w}"] = r[f"stab_{w}"] - r[f"null_{w}"]
    return r


def task_means(r):
    """Mean over repetitions for each task, with log-transformed data dimensions."""
    keys = ["dataset", "target", "prop", "dom", "n_features", "n_samples", "ratio"]
    num = [c for c in r.columns if c.startswith(("r2_", "stab_", "null_", "gain_"))] + \
          ["zero_frac", "raw_stability", "raw_stability_nonzero"]
    t = r.groupby(keys)[num].mean().reset_index()
    t["lratio"] = np.log10(t.ratio)
    t["lp"] = np.log10(t.n_features)
    t["ln"] = np.log10(t.n_samples)
    return t


def agreement(prep="raw"):
    """Agreement between model families and seed consistency (step 8), with the noise
    ceilings of the original analysis (step 2)."""
    a = read_jsonl(f"repeated_agreement_{prep}_shard*.jsonl")
    a = a.drop_duplicates(["dataset", "target"], keep="last")
    a["cross"] = a.cross_reps.apply(np.mean)
    a["cross_first2"] = a.cross_reps.apply(lambda v: np.mean(v[:2]))
    if prep == "raw":
        a["cross_sd"] = a.cross_reps.apply(lambda v: np.std(v, ddof=1))
        a["cat_seed"] = a.cat_seed_pairs.apply(np.mean)
        a["cnn_seed"] = a.cnn_seed_pairs.apply(np.mean)
        cm = read_jsonl("crossmodel_results.jsonl")[["dataset", "target", "ceiling_cat", "ceiling_cnn"]]
        a = a.merge(cm, on=["dataset", "target"], how="left")
    a["dom"] = np.where(a.dataset.isin(MIR_DATASETS), "MIR", "vis-NIR")
    a["prop"] = a.target.map(PROP)
    return a


def ossl():
    """Nested OSSL subsamples (step 9)."""
    o = read_jsonl("ossl_validation_shard*.jsonl")
    o["cross2"] = (o.cross_agreement + o.cross_agreement_seed7) / 2
    o["grp"] = o.library + "_" + o.property
    o["ln"] = np.log10(o.n)
    for w in WIDTHS:
        o[f"gain_{w}"] = o[f"stab_{w}"] - o[f"null_{w}"]
    return o


def alignment():
    """Enrichment E per task and model (mean over repetitions; step 10)."""
    c = pd.read_csv(os.path.join(RES, "physical_alignment.csv"))
    keys = ["source", "dataset", "target", "domain", "model"]
    return c.groupby(keys)[["E", "share_ref_regions", "share_ref_importance"]].mean().reset_index()


def tabpfn():
    """TabPFN accuracy (42 tasks) and explanation agreement (15 tasks; step 11)."""
    acc = read_jsonl("tabpfn_accuracy_shard*.jsonl").drop_duplicates(["dataset", "target"], keep="last")
    shp = read_jsonl("tabpfn_shap_shard*.jsonl").drop_duplicates(["dataset", "target"], keep="last")
    return acc, shp
