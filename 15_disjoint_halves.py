"""Step 15 - Does the overlap between training folds inflate stability? (Supporting Information, Section S3)

Any two training sets of a ten-fold cross-validation share 8/9 of their samples. For every
LimeSoDa task, the samples are split at random into two halves without common samples (A, B).
A third set C has the size of A and shares 8/9 of its samples with A, like two folds.
CatBoost (settings and seed of step 7) is fitted to A, B and C on raw spectra and explained with
TreeSHAP on its own training samples. The Spearman correlation of the importances is compared
between A-B (no common samples) and A-C (8/9 common samples) at equal sample size.

Usage: python 15_disjoint_halves.py [n_splits] [shard] [n_shards]
Output: results/disjoint_halves_shard<k>.jsonl (one line per task and split)
"""
import sys
import time

import numpy as np
import shap
from catboost import CatBoostRegressor
from scipy.stats import spearmanr

from common import aggregate, append_jsonl, completed_keys, load_task, region_ids, spectral_tasks

N_SPLITS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
SHARD = int(sys.argv[2]) if len(sys.argv) > 2 else 0
N_SHARDS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
OUT = f"results/disjoint_halves_shard{SHARD}.jsonl"
WIDTHS = [50, 100, 200]


def importance(X, y):
    model = CatBoostRegressor(verbose=0, random_state=42, iterations=200, thread_count=1,
                              allow_writing_files=False).fit(X, y)
    return np.abs(shap.TreeExplainer(model).shap_values(X)).mean(0)


done = completed_keys("results/disjoint_halves_shard*.jsonl", ["dataset", "target", "split"])
jobs = [(name, target, s) for s in range(N_SPLITS) for name, target in spectral_tasks()]
t0 = time.time()
for k, (name, target, split) in enumerate(jobs):
    if k % N_SHARDS != SHARD or (name, target, split) in done:
        continue
    X, y, _, positions = load_task(name, target)
    order = np.random.default_rng(2000 + split).permutation(len(y))
    half = len(y) // 2
    A, B = order[:half], order[half:2 * half]
    n_new = max(1, round(half / 9))
    C = np.concatenate([A[n_new:], B[:n_new]])
    imp = {s: importance(X[idx], y[idx]) for s, idx in (("A", A), ("B", B), ("C", C))}
    rec = dict(dataset=name, target=target, split=split, n_half=half)
    for label, (p, q) in (("disjoint", "AB"), ("overlap", "AC")):
        rec[f"{label}_band"] = float(spearmanr(imp[p], imp[q])[0])
        for w in WIDTHS:
            gid = region_ids(positions, w)
            rec[f"{label}_{w}"] = float(spearmanr(aggregate(imp[p], gid), aggregate(imp[q], gid))[0])
    append_jsonl(OUT, rec)
    print(f"{name}/{target[:-7]} split {split}: 100 units disjoint={rec['disjoint_100']:.2f} "
          f"overlap={rec['overlap_100']:.2f} [{(time.time() - t0) / 60:.1f} min]", flush=True)
print(f"Step 15 (shard {SHARD}) finished.")
