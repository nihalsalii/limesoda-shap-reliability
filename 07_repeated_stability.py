"""Revision step 7 - Step 1 repeated over random partitions, model seeds and pre-treatments.

For each task and repetition, the spectra are pre-treated (raw, SNV or Savitzky-Golay
first derivative), split by ten-fold cross-validation and modelled exactly as in
step 1: CatBoost explained with TreeSHAP on every fold (band- and region-level
stability, random-grouping baseline) and out-of-fold R2 of CatBoost and the 1D-CNN.
Repetition 0 uses the fixed LimeSoDa folds and seed 42, so with ``raw`` it
reproduces step 1; repetitions 1, 2, ... use a new random partition and new model
seeds (CatBoost and 1D-CNN seed 42 + repetition).

The fold-averaged band importance profile of every repetition is also stored, for
the comparison with known absorption features.

Usage: python 07_repeated_stability.py PREP N_REPS [shard] [n_shards]
Output: results/repeated_stability_<PREP>_shard<k>.jsonl (one line per task and repetition)
        results/profiles_<PREP>/<dataset>__<target>__rep<r>.npy (CatBoost band profile)
"""
import os
import sys
import time
import warnings

import numpy as np
import shap
import torch
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from common import (aggregate, append_jsonl, cnn_predict_fn, completed_keys, load_task,
                    mean_pairwise_spearman, model_seed, preprocess, region_ids,
                    repetition_folds, spectral_tasks, train_cnn)

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

PREP = sys.argv[1]
N_REPS = int(sys.argv[2])
SHARD = int(sys.argv[3]) if len(sys.argv) > 3 else 0
N_SHARDS = int(sys.argv[4]) if len(sys.argv) > 4 else 1
OUT = f"results/repeated_stability_{PREP}_shard{SHARD}.jsonl"
PATTERN = f"results/repeated_stability_{PREP}_shard*.jsonl"
PROFILES = f"results/profiles_{PREP}"
WIDTHS = [10, 20, 50, 100, 200]
N_RANDOM = 20
os.makedirs(PROFILES, exist_ok=True)

done = completed_keys(PATTERN, ["dataset", "target", "rep"])
ONLY = os.environ.get("ONLY_DATASET")  # optional, for quick tests
# repetition-major order: all tasks of repetition 0 first, then repetition 1, ...
# so an interrupted run still covers every task with the repetitions finished so far,
# and the number of repetitions can be raised later by rerunning with a larger N_REPS
jobs = [(name, target, rep) for rep in range(N_REPS) for name, target in spectral_tasks()
        if ONLY is None or name == ONLY]
t0 = time.time()
for k, (name, target, rep) in enumerate(jobs):
    if k % N_SHARDS != SHARD or (name, target, rep) in done:
        continue
    X0, y, folds0, positions = load_task(name, target)
    X = preprocess(X0, positions, PREP)
    folds = repetition_folds(folds0, rep)
    seed = model_seed(rep)
    importances, pred_cat, pred_cnn = [], np.zeros(len(y)), np.zeros(len(y))
    for fold in np.unique(folds):
        tr, te = folds != fold, folds == fold
        cat = CatBoostRegressor(verbose=0, random_state=seed, iterations=200, thread_count=1,
                                allow_writing_files=False)
        cat.fit(X[tr], y[tr])
        pred_cat[te] = cat.predict(X[te])
        importances.append(np.abs(shap.TreeExplainer(cat).shap_values(X[tr])).mean(0))
        scaler = StandardScaler().fit(X[tr])
        cnn = train_cnn(scaler.transform(X[tr]).astype(np.float32), y[tr], seed=seed)
        pred_cnn[te] = cnn_predict_fn(cnn)(scaler.transform(X[te]).astype(np.float32))

    rec = dict(dataset=name, target=target, prep=PREP, rep=rep, seed=seed,
               n_features=X.shape[1], n_samples=len(y), ratio=len(y) / X.shape[1],
               unit="nm" if positions.max() < 3000 else "cm-1",
               r2_cat=r2_score(y, pred_cat), r2_cnn=r2_score(y, pred_cnn),
               zero_frac=float(np.mean([np.mean(i == 0) for i in importances])),
               raw_stability=mean_pairwise_spearman(importances))
    pairs = []
    for a in range(len(importances)):
        for b in range(a + 1, len(importances)):
            keep = (importances[a] > 0) | (importances[b] > 0)
            pairs.append(spearmanr(importances[a][keep], importances[b][keep])[0])
    rec["raw_stability_nonzero"] = float(np.nanmean(pairs))

    rng = np.random.default_rng(42 + rep)
    for w in WIDTHS:
        gid = region_ids(positions, w)
        rec[f"n_regions_{w}"] = int(gid.max() + 1)
        rec[f"stab_{w}"] = mean_pairwise_spearman([aggregate(i, gid) for i in importances])
        rand = []
        for _ in range(N_RANDOM):
            g = rng.permutation(gid)
            rand.append(mean_pairwise_spearman([aggregate(i, g) for i in importances]))
        rec[f"null_{w}"] = float(np.mean(rand))
        rec[f"null_{w}_sd"] = float(np.std(rand))

    np.save(f"{PROFILES}/{name}__{target}__rep{rep}.npy",
            np.mean(importances, axis=0).astype(np.float32))
    append_jsonl(OUT, rec)
    print(f"{PREP} {name}/{target[:-7]} rep {rep}: R2 CatBoost={rec['r2_cat']:.2f} "
          f"1D-CNN={rec['r2_cnn']:.2f} | band={rec['raw_stability']:.2f} "
          f"region100={rec['stab_100']:.2f} random100={rec['null_100']:.2f} "
          f"[{(time.time() - t0) / 60:.0f} min]", flush=True)
print(f"Step 7 ({PREP}, shard {SHARD}) finished.")
