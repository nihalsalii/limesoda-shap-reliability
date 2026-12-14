"""Step 1 - Within-model SHAP stability, aggregation, random-grouping baseline and accuracy.

For every task and each of the ten fixed LimeSoDa folds, CatBoost is fitted on the
training part and explained with exact TreeSHAP. Stability is the mean pairwise
Spearman correlation of importance vectors across folds, computed for single bands
and for contiguous regions of 10-200 units, and compared with random band groups
of identical sizes. Out-of-fold R2 is computed for CatBoost and the 1D-CNN.

Output: results/stability_results.jsonl (one line per task)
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
from common import (aggregate, append_jsonl, cnn_predict_fn, completed_tasks, load_task,
                    mean_pairwise_spearman, region_ids, spectral_tasks, train_cnn)

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/stability_results.jsonl"
WIDTHS = [10, 20, 50, 100, 200]
N_RANDOM = 20  # random group assignments per task and width

done = completed_tasks(OUT)
t0 = time.time()
for name, target in spectral_tasks():
    if (name, target) in done:
        continue
    X, y, folds, positions = load_task(name, target)
    importances, pred_cat, pred_cnn = [], np.zeros(len(y)), np.zeros(len(y))
    for fold in np.unique(folds):
        tr, te = folds != fold, folds == fold
        cat = CatBoostRegressor(verbose=0, random_state=42, iterations=200, thread_count=1)
        cat.fit(X[tr], y[tr])
        pred_cat[te] = cat.predict(X[te])
        importances.append(np.abs(shap.TreeExplainer(cat).shap_values(X[tr])).mean(0))
        scaler = StandardScaler().fit(X[tr])
        cnn = train_cnn(scaler.transform(X[tr]).astype(np.float32), y[tr], seed=42)
        pred_cnn[te] = cnn_predict_fn(cnn)(scaler.transform(X[te]).astype(np.float32))

    rec = dict(dataset=name, target=target, n_features=X.shape[1], n_samples=len(y),
               ratio=len(y) / X.shape[1], unit="nm" if positions.max() < 3000 else "cm-1",
               r2_cat=r2_score(y, pred_cat), r2_cnn=r2_score(y, pred_cnn),
               zero_frac=float(np.mean([np.mean(i == 0) for i in importances])),
               raw_stability=mean_pairwise_spearman(importances))

    # band-level stability excluding bands with zero importance in both folds of a pair
    pairs = []
    for a in range(len(importances)):
        for b in range(a + 1, len(importances)):
            keep = (importances[a] > 0) | (importances[b] > 0)
            pairs.append(spearmanr(importances[a][keep], importances[b][keep])[0])
    rec["raw_stability_nonzero"] = float(np.nanmean(pairs))

    rng = np.random.default_rng(42)
    for w in WIDTHS:
        gid = region_ids(positions, w)
        rec[f"n_regions_{w}"] = int(gid.max() + 1)
        rec[f"stab_{w}"] = mean_pairwise_spearman([aggregate(i, gid) for i in importances])
        # same group sizes, bands assigned irrespective of spectral position
        rand = []
        for _ in range(N_RANDOM):
            g = rng.permutation(gid)
            rand.append(mean_pairwise_spearman([aggregate(i, g) for i in importances]))
        rec[f"null_{w}"] = float(np.mean(rand))
        rec[f"null_{w}_sd"] = float(np.std(rand))

    append_jsonl(OUT, rec)
    print(f"{name}/{target[:-7]}: R2 CatBoost={rec['r2_cat']:.2f} 1D-CNN={rec['r2_cnn']:.2f} | "
          f"band={rec['raw_stability']:.2f} region100={rec['stab_100']:.2f} "
          f"random100={rec['null_100']:.2f} [{(time.time() - t0) / 60:.0f} min]", flush=True)
print("Step 1 finished.")
