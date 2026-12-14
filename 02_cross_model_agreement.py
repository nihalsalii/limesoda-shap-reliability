"""Step 2 - Region-level agreement between CatBoost and the 1D-CNN.

Both models are explained with the same grouped Kernel SHAP estimator on
100-unit spectral regions (20 training samples, 10 k-means background
centroids, 2G + 2048 coalition samples; folds 1-3). Two reference values are
computed in fold 1:
  * estimator noise ceiling: the same fitted model explained twice with
    independent coalition samples;
  * initialisation baseline: agreement between two 1D-CNNs trained with
    different random seeds.

Usage: python 02_cross_model_agreement.py [output] [shard] [n_shards]
Output: results/crossmodel_results.jsonl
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
from sklearn.preprocessing import StandardScaler

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from common import (append_jsonl, cnn_predict_fn, completed_tasks, group_shap, load_task,
                    region_ids, spectral_tasks, train_cnn)

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/crossmodel_results.jsonl"
SHARD = int(sys.argv[2]) if len(sys.argv) > 2 else 0
N_SHARDS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
WIDTH, FOLDS, N_EXPLAIN, N_BACKGROUND = 100, [1, 2, 3], 20, 10


def rho(a, b):
    return float(spearmanr(a, b)[0])


done = completed_tasks(OUT)
t0 = time.time()
for k, (name, target) in enumerate(spectral_tasks()):
    if k % N_SHARDS != SHARD or (name, target) in done:
        continue
    X, y, folds, positions = load_task(name, target)
    gid = region_ids(positions, WIDTH)
    n_groups = int(gid.max()) + 1
    nsamples = 2 * n_groups + 2048
    rec = dict(dataset=name, target=target, width=WIDTH, n_regions=n_groups, nsamples=nsamples)
    cross = []
    for fold in FOLDS:
        tr = folds != fold
        Xtr = StandardScaler().fit_transform(X[tr]).astype(np.float32)
        ytr = y[tr]
        cat = CatBoostRegressor(verbose=0, random_state=42, iterations=200, thread_count=1).fit(Xtr, ytr)
        cnn = train_cnn(Xtr, ytr, seed=42)
        background = shap.kmeans(Xtr, N_BACKGROUND).data.astype(np.float32)
        samples = Xtr[:N_EXPLAIN]
        imp_cat = group_shap(cat.predict, samples, background, gid, nsamples, seed=0)
        imp_cnn = group_shap(cnn_predict_fn(cnn), samples, background, gid, nsamples, seed=0)
        cross.append(rho(imp_cat, imp_cnn))
        if fold == FOLDS[0]:
            rec["ceiling_cat"] = rho(imp_cat, group_shap(cat.predict, samples, background, gid,
                                                         nsamples, seed=10_000))
            rec["ceiling_cnn"] = rho(imp_cnn, group_shap(cnn_predict_fn(cnn), samples, background,
                                                         gid, nsamples, seed=10_000))
            cnn_b = train_cnn(Xtr, ytr, seed=7)
            imp_cnn_b = group_shap(cnn_predict_fn(cnn_b), samples, background, gid, nsamples, seed=0)
            rec["cnn_seed_consistency"] = rho(imp_cnn, imp_cnn_b)
            rec["cnn_seed7_vs_cat"] = rho(imp_cat, imp_cnn_b)
            rec["top5_overlap_fold1"] = len(set(np.argsort(imp_cat)[-5:]) & set(np.argsort(imp_cnn)[-5:]))
    rec["cross_agreement"] = float(np.mean(cross))
    rec["cross_agreement_folds"] = cross
    append_jsonl(OUT, rec)
    print(f"{name}/{target[:-7]}: agreement={rec['cross_agreement']:.2f} "
          f"ceiling CatBoost={rec['ceiling_cat']:.2f} 1D-CNN={rec['ceiling_cnn']:.2f} "
          f"CNN seed={rec['cnn_seed_consistency']:.2f} [{(time.time() - t0) / 60:.0f} min]", flush=True)
print("Step 2 finished.")
