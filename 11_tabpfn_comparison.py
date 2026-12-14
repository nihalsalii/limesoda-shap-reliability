"""Revision step 11 - Supplementary comparison with a tabular foundation model (TabPFN).

Reviewer 2 suggested TabPFN. TabPFN predicts by in-context learning, so every coalition
evaluated by Kernel SHAP requires a forward pass over the training context; the full
protocol of step 8 is not feasible on CPU. The comparison therefore has two parts.

MODE "accuracy": out-of-fold R2 of TabPFN (default settings) on the fixed LimeSoDa
  ten-fold partition, raw full-resolution spectra, all 42 tasks.

MODE "shap": one task per dataset (SOC where available, otherwise clay; 15 tasks).
  Spectra are resampled to 10-unit means (nm or cm-1) and CatBoost, the 1D-CNN and
  TabPFN are all fitted to these resampled spectra in LimeSoDa fold 1. The three models
  are explained with the grouped Kernel SHAP estimator of step 8 on 100-unit regions,
  with a reduced budget shared by all models (10 explained samples, 5 k-means background
  centroids, 2G + 256 coalitions). For CatBoost and the 1D-CNN the noise ceiling of this
  reduced estimator is also computed.

Usage: python 11_tabpfn_comparison.py MODE [shard] [n_shards]   (MODE: accuracy | shap)
       or run_tabpfn.py to run both modes in parallel.
Output: results/tabpfn_<MODE>_shard<k>.jsonl
Requires the tabpfn package and access to its model weights (see README).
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
from tabpfn import TabPFNRegressor

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from common import (append_jsonl, cnn_predict_fn, completed_keys, group_shap, load_task,
                    region_ids, spectral_tasks, train_cnn)

warnings.filterwarnings("ignore")
torch.set_num_threads(int(os.environ.get("TABPFN_THREADS", "2")))

MODE = sys.argv[1]
SHARD = int(sys.argv[2]) if len(sys.argv) > 2 else 0
N_SHARDS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
OUT = f"results/tabpfn_{MODE}_shard{SHARD}.jsonl"
PATTERN = f"results/tabpfn_{MODE}_shard*.jsonl"
WIDTH, BIN, N_EXPLAIN, N_BACKGROUND, EXTRA = 100, 10, 10, 5, 256
ONLY = os.environ.get("ONLY_DATASET")  # optional, for a timing test


def rho(a, b):
    return float(spearmanr(a, b)[0])


def tabpfn():
    return TabPFNRegressor(device="cpu", random_state=42)


def resample(X, positions, width=BIN):
    """Average bands into consecutive bins of `width` units; returns spectra and bin centres."""
    bins = np.floor(positions / width).astype(int)
    keys = np.unique(bins)
    Xr = np.stack([X[:, bins == b].mean(1) for b in keys], axis=1)
    centres = np.array([positions[bins == b].mean() for b in keys])
    return Xr, centres


def shap_tasks():
    """One task per dataset: SOC where available, otherwise clay."""
    by_dataset = {}
    for name, target in spectral_tasks():
        by_dataset.setdefault(name, set()).add(target)
    return [(name, "SOC_target" if "SOC_target" in t else "Clay_target")
            for name, t in sorted(by_dataset.items())]


tasks = spectral_tasks() if MODE == "accuracy" else shap_tasks()
done = completed_keys(PATTERN, ["dataset", "target"])
t0 = time.time()
for k, (name, target) in enumerate(tasks):
    if k % N_SHARDS != SHARD or (name, target) in done or (ONLY and name != ONLY):
        continue
    t_task = time.time()
    X, y, folds, positions = load_task(name, target)

    if MODE == "accuracy":
        pred = np.zeros(len(y))
        for fold in np.unique(folds):
            tr, te = folds != fold, folds == fold
            pred[te] = tabpfn().fit(X[tr], y[tr]).predict(X[te])
        rec = dict(dataset=name, target=target, n_samples=len(y), n_features=X.shape[1],
                   r2_tabpfn=r2_score(y, pred), seconds=time.time() - t_task)
        append_jsonl(OUT, rec)
        print(f"accuracy {name}/{target[:-7]}: R2 TabPFN={rec['r2_tabpfn']:.2f} "
              f"[{rec['seconds'] / 60:.1f} min; total {(time.time() - t0) / 60:.0f} min]", flush=True)
        continue

    # MODE == "shap": resampled spectra, LimeSoDa fold 1
    Xr, centres = resample(X, positions)
    gid = region_ids(centres, WIDTH)
    n_groups = int(gid.max()) + 1
    nsamples = 2 * n_groups + EXTRA
    tr, te = folds != 1, folds == 1
    scaler = StandardScaler().fit(Xr[tr])
    Xtr = scaler.transform(Xr[tr]).astype(np.float32)
    Xte = scaler.transform(Xr[te]).astype(np.float32)
    ytr = y[tr]
    background = shap.kmeans(Xtr, N_BACKGROUND).data.astype(np.float32)
    samples = Xtr[:N_EXPLAIN]
    cat = CatBoostRegressor(verbose=0, random_state=42, iterations=200, thread_count=1,
                            allow_writing_files=False).fit(Xtr, ytr)
    cnn = train_cnn(Xtr, ytr, seed=42)
    tab = tabpfn().fit(Xtr, ytr)
    f = {"CatBoost": cat.predict, "1D-CNN": cnn_predict_fn(cnn), "TabPFN": lambda Z: tab.predict(Z)}
    fold1_rmse = {m: float(np.sqrt(np.mean((f[m](Xte) - y[te]) ** 2))) for m in f}
    imp, secs = {}, {}
    for m in f:
        t = time.time()
        imp[m] = group_shap(f[m], samples, background, gid, nsamples, seed=0)
        secs[m] = time.time() - t
    ceil_cat = rho(imp["CatBoost"], group_shap(f["CatBoost"], samples, background, gid, nsamples, seed=10_000))
    ceil_cnn = rho(imp["1D-CNN"], group_shap(f["1D-CNN"], samples, background, gid, nsamples, seed=10_000))
    rec = dict(dataset=name, target=target, n_samples=len(y), n_features_resampled=Xr.shape[1],
               n_regions=n_groups, nsamples=nsamples, fold1_rmse=fold1_rmse,
               agree_cat_cnn=rho(imp["CatBoost"], imp["1D-CNN"]),
               agree_cat_tabpfn=rho(imp["CatBoost"], imp["TabPFN"]),
               agree_cnn_tabpfn=rho(imp["1D-CNN"], imp["TabPFN"]),
               ceiling_cat_reduced=ceil_cat, ceiling_cnn_reduced=ceil_cnn,
               region_start=[float(np.floor(centres[gid == g].min() / WIDTH) * WIDTH)
                             for g in range(n_groups)],
               imp_cat=imp["CatBoost"].tolist(), imp_cnn=imp["1D-CNN"].tolist(),
               imp_tabpfn=imp["TabPFN"].tolist(), seconds_shap=secs)
    append_jsonl(OUT, rec)
    print(f"shap {name}/{target[:-7]}: agreement CatBoost-CNN={rec['agree_cat_cnn']:.2f} "
          f"CatBoost-TabPFN={rec['agree_cat_tabpfn']:.2f} CNN-TabPFN={rec['agree_cnn_tabpfn']:.2f} "
          f"| TabPFN SHAP {secs['TabPFN'] / 60:.1f} min [total {(time.time() - t0) / 60:.0f} min]",
          flush=True)
print(f"Step 11 ({MODE}, shard {SHARD}) finished.")
