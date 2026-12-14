"""Revision step 9 - Independent validation on the Open Soil Spectral Library (OSSL v1.2).

Tasks: every OSSL library-property combination (SOC, pH, clay; vis-NIR and MIR) with at
least 1,000 samples, each drawn as nested random subsamples of 50-500 samples. Within
a library only the number of samples changes, so the sample-to-feature ratio is varied
while the spectra, laboratory and property stay the same.

For every task the LimeSoDa analysis is repeated on the raw spectra with ten random folds:
  * step 1: CatBoost TreeSHAP stability over folds (bands and 10-200-unit regions),
    random-grouping baseline, out-of-fold R2 of CatBoost and the 1D-CNN;
  * step 2: region-level (100-unit) CatBoost vs 1D-CNN agreement in fold 1, the estimator
    noise ceiling of each model, and seed consistency of the 1D-CNN and of CatBoost
    (seed 42 vs seed 7).

Usage: python 09_ossl_validation.py OSSL_DATA_DIR [shard] [n_shards]
       OSSL_DATA_DIR holds spectra_<visnir|mir>.npy, meta_<...>.csv and wavelengths_<...>.csv
Output: results/ossl_validation_shard<k>.jsonl, results/profiles_ossl/*.npy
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

DATA = os.path.abspath(sys.argv[1])
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from common import (aggregate, append_jsonl, cnn_predict_fn, completed_keys, group_shap,
                    load_ossl_task, mean_pairwise_spearman, ossl_tasks, region_ids, train_cnn)

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

SHARD = int(sys.argv[2]) if len(sys.argv) > 2 else 0
N_SHARDS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
OUT = f"results/ossl_validation_shard{SHARD}.jsonl"
PATTERN = "results/ossl_validation_shard*.jsonl"
PROFILES = "results/profiles_ossl"
WIDTHS = [10, 20, 50, 100, 200]
N_RANDOM = 20
WIDTH2, N_EXPLAIN, N_BACKGROUND = 100, 20, 10
os.makedirs(PROFILES, exist_ok=True)


def rho(a, b):
    return float(spearmanr(a, b)[0])


done = completed_keys(PATTERN, ["spectra", "library", "property", "n"])
tasks = ossl_tasks(DATA)
ONLY = os.environ.get("ONLY_TASK")  # optional, for quick tests: "visnir,ICRAF.ISRIC,oc,100"
if ONLY:
    sp, lb, pr, nn = ONLY.split(",")
    tasks = [t for t in tasks if t[:3] == (sp, lb, pr) and t[4] == int(nn)]
# spread large subsamples evenly over the shards
order = sorted(range(len(tasks)), key=lambda i: -tasks[i][4])
t0 = time.time()
for k, i in enumerate(order):
    spectra, lib, prop, col, n = tasks[i]
    if k % N_SHARDS != SHARD or (spectra, lib, prop, n) in done:
        continue
    X, y, folds, positions = load_ossl_task(DATA, spectra, lib, col, n)

    # ---- step 1: stability over folds and accuracy
    importances, pred_cat, pred_cnn = [], np.zeros(len(y)), np.zeros(len(y))
    for fold in np.unique(folds):
        tr, te = folds != fold, folds == fold
        cat = CatBoostRegressor(verbose=0, random_state=42, iterations=200, thread_count=1, allow_writing_files=False)
        cat.fit(X[tr], y[tr])
        pred_cat[te] = cat.predict(X[te])
        importances.append(np.abs(shap.TreeExplainer(cat).shap_values(X[tr])).mean(0))
        scaler = StandardScaler().fit(X[tr])
        cnn = train_cnn(scaler.transform(X[tr]).astype(np.float32), y[tr], seed=42)
        pred_cnn[te] = cnn_predict_fn(cnn)(scaler.transform(X[te]).astype(np.float32))
    rec = dict(spectra=spectra, library=lib, property=prop, column=col, n=n,
               dataset=f"OSSL.{spectra}.{lib}", target=prop,
               n_features=X.shape[1], n_samples=len(y), ratio=len(y) / X.shape[1],
               unit="nm" if spectra == "visnir" else "cm-1",
               r2_cat=r2_score(y, pred_cat), r2_cnn=r2_score(y, pred_cnn),
               zero_frac=float(np.mean([np.mean(v == 0) for v in importances])),
               raw_stability=mean_pairwise_spearman(importances))
    rng = np.random.default_rng(42)
    for w in WIDTHS:
        gid = region_ids(positions, w)
        rec[f"stab_{w}"] = mean_pairwise_spearman([aggregate(v, gid) for v in importances])
        rec[f"null_{w}"] = float(np.mean([
            mean_pairwise_spearman([aggregate(v, g) for v in importances])
            for g in (rng.permutation(gid) for _ in range(N_RANDOM))]))
    np.save(f"{PROFILES}/{spectra}__{lib}__{prop}__n{n}.npy",
            np.mean(importances, axis=0).astype(np.float32))

    # ---- step 2: region-level agreement, ceilings and seed consistency (fold 1)
    gid = region_ids(positions, WIDTH2)
    n_groups = int(gid.max()) + 1
    nsamples = 2 * n_groups + 2048
    tr = folds != 1
    Xtr = StandardScaler().fit_transform(X[tr]).astype(np.float32)
    ytr = y[tr]
    background = shap.kmeans(Xtr, N_BACKGROUND).data.astype(np.float32)
    samples = Xtr[:N_EXPLAIN]
    cat = CatBoostRegressor(verbose=0, random_state=42, iterations=200, thread_count=1, allow_writing_files=False).fit(Xtr, ytr)
    cnn = train_cnn(Xtr, ytr, seed=42)
    imp_cat = group_shap(cat.predict, samples, background, gid, nsamples, seed=0)
    imp_cnn = group_shap(cnn_predict_fn(cnn), samples, background, gid, nsamples, seed=0)
    cat7 = CatBoostRegressor(verbose=0, random_state=7, iterations=200, thread_count=1, allow_writing_files=False).fit(Xtr, ytr)
    cnn7 = train_cnn(Xtr, ytr, seed=7)
    imp_cat7 = group_shap(cat7.predict, samples, background, gid, nsamples, seed=0)
    imp_cnn7 = group_shap(cnn_predict_fn(cnn7), samples, background, gid, nsamples, seed=0)
    rec.update(
        n_regions=n_groups,
        region_start=[float(np.floor(positions[gid == g].min() / WIDTH2) * WIDTH2)
                      for g in range(n_groups)],
        cross_agreement=rho(imp_cat, imp_cnn),
        ceiling_cat=rho(imp_cat, group_shap(cat.predict, samples, background, gid, nsamples,
                                            seed=10_000)),
        ceiling_cnn=rho(imp_cnn, group_shap(cnn_predict_fn(cnn), samples, background, gid,
                                            nsamples, seed=10_000)),
        cnn_seed_consistency=rho(imp_cnn, imp_cnn7),
        cat_seed_consistency=rho(imp_cat, imp_cat7),
        cross_agreement_seed7=rho(imp_cat7, imp_cnn7),
        imp_cat=imp_cat.tolist(), imp_cnn=imp_cnn.tolist())

    append_jsonl(OUT, rec)
    print(f"{spectra} {lib}/{prop} n={n}: R2 CatBoost={rec['r2_cat']:.2f} 1D-CNN={rec['r2_cnn']:.2f} | "
          f"band={rec['raw_stability']:.2f} region100={rec['stab_100']:.2f} "
          f"random100={rec['null_100']:.2f} | agreement={rec['cross_agreement']:.2f} "
          f"CNN seed={rec['cnn_seed_consistency']:.2f} [{(time.time() - t0) / 60:.0f} min]",
          flush=True)
print(f"Step 9 (shard {SHARD}) finished.")
