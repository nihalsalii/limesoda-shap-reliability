"""Revision step 8 - Cross-model agreement over random partitions, seeds and pre-treatments.

Both models are explained with the grouped Kernel SHAP estimator of step 2 on
100-unit spectral regions (20 training samples, 10 k-means background centroids,
2G + 2048 coalition samples).

  * Repetitions: for each repetition r, the first fold of partition r is used
    (the fixed LimeSoDa fold 1 for r = 0, random partitions otherwise), with
    CatBoost and the 1D-CNN trained with seed 42 + r. This gives the variability of
    cross-model agreement over data partitions and seeds together.
  * Seed experiment (N_SEEDS > 1): on LimeSoDa fold 1, CatBoost and the 1D-CNN are
    trained with N_SEEDS different seeds (42, 7, 1, 2, 3, ...). This gives the
    pairwise seed consistency of each model family and the agreement of every
    CatBoost-1D-CNN pair, with the data held fixed.

Region importance vectors are stored for the comparison with known absorption
features.

Usage: python 08_repeated_agreement.py PREP N_REPS N_SEEDS [shard] [n_shards]
Output: results/repeated_agreement_<PREP>_shard<k>.jsonl (one line per task)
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
from common import (append_jsonl, cnn_predict_fn, completed_keys, group_shap, load_task,
                    model_seed, preprocess, region_ids, repetition_folds, spectral_tasks,
                    train_cnn)

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

PREP = sys.argv[1]
N_REPS = int(sys.argv[2])
N_SEEDS = int(sys.argv[3])
SHARD = int(sys.argv[4]) if len(sys.argv) > 4 else 0
N_SHARDS = int(sys.argv[5]) if len(sys.argv) > 5 else 1
OUT = f"results/repeated_agreement_{PREP}_shard{SHARD}.jsonl"
PATTERN = f"results/repeated_agreement_{PREP}_shard*.jsonl"
WIDTH, N_EXPLAIN, N_BACKGROUND = 100, 20, 10
SEEDS = [42, 7, 1, 2, 3, 4, 5, 6, 8, 9][:N_SEEDS]


def rho(a, b):
    return float(spearmanr(a, b)[0])


def pairwise(vectors):
    return [rho(vectors[a], vectors[b]) for a in range(len(vectors))
            for b in range(a + 1, len(vectors))]


def explain_fold(X, y, folds, gid, nsamples, seed):
    """Train both models on all folds but fold 1 and return their region importances."""
    tr = folds != 1
    Xtr = StandardScaler().fit_transform(X[tr]).astype(np.float32)
    ytr = y[tr]
    background = shap.kmeans(Xtr, N_BACKGROUND).data.astype(np.float32)
    samples = Xtr[:N_EXPLAIN]
    cat = CatBoostRegressor(verbose=0, random_state=seed, iterations=200, thread_count=1, allow_writing_files=False).fit(Xtr, ytr)
    cnn = train_cnn(Xtr, ytr, seed=seed)
    imp_cat = group_shap(cat.predict, samples, background, gid, nsamples, seed=0)
    imp_cnn = group_shap(cnn_predict_fn(cnn), samples, background, gid, nsamples, seed=0)
    return imp_cat, imp_cnn


ONLY = os.environ.get("ONLY_DATASET")  # optional, for quick tests
done = completed_keys(PATTERN, ["dataset", "target"])
t0 = time.time()
for k, (name, target) in enumerate(spectral_tasks()):
    if k % N_SHARDS != SHARD or (name, target) in done or (ONLY and name != ONLY):
        continue
    X0, y, folds0, positions = load_task(name, target)
    X = preprocess(X0, positions, PREP)
    gid = region_ids(positions, WIDTH)
    n_groups = int(gid.max()) + 1
    nsamples = 2 * n_groups + 2048
    region_start = [float(np.floor(positions[gid == g].min() / WIDTH) * WIDTH) for g in range(n_groups)]
    rec = dict(dataset=name, target=target, prep=PREP, width=WIDTH, n_regions=n_groups,
               nsamples=nsamples, region_start=region_start)

    # repetitions: new partition and new seeds together
    cross, imps_cat, imps_cnn = [], [], []
    for rep in range(N_REPS):
        imp_cat, imp_cnn = explain_fold(X, y, repetition_folds(folds0, rep), gid, nsamples,
                                        model_seed(rep))
        cross.append(rho(imp_cat, imp_cnn))
        imps_cat.append(imp_cat.tolist())
        imps_cnn.append(imp_cnn.tolist())
    rec["cross_reps"] = cross
    rec["imp_cat_reps"] = imps_cat
    rec["imp_cnn_reps"] = imps_cnn

    # seed experiment: LimeSoDa fold 1 held fixed, seeds varied
    if N_SEEDS > 1:
        cats, cnns = [np.array(imps_cat[0])], [np.array(imps_cnn[0])]  # seed 42 = repetition 0
        for seed in SEEDS[1:]:
            imp_cat, imp_cnn = explain_fold(X, y, np.asarray(folds0), gid, nsamples, seed)
            cats.append(imp_cat)
            cnns.append(imp_cnn)
        rec["seeds"] = SEEDS
        rec["cat_seed_pairs"] = pairwise(cats)
        rec["cnn_seed_pairs"] = pairwise(cnns)
        rec["cross_seed_matrix"] = [[rho(c, n) for n in cnns] for c in cats]
        rec["imp_cat_seeds"] = [c.tolist() for c in cats]
        rec["imp_cnn_seeds"] = [n.tolist() for n in cnns]

    append_jsonl(OUT, rec)
    msg = f"{PREP} {name}/{target[:-7]}: agreement over reps={np.mean(cross):.2f} (sd {np.std(cross):.2f})"
    if N_SEEDS > 1:
        msg += (f" | seed consistency CatBoost={np.mean(rec['cat_seed_pairs']):.2f} "
                f"1D-CNN={np.mean(rec['cnn_seed_pairs']):.2f}")
    print(msg + f" [{(time.time() - t0) / 60:.0f} min]", flush=True)
print(f"Step 8 ({PREP}, shard {SHARD}) finished.")
