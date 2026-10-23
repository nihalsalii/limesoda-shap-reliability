"""Step 3 - Why band-level Kernel SHAP was not used for the cross-model comparison.

Explains the same fitted model twice with band-level Kernel SHAP (150 coalition
samples, 15 k-means background centroids, 40 samples) and reports the agreement
of the two runs with each other, with the other model, and with exact TreeSHAP.
"""
import os
import warnings

import numpy as np
import shap
import torch
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from common import cnn_predict_fn, load_task, train_cnn

warnings.filterwarnings("ignore")
TASKS = [("SSP.460", "SOC_target"), ("CV.98", "Clay_target"), ("NRW.115", "Clay_target")]


def kernel_importance(predict, background, samples, seed):
    np.random.seed(seed)
    values = shap.KernelExplainer(predict, background).shap_values(samples, nsamples=150, silent=True)
    return np.abs(values).mean(0)


for name, target in TASKS:
    X, y, folds, _ = load_task(name, target)
    tr = folds != 1
    Xtr = StandardScaler().fit_transform(X[tr]).astype(np.float32)
    cat = CatBoostRegressor(verbose=0, random_state=42, iterations=200).fit(Xtr, y[tr])
    cnn = train_cnn(Xtr, y[tr])
    f_cnn = cnn_predict_fn(cnn)
    background, samples = shap.kmeans(Xtr, 15), Xtr[:40]
    c1, c2 = kernel_importance(cat.predict, background, samples, 0), kernel_importance(cat.predict, background, samples, 1)
    n1, n2 = kernel_importance(f_cnn, background, samples, 0), kernel_importance(f_cnn, background, samples, 1)
    tree = np.abs(shap.TreeExplainer(cat).shap_values(samples)).mean(0)
    r = lambda a, b: spearmanr(a, b)[0]
    print(f"{name}/{target[:-7]} ({X.shape[1]} bands): same CatBoost twice={r(c1, c2):.3f}, "
          f"same CNN twice={r(n1, n2):.3f}, CatBoost vs CNN={r(c1, n1):.3f}, "
          f"Kernel vs exact TreeSHAP={r(tree, c1):.3f}")
