"""Preliminary check that led to the exclusion of the multilayer perceptron (MLP).

An untuned MLP (scikit-learn MLPRegressor, two hidden layers of 64 and 32 units,
max_iter = 500, random_state = 42, standardised inputs) is evaluated on the same
42 tasks, spectral predictors and fixed ten-fold partitions as the main models.
Accuracy is the R2 of the pooled out-of-fold predictions, as for CatBoost and the
1D-CNN. The results are reported in Supplementary Table S2 of the manuscript.

Output: results/mlp_results.csv (dataset, target, n_features, MLP_R2)
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from common import load_task, spectral_tasks

OUT = "results/mlp_results.csv"


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("results", exist_ok=True)
    np.random.seed(42)
    records = []
    t0 = time.time()
    for name, target in spectral_tasks():
        X, y, folds, _ = load_task(name, target)
        preds = np.zeros(len(y))
        for fold in np.unique(folds):
            tr, te = folds != fold, folds == fold
            sc = StandardScaler()
            mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
            mlp.fit(sc.fit_transform(X[tr]), y[tr])
            preds[te] = mlp.predict(sc.transform(X[te]))
        r2 = r2_score(y, preds)
        records.append({"dataset": name, "target": target.replace("_target", ""),
                        "n_features": X.shape[1], "MLP_R2": round(r2, 3)})
        print(f"{name}/{target.replace('_target', '')}: R2 = {r2:.3f}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(OUT, index=False)
    print(f"\nTasks: {len(df)}")
    print(f"Median R2: {df['MLP_R2'].median():.2f}")
    print(f"Tasks with R2 < 0: {(df['MLP_R2'] < 0).sum()} of {len(df)}")
    print(f"Time: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
