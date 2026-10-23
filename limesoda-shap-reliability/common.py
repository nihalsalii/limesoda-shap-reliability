"""Shared utilities for the LimeSoDa SHAP reliability analysis.

Model settings follow the manuscript: CatBoost (200 iterations, seed 42, library
defaults otherwise) and a small 1D-CNN trained full-batch with Adam (lr = 0.01,
100 epochs). Only spectral bands (columns prefixed ``wl_`` or ``wn_``) are used
as predictors.
"""
import json
import os

import LimeSoDa
import numpy as np
import shap
import torch
import torch.nn as nn
from scipy.stats import spearmanr

TARGETS = ["SOC_target", "pH_target", "Clay_target"]


def band_value(col):
    """Return the wavelength (nm) or wavenumber (cm-1) encoded in a column name."""
    if col.startswith("wl_") or col.startswith("wn_"):
        return float(col[3:])
    return None


def spectral_tasks():
    """All (dataset, target) pairs of LimeSoDa datasets with spectral predictors (42 tasks)."""
    tasks = []
    for name in [d for d in LimeSoDa.list_datasets() if d != "Overview_Datasets"]:
        df = LimeSoDa.load_dataset(name)["Dataset"]
        bands = [c for c in df.columns if c not in TARGETS and band_value(c) is not None]
        if len(bands) < 10:
            continue
        tasks.extend((name, t) for t in TARGETS if t in df.columns)
    return tasks


def load_task(name, target):
    """Spectral matrix, target, fixed CV folds and band positions for one task."""
    ds = LimeSoDa.load_dataset(name)
    df, folds = ds["Dataset"], np.asarray(ds["Folds"])
    bands = [c for c in df.columns if c not in TARGETS and band_value(c) is not None]
    X = df[bands].values.astype(np.float64)
    y = df[target].values.astype(np.float64)
    positions = np.array([band_value(c) for c in bands])
    return X, y, folds, positions


class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 8, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(8, 16, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(8),
            nn.Flatten(), nn.Linear(16 * 8, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x)


def train_cnn(X, y, seed=42, epochs=100):
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    model = CNN1D()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(Xt), yt)
        loss.backward()
        opt.step()
    model.eval()
    return model


def cnn_predict_fn(model):
    def predict(data):
        with torch.no_grad():
            x = torch.tensor(np.asarray(data), dtype=torch.float32).unsqueeze(1)
            return model(x).numpy().ravel()
    return predict


def region_ids(positions, width):
    """Assign each band to a contiguous region of fixed width (nm or cm-1)."""
    rid = np.floor(positions / width).astype(int)
    _, gid = np.unique(rid, return_inverse=True)
    return gid


def aggregate(importance, gid):
    """Region importance = sum of band importances within the region."""
    return np.bincount(gid, weights=importance)


def mean_pairwise_spearman(vectors):
    k = len(vectors)
    return float(np.nanmean([spearmanr(vectors[a], vectors[b])[0]
                             for a in range(k) for b in range(a + 1, k)]))


def group_shap(predict, X_explain, background, gid, nsamples, seed, chunk=1024):
    """Region-level (grouped) Kernel SHAP.

    Each spectral region is one player. Bands of regions outside a coalition are
    replaced by background rows and the model output is averaged over the
    background (interventional formulation). Returns mean |phi| per region.
    """
    n_groups = int(gid.max()) + 1
    phi = np.zeros((len(X_explain), n_groups))
    for i, x in enumerate(X_explain):
        def coalition_value(Z):
            out = np.empty(len(Z))
            for s in range(0, len(Z), chunk):
                mask = Z[s:s + chunk][:, gid].astype(bool)
                inp = np.where(mask[:, None, :], x[None, None, :], background[None, :, :])
                pred = predict(inp.reshape(-1, inp.shape[-1]).astype(np.float32))
                out[s:s + chunk] = pred.reshape(len(mask), len(background)).mean(1)
            return out
        np.random.seed(seed + i)
        explainer = shap.KernelExplainer(coalition_value, np.zeros((1, n_groups)))
        phi[i] = explainer.shap_values(np.ones((1, n_groups)), nsamples=nsamples, silent=True)[0]
    return np.abs(phi).mean(0)


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def completed_tasks(path):
    """Tasks already written to a results file (allows interrupted runs to resume)."""
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {(r["dataset"], r["target"]) for r in map(json.loads, fh)}
