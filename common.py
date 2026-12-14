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


# ---------------------------------------------------------------------------
# Revision additions: spectral pre-treatments and repeated partitions
# ---------------------------------------------------------------------------
PREPS = ["raw", "snv", "sg1"]
SG_WINDOW = 20.0  # Savitzky-Golay window width in physical units (nm or cm-1)
SG_ORDER = 2


def snv(X):
    """Standard normal variate: centre and scale each spectrum (row) separately."""
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / sd


def sg_derivative(X, positions, window=SG_WINDOW, order=SG_ORDER, min_points=5):
    """First derivative by local polynomial (Savitzky-Golay) fitting in physical units.

    For each band, a polynomial of the given order is fitted by least squares to all
    bands within +/- window/2 (nm or cm-1) and its slope at the band is returned.
    On a regular grid this is the Savitzky-Golay first derivative; defining the
    window in physical units keeps the smoothing comparable between datasets with
    different sampling intervals and also handles irregular spacing. If fewer than
    ``min_points`` bands fall inside the window, the nearest ``min_points`` are used.
    """
    D = np.empty_like(X, dtype=np.float64)
    half = window / 2.0
    for j, p in enumerate(positions):
        dist = np.abs(positions - p)
        idx = np.where(dist <= half)[0]
        if len(idx) < min_points:
            idx = np.argsort(dist)[:min_points]
        A = np.vander(positions[idx] - p, order + 1, increasing=True)
        D[:, j] = X[:, idx] @ np.linalg.pinv(A)[1]
    return D


def preprocess(X, positions, method):
    """Apply a row-wise spectral pre-treatment (no information is shared between samples)."""
    if method == "raw":
        return X
    if method == "snv":
        return snv(X)
    if method == "sg1":
        return sg_derivative(X, positions)
    raise ValueError(f"unknown pre-treatment: {method}")


def repetition_folds(original_folds, rep, n_folds=10):
    """Fold labels for one repetition of 10-fold cross-validation.

    Repetition 0 uses the fixed LimeSoDa partition, so it reproduces the original
    analysis exactly; repetitions 1, 2, ... use random partitions (seed 1000 + rep).
    """
    if rep == 0:
        return np.asarray(original_folds)
    rng = np.random.default_rng(1000 + rep)
    labels = np.arange(len(original_folds)) % n_folds + 1
    return rng.permutation(labels)


def model_seed(rep):
    """Random seed of CatBoost and the 1D-CNN in a repetition (42 in repetition 0)."""
    return 42 + rep


def read_records(pattern):
    """All records of the results files matching a glob pattern (one file per shard)."""
    import glob
    records = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as fh:
            records.extend(json.loads(line) for line in fh if line.strip())
    return records


def completed_keys(pattern, keys):
    """Records already written to the results files, identified by the given fields."""
    return {tuple(r[k] for k in keys) for r in read_records(pattern)}


# ---------------------------------------------------------------------------
# Revision additions: independent validation on the Open Soil Spectral Library
# ---------------------------------------------------------------------------
OSSL_LIB = "dataset.code_ascii_txt"
OSSL_PROPS = {"oc": "SOC_target", "ph.h2o": "pH_target", "clay.tot": "Clay_target"}
OSSL_SIZES = [50, 100, 200, 500]
OSSL_MIN_LIBRARY = 1000  # library-property combinations with at least this many samples


def ossl_property_column(meta, lib, prop):
    """Method-matched ('clean') values where available, otherwise harmonised ('naive') values."""
    rows = meta[OSSL_LIB] == lib
    clean = f"{prop}__clean"
    if clean in meta and meta.loc[rows, clean].notna().sum() >= OSSL_MIN_LIBRARY:
        return clean
    return f"{prop}__naive"


def ossl_tasks(data_dir):
    """OSSL validation tasks: (spectra, library, property, column, n) for nested subsample sizes."""
    import pandas as pd
    tasks = []
    for spectra in ["visnir", "mir"]:
        meta = pd.read_csv(os.path.join(data_dir, f"meta_{spectra}.csv"), low_memory=False)
        for lib in sorted(meta[OSSL_LIB].unique()):
            for prop in OSSL_PROPS:
                col = ossl_property_column(meta, lib, prop)
                available = int(meta.loc[meta[OSSL_LIB] == lib, col].notna().sum())
                if available < OSSL_MIN_LIBRARY:
                    continue
                tasks.extend((spectra, lib, prop, col, n) for n in OSSL_SIZES if n <= available)
    return tasks


def load_ossl_task(data_dir, spectra, lib, col, n, seed=42):
    """Spectra, target, ten random folds and band positions for one OSSL subsample.

    Subsamples are nested: for a library and property, the samples are permuted once
    (seed 42) and the first n are taken, so a larger subsample contains the smaller
    ones and only the sample-to-feature ratio changes. Bands with missing values in
    the subsample are dropped.
    """
    import pandas as pd
    meta = pd.read_csv(os.path.join(data_dir, f"meta_{spectra}.csv"), low_memory=False)
    wl = pd.read_csv(os.path.join(data_dir, f"wavelengths_{spectra}.csv"))["wavelength"].values
    spec = np.load(os.path.join(data_dir, f"spectra_{spectra}.npy"), mmap_mode="r")
    rows = np.where((meta[OSSL_LIB] == lib).values & meta[col].notna().values)[0]
    rows = rows[np.isfinite(spec[rows]).sum(1) > 0.9 * spec.shape[1]]
    rows = np.random.default_rng(seed).permutation(rows)[:n]
    X = np.asarray(spec[np.sort(rows)], dtype=np.float64)
    y = meta[col].values[np.sort(rows)].astype(np.float64)
    keep = np.isfinite(X).all(0)
    folds = np.random.default_rng(seed).permutation(np.arange(len(y)) % 10 + 1)
    return X[:, keep], y, folds, np.asarray(wl, dtype=np.float64)[keep]
