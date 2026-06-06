
# -*- coding: utf-8 -*-
"""
Core utilities for mechanical-marker machine-learning analysis.

This module is intentionally self-contained:
- data loading and task definitions
- fold-wise preprocessing
- a small custom ReLU-softmax neural-network ensemble
- metric calculation
- model serialization and prediction helpers
"""

from __future__ import annotations
import re
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB


# -------------------------
# Analysis settings
# -------------------------
TASKS = [
    ("T_stage", "0-2-6w vs 12w vs 20w",
     {"0-2-6w": ["0w", "2w", "6w"], "12w": ["12-CF", "12-IF", "12-LP"], "20w": ["20-CF", "20-IF", "20-LP"]}),
    ("T_CF_12v20", "12-CF vs 20-CF", {"12-CF": ["12-CF"], "20-CF": ["20-CF"]}),
    ("T_IF_12v20", "12-IF vs 20-IF", {"12-IF": ["12-IF"], "20-IF": ["20-IF"]}),
    ("T_LP_12v20", "12-LP vs 20-LP", {"12-LP": ["12-LP"], "20-LP": ["20-LP"]}),
    ("T_12_CF_IF_LP", "12w CF vs IF vs LP", {"12-CF": ["12-CF"], "12-IF": ["12-IF"], "12-LP": ["12-LP"]}),
    ("T_12_CF_IF", "12w CF vs IF", {"12-CF": ["12-CF"], "12-IF": ["12-IF"]}),
    ("T_12_CF_LP", "12w CF vs LP", {"12-CF": ["12-CF"], "12-LP": ["12-LP"]}),
    ("T_12_IF_LP", "12w IF vs LP", {"12-IF": ["12-IF"], "12-LP": ["12-LP"]}),
    ("T_20_CF_IF_LP", "20w CF vs IF vs LP", {"20-CF": ["20-CF"], "20-IF": ["20-IF"], "20-LP": ["20-LP"]}),
    ("T_20_CF_IF", "20w CF vs IF", {"20-CF": ["20-CF"], "20-IF": ["20-IF"]}),
    ("T_20_CF_LP", "20w CF vs LP", {"20-CF": ["20-CF"], "20-LP": ["20-LP"]}),
    ("T_20_IF_LP", "20w IF vs LP", {"20-IF": ["20-IF"], "20-LP": ["20-LP"]}),
]

LOG_COLS_CANDIDATES = ["Eexp", "Dcreep", "E1", "E2", "E3", "Esum", "eta"]


# -------------------------
# Data and preprocessing
# -------------------------
def parse_group(name: str) -> str:
    """Convert labels like '12 weekCF' to '12-CF'."""
    s = str(name).strip()
    s = re.sub(r"\s+", " ", s)
    m = re.match(r"^(\d+)\s*week\s*([A-Za-z]*)$", s, flags=re.I)
    if not m:
        return s
    week = m.group(1)
    pos = m.group(2).upper()
    return f"{week}-{pos}" if pos else f"{week}w"


def load_data(data_path: str | Path):
    """Load the mechanical marker table and infer numerical feature columns."""
    df = pd.read_csv(data_path, encoding="utf-8-sig")
    if "name" not in df.columns:
        raise ValueError("Input CSV must contain a 'name' column with biological group names.")
    df["group"] = df["name"].apply(parse_group)
    feature_cols = [
        c for c in df.columns
        if c not in ["Label", "name", "group"] and pd.api.types.is_numeric_dtype(df[c])
    ]
    log_cols = [c for c in LOG_COLS_CANDIDATES if c in feature_cols]
    return df, feature_cols, log_cols


def make_task_data(df: pd.DataFrame, class_map: dict, feature_cols: list[str]):
    """Subset data for one task and encode labels using class_map order."""
    parts, labels = [], []
    class_names = list(class_map.keys())
    for cls in class_names:
        tmp = df[df["group"].isin(class_map[cls])].copy()
        parts.append(tmp)
        labels.extend([cls] * len(tmp))
    sub = pd.concat(parts, axis=0).reset_index(drop=True)
    X_df = sub[feature_cols].copy()
    y_names = np.array(labels, dtype=object)
    cls_to_i = {c: i for i, c in enumerate(class_names)}
    y = np.array([cls_to_i[c] for c in y_names], dtype=int)
    return sub, X_df, y, y_names, class_names


class FoldPreprocessor:
    """Median imputation + log10 transform + standardization, fitted on training data only."""

    def __init__(self, feature_cols, log_cols):
        self.feature_cols = list(feature_cols)
        self.log_cols = [c for c in log_cols if c in self.feature_cols]
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.log_offsets_ = {}

    def fit(self, X_df):
        X = X_df[self.feature_cols].to_numpy(dtype=float)
        X_imp = self.imputer.fit_transform(X)
        for c in self.log_cols:
            j = self.feature_cols.index(c)
            min_val = np.nanmin(X_imp[:, j])
            offset = 1e-9 if min_val > 0 else abs(min_val) + 1e-9
            self.log_offsets_[c] = float(offset)
            X_imp[:, j] = np.log10(X_imp[:, j] + offset)
        self.scaler.fit(X_imp)
        return self

    def transform(self, X_df):
        X = X_df[self.feature_cols].to_numpy(dtype=float)
        X_imp = self.imputer.transform(X)
        for c in self.log_cols:
            j = self.feature_cols.index(c)
            offset = self.log_offsets_.get(c, 1e-9)
            X_imp[:, j] = np.log10(X_imp[:, j] + offset)
        return self.scaler.transform(X_imp)

    def fit_transform(self, X_df):
        return self.fit(X_df).transform(X_df)


# -------------------------
# Neural network ensemble
# -------------------------
def softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def train_ensemble_nn(
    X_train, y_train, n_classes,
    n_models=12, random_state=42,
    hidden_units=8, epochs=80, lr=0.01, weight_decay=0.01,
    use_class_weights=True,
):
    """Train n_models one-hidden-layer ReLU-softmax NNs in vectorized form."""
    rng = np.random.default_rng(int(random_state))
    n, d = X_train.shape
    h, c = int(hidden_units), int(n_classes)
    Y = np.eye(c, dtype=np.float64)[y_train]

    if use_class_weights:
        counts = np.bincount(y_train, minlength=c).astype(np.float64)
        class_weights = n / (c * np.maximum(counts, 1.0))
        sample_weights = class_weights[y_train]
        sample_weights = sample_weights / np.mean(sample_weights)
    else:
        sample_weights = np.ones(n, dtype=np.float64)
    denom = np.sum(sample_weights)

    W1 = rng.normal(0.0, np.sqrt(2.0 / max(d, 1)), size=(n_models, d, h))
    b1 = np.zeros((n_models, h), dtype=np.float64)
    W2 = rng.normal(0.0, np.sqrt(2.0 / max(h, 1)), size=(n_models, h, c))
    b2 = np.zeros((n_models, c), dtype=np.float64)

    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for t in range(1, epochs + 1):
        Z1 = np.einsum("bd,mdh->mbh", X_train, W1) + b1[:, None, :]
        A1 = np.maximum(Z1, 0.0)
        logits = np.einsum("mbh,mhc->mbc", A1, W2) + b2[:, None, :]
        P = softmax(logits)
        dlog = (P - Y[None, :, :]) * sample_weights[None, :, None] / denom

        gW2 = np.einsum("mbh,mbc->mhc", A1, dlog) + weight_decay * W2
        gb2 = np.sum(dlog, axis=1)
        dA1 = np.einsum("mbc,mhc->mbh", dlog, W2)
        dZ1 = dA1 * (Z1 > 0.0)
        gW1 = np.einsum("bd,mbh->mdh", X_train, dZ1) + weight_decay * W1
        gb1 = np.sum(dZ1, axis=1)

        grads = [gW1, gb1, gW2, gb2]
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1.0 - beta1) * g
            v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
            p -= lr * (m[i] / (1.0 - beta1 ** t)) / (np.sqrt(v[i] / (1.0 - beta2 ** t)) + eps)

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def predict_proba_processed(weights: dict, X_processed: np.ndarray):
    W1, b1, W2, b2 = weights["W1"], weights["b1"], weights["W2"], weights["b2"]
    Z1 = np.einsum("bd,mdh->mbh", X_processed, W1) + b1[:, None, :]
    A1 = np.maximum(Z1, 0.0)
    logits = np.einsum("mbh,mhc->mbc", A1, W2) + b2[:, None, :]
    probs_each = softmax(logits)
    return probs_each.mean(axis=0)


def save_final_ensemble(path, preprocessor, weights, class_names, task_id, task_name, feature_set, model_params):
    obj = {
        "model_type": "custom_ensemble_relu_softmax",
        "task_id": task_id,
        "task_name": task_name,
        "feature_set": feature_set,
        "feature_cols": list(preprocessor.feature_cols),
        "class_names": list(class_names),
        "preprocessor": preprocessor,
        "weights": weights,
        "model_params": dict(model_params),
    }
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_final_ensemble(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_saved_model(model_obj, X_df):
    Xp = model_obj["preprocessor"].transform(X_df)
    proba = predict_proba_processed(model_obj["weights"], Xp)
    y_pred = np.argmax(proba, axis=1)
    labels = np.array(model_obj["class_names"], dtype=object)[y_pred]
    out = pd.DataFrame({"pred_label": labels})
    for i, cls in enumerate(model_obj["class_names"]):
        out[f"p_{cls}"] = proba[:, i]
    return out


# -------------------------
# Baseline models and metrics
# -------------------------
def make_baselines(seed=0):
    return {
        "LogReg": LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs", random_state=seed),
        "LinearSVM": SVC(kernel="linear", C=1.0, class_weight="balanced", random_state=seed),
        "RBFSVM": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed),
        "kNN": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "Tree": DecisionTreeClassifier(class_weight="balanced", random_state=seed),
        "RF": RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", max_features="sqrt", random_state=seed, n_jobs=1),
        "GNB": GaussianNB(),
    }


def scores_to_proba(model, X, n_classes):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except Exception:
            pass
    if hasattr(model, "decision_function"):
        try:
            s = np.asarray(model.decision_function(X))
            if n_classes == 2 and s.ndim == 1:
                s = np.column_stack([-s, s])
            return softmax(s)
        except Exception:
            return None
    return None


def safe_auc(y_true, proba, n_classes, average="macro"):
    try:
        if proba is None:
            return np.nan
        if n_classes == 2:
            return roc_auc_score(y_true, proba[:, 1])
        return roc_auc_score(y_true, proba, average=average, multi_class="ovr")
    except Exception:
        return np.nan


def calc_metrics(y_true, y_pred, proba, n_classes, prefix):
    out = {
        f"{prefix}_acc": accuracy_score(y_true, y_pred),
        f"{prefix}_bacc": balanced_accuracy_score(y_true, y_pred),
    }
    for avg in ["macro", "micro", "weighted"]:
        out[f"{prefix}_prec_{avg}"] = precision_score(y_true, y_pred, average=avg, zero_division=0)
        out[f"{prefix}_rec_{avg}"] = recall_score(y_true, y_pred, average=avg, zero_division=0)
        out[f"{prefix}_f1_{avg}"] = f1_score(y_true, y_pred, average=avg, zero_division=0)
    out[f"{prefix}_auc"] = safe_auc(y_true, proba, n_classes, average="macro")
    return out


def summarize_folds(fold_df, group_cols):
    metric_cols = [c for c in fold_df.columns if c.startswith("train_") or c.startswith("test_") or c.startswith("gap_")]
    rows = []
    for keys, g in fold_df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        for c in metric_cols:
            row[c] = g[c].mean()
            row[c + "_sd"] = g[c].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_composite(row):
    """Composite score for model comparison. Higher is better."""
    auc = row.get("test_auc", np.nan)
    if pd.isna(auc):
        auc = 0.5
    gap = max(row.get("gap_f1_macro", 0.0), 0.0)
    instab = row.get("test_f1_macro_sd", row.get("stability", 0.0))
    if pd.isna(instab):
        instab = 0.0
    return (
        0.18 * row.get("test_acc", 0.0)
        + 0.20 * row.get("test_bacc", 0.0)
        + 0.24 * row.get("test_f1_macro", 0.0)
        + 0.10 * row.get("test_prec_macro", 0.0)
        + 0.10 * row.get("test_rec_macro", 0.0)
        + 0.10 * auc
        + 0.08 * row.get("test_f1_weighted", 0.0)
        - 0.08 * gap
        - 0.08 * instab
    )


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_")
