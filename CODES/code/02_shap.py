
# -*- coding: utf-8 -*-
"""
02_shap.py

Compute task-wise SHAP-style feature importance for the final all-index
ensemble NN models.

The implementation uses a fast permutation-Shapley approximation:
features are gradually inserted from a background vector, and the marginal
change in the model probability assigned to the true class is accumulated.

Outputs:
- csv/shap_long.csv       long-format task-wise feature importance
- csv/shap_wide.csv       feature-importance matrix for heatmaps
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from ml_core import (
    TASKS, load_data, make_task_data, load_final_ensemble,
    predict_proba_processed,
)

# -------------------------
# SETTINGS: edit these if needed
# -------------------------
DATA_PATH = Path("...")
OUTDIR = Path("...")
CSV_DIR = OUTDIR / "csv"
MODEL_DIR = OUTDIR / "models"

N_PERM = 30
BASE_SEED = 20260516


def shap_for_task(model_obj, X_df, y, n_perm=N_PERM, seed=0):
    """Approximate mean absolute Shapley value for each feature."""
    rng = np.random.default_rng(seed)
    feature_cols = model_obj["feature_cols"]
    weights = model_obj["weights"]
    Xp = model_obj["preprocessor"].transform(X_df)
    n, d = Xp.shape
    bg = np.zeros_like(Xp)  # standardized training mean after preprocessing
    phi = np.zeros((n, d), dtype=float)
    rows = np.arange(n)

    for _ in range(n_perm):
        order = rng.permutation(d)
        X_curr = bg.copy()
        p_curr = predict_proba_processed(weights, X_curr)[rows, y]
        for j in order:
            X_next = X_curr.copy()
            X_next[:, j] = Xp[:, j]
            p_next = predict_proba_processed(weights, X_next)[rows, y]
            phi[:, j] += (p_next - p_curr)
            X_curr = X_next
            p_curr = p_next

    phi /= float(n_perm)
    mean_abs = np.mean(np.abs(phi), axis=0)
    frac = mean_abs / mean_abs.sum() if mean_abs.sum() > 0 else np.zeros_like(mean_abs)
    return pd.DataFrame({
        "feature": feature_cols,
        "mean_abs": mean_abs,
        "fraction": frac,
    }).sort_values("mean_abs", ascending=False)


def main():
    df, all_features, _ = load_data(DATA_PATH)
    all_rows = []
    for task_id, task_name, class_map in TASKS:
        _, X_df, y, _, class_names = make_task_data(df, class_map, all_features)
        model_path = MODEL_DIR / f"All_{task_id}.pkl"
        model_obj = load_final_ensemble(model_path)
        imp = shap_for_task(model_obj, X_df, y, seed=BASE_SEED + hash(task_id) % 100000)
        imp.insert(0, "task", task_name)
        imp.insert(0, "task_id", task_id)
        all_rows.append(imp)
    long = pd.concat(all_rows, ignore_index=True)
    long.to_csv(CSV_DIR / "shap_long.csv", index=False)
    wide = long.pivot(index="task_id", columns="feature", values="fraction").fillna(0)
    task_names = long[["task_id", "task"]].drop_duplicates().set_index("task_id")["task"]
    wide.insert(0, "task", [task_names.loc[i] for i in wide.index])
    wide.to_csv(CSV_DIR / "shap_wide.csv")
    overall = long.groupby("feature", as_index=False)["mean_abs"].mean()
    overall["fraction"] = overall["mean_abs"] / overall["mean_abs"].sum()
    overall.sort_values("mean_abs", ascending=False).to_csv(CSV_DIR / "shap_overall.csv", index=False)
    print("Done. SHAP outputs saved to:", CSV_DIR)


if __name__ == "__main__":
    main()
