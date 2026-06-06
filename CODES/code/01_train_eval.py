
# -*- coding: utf-8 -*-
"""
01_train_eval.py

Train and evaluate all models for the mechanical-marker ML analysis.

Outputs:
- csv/base_compare.csv         baseline vs NN comparison
- csv/base_rank.csv            model-level ranking across tasks
- csv/n_sweep.csv              ensemble-size analysis
- csv/eexp_all_metrics.csv     Eexp-only vs all-index summary
- csv/metrics_long.csv         task-wise metrics for Eexp-only and all-index models
- csv/conf_long.csv            held-out test confusion matrices
- csv/task_info.csv            task/sample metadata
- models/*.pkl                 final full-data ensemble models for direct prediction

Edit the SETTINGS block below to adapt to another dataset or output directory.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix

from ml_core import (
    TASKS, load_data, make_task_data, FoldPreprocessor,
    train_ensemble_nn, predict_proba_processed, save_final_ensemble,
    make_baselines, scores_to_proba, calc_metrics, summarize_folds,
    compute_composite, safe_name,
)

# -------------------------
# SETTINGS: edit these if needed
# -------------------------
DATA_PATH = Path("...")
OUTDIR = Path("...")
CSV_DIR = OUTDIR / "csv"
MODEL_DIR = OUTDIR / "models"

N_SPLITS = 5
N_REPEATS = 10
BASE_SEED = 20260516

HIDDEN_UNITS = 8
EPOCHS = 100
LR = 0.01
WEIGHT_DECAY = 0.01
USE_CLASS_WEIGHTS = True

N_FINAL = 12
N_SWEEP = [1, 2, 3, 5, 8, 10,11,12,15]

CSV_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PARAMS = dict(
    hidden_units=HIDDEN_UNITS,
    epochs=EPOCHS,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    use_class_weights=USE_CLASS_WEIGHTS,
    n_splits=N_SPLITS,
    n_repeats=N_REPEATS,
)


def eval_ensemble_cv(df, feature_cols, log_cols, n_ensemble, feature_set_name, keep_predictions=False):
    """Repeated 5-fold CV for the custom ensemble NN."""
    fold_rows, pred_rows, task_rows = [], [], []
    for task_id, task_name, class_map in TASKS:
        sub, X_df, y, y_names, class_names = make_task_data(df, class_map, feature_cols)
        n_classes = len(class_names)
        task_rows.append({
            "task_id": task_id, "task": task_name, "n": len(y), "k": n_classes,
            "feature_set": feature_set_name, "features": ";".join(feature_cols)
        })
        for rep in range(N_REPEATS):
            cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED + rep)
            for fold, (tr, te) in enumerate(cv.split(X_df, y), start=1):
                prep = FoldPreprocessor(feature_cols, log_cols)
                Xtr = prep.fit_transform(X_df.iloc[tr])
                Xte = prep.transform(X_df.iloc[te])
                weights = train_ensemble_nn(
                    Xtr, y[tr], n_classes,
                    n_models=n_ensemble,
                    random_state=BASE_SEED + 1000 * rep + 37 * fold + n_ensemble,
                    hidden_units=HIDDEN_UNITS, epochs=EPOCHS, lr=LR,
                    weight_decay=WEIGHT_DECAY, use_class_weights=USE_CLASS_WEIGHTS,
                )
                ptr = predict_proba_processed(weights, Xtr)
                pte = predict_proba_processed(weights, Xte)
                ytr = np.argmax(ptr, axis=1)
                yte = np.argmax(pte, axis=1)

                row = {
                    "feature_set": feature_set_name, "task_id": task_id, "task": task_name,
                    "model": f"EnsNN{n_ensemble}", "N": n_ensemble,
                    "rep": rep + 1, "fold": fold, "n": len(y), "k": n_classes,
                }
                row.update(calc_metrics(y[tr], ytr, ptr, n_classes, "train"))
                row.update(calc_metrics(y[te], yte, pte, n_classes, "test"))
                row["gap_f1_macro"] = row["train_f1_macro"] - row["test_f1_macro"]
                row["gap_acc"] = row["train_acc"] - row["test_acc"]
                fold_rows.append(row)

                if keep_predictions:
                    for local_i, idx in enumerate(te):
                        pr = {
                            "feature_set": feature_set_name, "task_id": task_id, "task": task_name,
                            "rep": rep + 1, "fold": fold,
                            "sample_index": int(sub.index[idx]),
                            "true": class_names[y[idx]],
                            "pred": class_names[yte[local_i]],
                        }
                        for ci, cls in enumerate(class_names):
                            pr[f"p_{cls}"] = float(pte[local_i, ci])
                        pred_rows.append(pr)

    return pd.DataFrame(fold_rows), pd.DataFrame(pred_rows), pd.DataFrame(task_rows)


def eval_baselines_and_nn(df, all_features, log_cols):
    """Baseline model comparison using all features."""
    rows = []
    for task_id, task_name, class_map in TASKS:
        _, X_df, y, _, class_names = make_task_data(df, class_map, all_features)
        n_classes = len(class_names)
        for rep in range(N_REPEATS):
            cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED + rep)
            for fold, (tr, te) in enumerate(cv.split(X_df, y), start=1):
                prep = FoldPreprocessor(all_features, log_cols)
                Xtr = prep.fit_transform(X_df.iloc[tr])
                Xte = prep.transform(X_df.iloc[te])
                # Classical baseline models
                for model_name, model in make_baselines(seed=BASE_SEED + rep * 10 + fold).items():
                    model.fit(Xtr, y[tr])
                    ytr = model.predict(Xtr)
                    yte = model.predict(Xte)
                    ptr = scores_to_proba(model, Xtr, n_classes)
                    pte = scores_to_proba(model, Xte, n_classes)
                    row = {
                        "task_id": task_id, "task": task_name, "model": model_name,
                        "rep": rep + 1, "fold": fold, "n": len(y), "k": n_classes,
                    }
                    row.update(calc_metrics(y[tr], ytr, ptr, n_classes, "train"))
                    row.update(calc_metrics(y[te], yte, pte, n_classes, "test"))
                    row["gap_f1_macro"] = row["train_f1_macro"] - row["test_f1_macro"]
                    row["gap_acc"] = row["train_acc"] - row["test_acc"]
                    rows.append(row)

                # Single and ensemble NN
                for N in [1, N_FINAL]:
                    weights = train_ensemble_nn(
                        Xtr, y[tr], n_classes,
                        n_models=N,
                        random_state=BASE_SEED + 1000 * rep + 37 * fold + N,
                        hidden_units=HIDDEN_UNITS, epochs=EPOCHS, lr=LR,
                        weight_decay=WEIGHT_DECAY, use_class_weights=USE_CLASS_WEIGHTS,
                    )
                    ptr = predict_proba_processed(weights, Xtr)
                    pte = predict_proba_processed(weights, Xte)
                    ytr = np.argmax(ptr, axis=1)
                    yte = np.argmax(pte, axis=1)
                    row = {
                        "task_id": task_id, "task": task_name,
                        "model": "SingleNN" if N == 1 else "EnsNN",
                        "rep": rep + 1, "fold": fold, "n": len(y), "k": n_classes,
                    }
                    row.update(calc_metrics(y[tr], ytr, ptr, n_classes, "train"))
                    row.update(calc_metrics(y[te], yte, pte, n_classes, "test"))
                    row["gap_f1_macro"] = row["train_f1_macro"] - row["test_f1_macro"]
                    row["gap_acc"] = row["train_acc"] - row["test_acc"]
                    rows.append(row)
    fold_df = pd.DataFrame(rows)
    summary = summarize_folds(fold_df, ["task_id", "task", "model", "n", "k"])
    summary["score"] = summary.apply(compute_composite, axis=1)
    summary["rank"] = summary.groupby("task_id")["score"].rank(ascending=False, method="min")
    summary.to_csv(CSV_DIR / "base_compare.csv", index=False)

    ranks = []
    for model, g in summary.groupby("model"):
        ranks.append({
            "model": model,
            "mean_rank": g["rank"].mean(),
            "win_rate": (g["rank"] == 1).mean(),
            "top2_rate": (g["rank"] <= 2).mean(),
            "acc": g["test_acc"].mean(),
            "bacc": g["test_bacc"].mean(),
            "f1": g["test_f1_macro"].mean(),
            "auc": g["test_auc"].mean(),
            "gap": g["gap_f1_macro"].mean(),
            "stability": g["test_f1_macro_sd"].mean(),
            "score": g["score"].mean(),
        })
    pd.DataFrame(ranks).sort_values(["mean_rank", "score"], ascending=[True, False]).to_csv(CSV_DIR / "base_rank.csv", index=False)
    return fold_df, summary


def summarize_eexp_all(eexp_summary, all_summary):
    keep = ["task_id", "task", "n", "k", "test_acc", "test_bacc", "test_prec_macro", "test_rec_macro", "test_f1_macro", "test_auc", "gap_f1_macro", "test_f1_macro_sd"]
    a = eexp_summary[keep].copy().add_prefix("e_")
    b = all_summary[keep].copy().add_prefix("all_")
    a = a.rename(columns={"e_task_id": "task_id", "e_task": "task", "e_n": "n", "e_k": "k"})
    b = b.rename(columns={"all_task_id": "task_id", "all_task": "task", "all_n": "n", "all_k": "k"})
    out = a.merge(b, on=["task_id", "task", "n", "k"], how="inner")
    for m in ["test_acc", "test_bacc", "test_prec_macro", "test_rec_macro", "test_f1_macro", "test_auc"]:
        out[f"d_{m.replace('test_', '')}"] = out[f"all_{m}"] - out[f"e_{m}"]
    return out


def make_confusion_long(pred_df):
    rows = []
    for (fs, task_id, task), g in pred_df.groupby(["feature_set", "task_id", "task"]):
        labels = sorted(pd.unique(pd.concat([g["true"], g["pred"]], ignore_index=True)))
        cm = confusion_matrix(g["true"], g["pred"], labels=labels)
        row_total = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, np.maximum(row_total, 1), where=row_total > 0)
        for i, true in enumerate(labels):
            for j, pred in enumerate(labels):
                rows.append({
                    "feature_set": fs, "task_id": task_id, "task": task,
                    "true": true, "pred": pred,
                    "count": int(cm[i, j]),
                    "row_total": int(row_total[i, 0]),
                    "row_norm": float(norm[i, j]),
                })
    return pd.DataFrame(rows)


def train_final_models(df, feature_sets, all_log_cols):
    """Train final full-data ensemble models and save them."""
    meta_rows = []
    for feature_set, feature_cols in feature_sets.items():
        log_cols = [c for c in all_log_cols if c in feature_cols]
        for task_id, task_name, class_map in TASKS:
            _, X_df, y, _, class_names = make_task_data(df, class_map, feature_cols)
            n_classes = len(class_names)
            prep = FoldPreprocessor(feature_cols, log_cols)
            Xp = prep.fit_transform(X_df)
            weights = train_ensemble_nn(
                Xp, y, n_classes,
                n_models=N_FINAL,
                random_state=BASE_SEED + hash(task_id + feature_set) % 100000,
                hidden_units=HIDDEN_UNITS, epochs=EPOCHS, lr=LR,
                weight_decay=WEIGHT_DECAY, use_class_weights=USE_CLASS_WEIGHTS,
            )
            fname = f"{feature_set}_{task_id}.pkl"
            save_final_ensemble(
                MODEL_DIR / fname, prep, weights, class_names, task_id, task_name,
                feature_set, {**MODEL_PARAMS, "n_ensemble": N_FINAL}
            )
            meta_rows.append({
                "model_file": fname, "feature_set": feature_set, "task_id": task_id,
                "task": task_name, "n": len(y), "k": n_classes,
                "features": ";".join(feature_cols), "classes": ";".join(class_names),
                "hidden": HIDDEN_UNITS, "N": N_FINAL, "epochs": EPOCHS,
                "lr": LR, "weight_decay": WEIGHT_DECAY,
            })
    pd.DataFrame(meta_rows).to_csv(CSV_DIR / "model_index.csv", index=False)


def main():
    df, all_features, all_log_cols = load_data(DATA_PATH)
    eexp_features = ["Eexp"]
    feature_sets = {"Eexp": eexp_features, "All": all_features}

    task_info = []
    for task_id, task_name, class_map in TASKS:
        _, _, y, _, class_names = make_task_data(df, class_map, all_features)
        counts = pd.Series(y).value_counts().sort_index()
        task_info.append({
            "task_id": task_id, "task": task_name, "n": len(y), "k": len(class_names),
            "classes": ";".join(class_names),
            "class_counts": ";".join([f"{class_names[i]}:{int(counts.get(i,0))}" for i in range(len(class_names))])
        })
    pd.DataFrame(task_info).to_csv(CSV_DIR / "task_info.csv", index=False)

    print("[1/5] Baseline vs NN comparison...")
    eval_baselines_and_nn(df, all_features, all_log_cols)

    print("[2/5] Ensemble size sweep...")
    sweep_summaries = []
    for N in N_SWEEP:
        fold_df, _, _ = eval_ensemble_cv(df, all_features, all_log_cols, N, "All", keep_predictions=False)
        summary = summarize_folds(fold_df, ["task_id", "task", "feature_set", "model", "N", "n", "k"])
        summary["score"] = summary.apply(compute_composite, axis=1)
        sweep_summaries.append(summary)
    n_sweep = pd.concat(sweep_summaries, ignore_index=True)
    n_sweep.to_csv(CSV_DIR / "n_sweep.csv", index=False)

    print("[3/5] Eexp-only vs All-index ensemble N=12...")
    e_fold, e_pred, e_task = eval_ensemble_cv(df, eexp_features, ["Eexp"], N_FINAL, "Eexp", keep_predictions=True)
    a_fold, a_pred, a_task = eval_ensemble_cv(df, all_features, all_log_cols, N_FINAL, "All", keep_predictions=True)
    metrics_long = pd.concat([e_fold, a_fold], ignore_index=True)
    metrics_long.to_csv(CSV_DIR / "metrics_long.csv", index=False)
    pred_long = pd.concat([e_pred, a_pred], ignore_index=True)
    pred_long.to_csv(CSV_DIR / "pred_long.csv", index=False)

    e_sum = summarize_folds(e_fold, ["task_id", "task", "feature_set", "model", "N", "n", "k"])
    a_sum = summarize_folds(a_fold, ["task_id", "task", "feature_set", "model", "N", "n", "k"])
    eexp_all = summarize_eexp_all(e_sum, a_sum)
    eexp_all.to_csv(CSV_DIR / "eexp_all_metrics.csv", index=False)

    print("[4/5] Confusion matrices...")
    conf_long = make_confusion_long(pred_long)
    conf_long.to_csv(CSV_DIR / "conf_long.csv", index=False)

    print("[5/5] Train final full-data models...")
    train_final_models(df, feature_sets, all_log_cols)

    print("Done. Outputs saved to:", OUTDIR)


if __name__ == "__main__":
    main()
