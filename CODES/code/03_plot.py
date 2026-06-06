
# -*- coding: utf-8 -*-
"""
03_plot.py

Reproduce all manuscript and supplementary figures from CSV files.

Outputs:
- figures/main/*.png and *.tiff
- figures/supp/confusion/*.png and *.tiff
- figures/supp/metrics/*.png and *.tiff
- figures/supp/shap/*.png and *.tiff

Style parameters that users may edit:
- DPI: output resolution
- FIG_W / FIG_H: figure size
- FONT_SIZE: font size
- HEATMAP_CMAP: colormap for confusion matrices and SHAP heatmap
"""

from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Make sure ml_core.py in the same code folder can be imported when this
# script is run from Spyder or another working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_core import safe_name

# -------------------------
# SETTINGS: edit figure style here
# -------------------------
OUTDIR = Path("...")
CSV_DIR = OUTDIR / "csv"
FIG_DIR = OUTDIR / "figures"
MAIN_DIR = FIG_DIR / "main"
CONF_DIR = FIG_DIR / "supp" / "confusion"
METRIC_DIR = FIG_DIR / "supp" / "metrics"
SHAP_DIR = FIG_DIR / "supp" / "shap"

DPI = 600
FONT_SIZE = 8
HEATMAP_CMAP = "Blues"

# Muted palette for supplementary metric bar charts
MET_COL_E_TRAIN = "#d0d0d0"
MET_COL_E_TEST = "#7e7e7e"
MET_COL_A_TRAIN = "#a8c7dc"
MET_COL_A_TEST = "#2e73b8"

plt.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.dpi": 600,
    "savefig.dpi": DPI,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig, path_no_ext):
    path_no_ext = Path(path_no_ext)
    fig.tight_layout()
    fig.savefig(path_no_ext.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(path_no_ext.with_suffix(".tiff"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def col(df, *names):
    """Return the first existing column name among candidates."""
    for name in names:
        if name in df.columns:
            return name
    raise KeyError(f"None of these columns exist: {names}\nAvailable columns: {list(df.columns)}")


def ensure_metrics_bar():
    """
    Create csv/metrics_bar.csv from csv/metrics_long.csv if it does not exist.

    01_train_eval.py writes metrics_long.csv. Some earlier plotting scripts
    expected metrics_bar.csv. This helper makes 03_plot.py compatible with
    freshly generated outputs from 01_train_eval.py.
    """
    bar_path = CSV_DIR / "metrics_bar.csv"
    if bar_path.exists():
        return pd.read_csv(bar_path)

    metrics_long_path = CSV_DIR / "metrics_long.csv"
    if not metrics_long_path.exists():
        raise FileNotFoundError(
            f"Cannot find {bar_path} or {metrics_long_path}. "
            "Please run 01_train_eval.py first."
        )

    raw = pd.read_csv(metrics_long_path)
    metric_map = [
        ("acc", "acc"),
        ("bacc", "bacc"),
        ("prec", "prec_macro"),
        ("rec", "rec_macro"),
        ("f1", "f1_macro"),
        ("auc", "auc"),
    ]
    rows = []
    for (task_id, task, feature_set), g in raw.groupby(["task_id", "task", "feature_set"]):
        for split in ["train", "test"]:
            for metric_short, metric_src in metric_map:
                source_col = f"{split}_{metric_src}"
                if source_col not in g.columns:
                    continue
                rows.append({
                    "task_id": task_id,
                    "task": task,
                    "feature_set": feature_set,
                    "split": split,
                    "metric": metric_short,
                    "score": g[source_col].mean(),
                    "sd": g[source_col].std(ddof=1),
                })
    out = pd.DataFrame(rows)
    out.to_csv(bar_path, index=False)
    return out


def prepare_eexp_all_columns(df):
    """
    Add short alias columns used by the plotting code.

    01_train_eval.py writes explicit names such as d_f1_macro and
    e_test_f1_macro. Some old plotting code used d_f1 and e_test_f1.
    This function supports both naming conventions.
    """
    aliases = {
        "e_test_f1": ["e_test_f1", "e_test_f1_macro"],
        "all_test_f1": ["all_test_f1", "all_test_f1_macro"],
        "d_f1": ["d_f1", "d_f1_macro"],
        "d_acc": ["d_acc"],
        "d_bacc": ["d_bacc"],
        "d_prec": ["d_prec", "d_prec_macro"],
        "d_rec": ["d_rec", "d_rec_macro"],
        "d_auc": ["d_auc"],
    }
    for new_name, candidates in aliases.items():
        if new_name not in df.columns:
            df[new_name] = df[col(df, *candidates)]
    return df


def plot_model_compare():
    rank = pd.read_csv(CSV_DIR / "base_rank.csv").sort_values("mean_rank")
    fig, ax1 = plt.subplots(figsize=(5.0, 3.0))
    x = np.arange(len(rank))
    ax1.bar(x, rank["f1"], alpha=0.8, label="Macro-F1")
    ax1.set_ylabel("Mean test macro-F1")
    ax1.set_ylim(0, 1.05)
    ax1.set_xticks(x)
    ax1.set_xticklabels(rank["model"], rotation=45, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x, rank["mean_rank"], marker="o", linewidth=1.2, label="Mean rank")
    ax2.invert_yaxis()
    ax2.set_ylabel("Mean rank (lower is better)")
    ax2.yaxis.set_label_position("right")
    ax2.yaxis.tick_right()
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_linewidth(0.8)
    ax2.tick_params(axis="y", which="both", right=True, labelright=True, direction="out", width=0.8, length=4)
    ax1.set_title("Baseline models vs ensemble NN")
    save_fig(fig, MAIN_DIR / "model_compare")

"""
def plot_n_sweep():
    ns = pd.read_csv(CSV_DIR / "n_sweep.csv")

    # 01_train_eval.py writes task-level rows with columns such as
    # test_f1_macro, test_f1_macro_sd, gap_f1_macro. Older figure code
    # expected already-aggregated columns named f1, stability, and gap.
    # The following block makes both formats work.
    if "f1" not in ns.columns:
        required = ["N", "test_f1_macro", "gap_f1_macro", "test_f1_macro_sd"]
        missing = [c for c in required if c not in ns.columns]
        if missing:
            raise KeyError(
                f"n_sweep.csv is missing required columns {missing}. "
                f"Available columns: {list(ns.columns)}"
            )
        g = (
            ns.groupby("N", as_index=False)
            .agg(
                f1=("test_f1_macro", "mean"),
                f1_sd=("test_f1_macro", "std"),
                stability=("test_f1_macro_sd", "mean"),
                gap=("gap_f1_macro", "mean"),
            )
            .sort_values("N")
        )
        g.to_csv(CSV_DIR / "n_sweep_plot.csv", index=False)
    else:
        g = ns.copy().sort_values("N")
        if "f1_sd" not in g.columns:
            g["f1_sd"] = 0.0
        if "stability" not in g.columns and "test_f1_macro_sd" in g.columns:
            g["stability"] = g["test_f1_macro_sd"]
        if "gap" not in g.columns and "gap_f1_macro" in g.columns:
            g["gap"] = g["gap_f1_macro"]

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.errorbar(g["N"], g["f1"], yerr=g["f1_sd"], marker="o", linewidth=1.2, capsize=2)
    ax.set_xlabel("Ensemble size N")
    ax.set_ylabel("Mean test macro-F1")
    ax.set_title("Effect of ensemble size")
    ax.set_ylim(max(0, g["f1"].min() - 0.08), min(1.02, g["f1"].max() + 0.08))
    save_fig(fig, MAIN_DIR / "n_sweep")

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(g["N"], g["stability"], marker="o", linewidth=1.2, label="Stability SD")
    ax.plot(g["N"], g["gap"], marker="s", linewidth=1.2, label="Train-test gap")
    ax.set_xlabel("Ensemble size N")
    ax.set_ylabel("Value")
    ax.set_title("Stability and generalization gap")
    ax.legend(frameon=False)
    save_fig(fig, MAIN_DIR / "n_stability")
"""

def plot_eexp_all_summary():
    df = pd.read_csv(CSV_DIR / "eexp_all_metrics.csv")
    df = prepare_eexp_all_columns(df)
    df = df.sort_values("d_f1")
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.hlines(y, df["e_test_f1"], df["all_test_f1"], linewidth=1.2, color="#bdbdbd")
    ax.plot(df["e_test_f1"], y, "o", label="Eexp only", color="#8c8c8c")
    ax.plot(df["all_test_f1"], y, "o", label="All indexes", color="#2e73b8")
    ax.axvline(0.8, color="#b3b3b3", lw=1.0, ls="--", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(df["task"], fontsize=6.5)
    ax.set_xlabel("Held-out test macro-F1")
    ax.set_title("Added value of all mechanical indexes")
    ax.set_xlim(0, 1.05)
    ax.legend(frameon=False, loc="lower right")
    save_fig(fig, MAIN_DIR / "eexp_all")

    metric_cols = [
        ("d_acc", "Acc"), ("d_bacc", "BAcc"), ("d_prec", "Macro-P"),
        ("d_rec", "Macro-R"), ("d_f1", "Macro-F1"), ("d_auc", "AUC")
    ]
    mat = df.set_index("task_id")[[m for m, _ in metric_cols]]
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    im = ax.imshow(mat.values, aspect="auto", cmap="coolwarm", vmin=-0.5, vmax=0.5)
    ax.set_xticks(np.arange(len(metric_cols)))
    ax.set_xticklabels([lab for _, lab in metric_cols], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["task"], fontsize=6.5)
    ax.set_title("All indexes minus Eexp only")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Δ metric")
    save_fig(fig, MAIN_DIR / "eexp_all_delta")


def plot_shap_heatmap():
    wide = pd.read_csv(CSV_DIR / "shap_wide.csv")
    feature_cols = [c for c in wide.columns if c not in ["task_id", "task"]]
    mat = wide[feature_cols].to_numpy(float)
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    im = ax.imshow(mat, aspect="auto", cmap="Reds")
    ax.set_xticks(np.arange(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(wide)))
    ax.set_yticklabels(wide["task"], fontsize=6.5)
    ax.set_title("Task-wise SHAP feature importance")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Importance fraction")
    save_fig(fig, MAIN_DIR / "shap_heat")


def plot_confusion_each_task():
    conf = pd.read_csv(CSV_DIR / "conf_long.csv")
    for (fs, task_id, task), g in conf.groupby(["feature_set", "task_id", "task"]):
        labels = sorted(pd.unique(pd.concat([g["true"], g["pred"]], ignore_index=True)))
        mat = np.zeros((len(labels), len(labels)))
        count = np.zeros_like(mat)
        for _, r in g.iterrows():
            i = labels.index(r["true"])
            j = labels.index(r["pred"])
            mat[i, j] = r["row_norm"]
            count[i, j] = r["count"]
        fig, ax = plt.subplots(figsize=(2.8, 2.5))
        im = ax.imshow(mat, vmin=0, vmax=1, cmap=HEATMAP_CMAP)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(f"{task}\n{fs}")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{int(count[i,j])}\n({mat[i,j]:.2f})", ha="center", va="center", fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized")
        save_fig(fig, CONF_DIR / f"conf_{fs}_{task_id}")


def plot_metrics_each_task():
    df = ensure_metrics_bar()
    key = [
        ("acc", "Acc"), ("bacc", "BAcc"), ("prec", "Macro-P"),
        ("rec", "Macro-R"), ("f1", "Macro-F1"), ("auc", "AUC")
    ]
    palette = {
        ("Eexp", "train"): MET_COL_E_TRAIN,
        ("Eexp", "test"): MET_COL_E_TEST,
        ("All", "train"): MET_COL_A_TRAIN,
        ("All", "test"): MET_COL_A_TEST,
    }
    label_map = {
        ("Eexp", "train"): "Eexp train",
        ("Eexp", "test"): "Eexp test",
        ("All", "train"): "All train",
        ("All", "test"): "All test",
    }
    for (task_id, task), gtask in df.groupby(["task_id", "task"]):
        x = np.arange(len(key))
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        width = 0.18
        combos = [("Eexp", "train"), ("Eexp", "test"), ("All", "train"), ("All", "test")]
        for idx, combo in enumerate(combos):
            fs, split = combo
            vals, errs = [], []
            for m, lab in key:
                rr = gtask[(gtask["feature_set"] == fs) & (gtask["split"] == split) & (gtask["metric"] == m)]
                vals.append(float(rr["score"].iloc[0]) if len(rr) else np.nan)
                errs.append(float(rr["sd"].iloc[0]) if "sd" in rr.columns and len(rr) else 0.0)
            ax.bar(
                x + (idx - 1.5) * width, vals, width=width, yerr=errs, capsize=1.5,
                color=palette[combo], edgecolor="none", label=label_map[combo]
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in key], rotation=30, ha="right")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score")
        ax.set_title(task)
        ax.legend(frameon=False, ncols=2, fontsize=6.8)
        save_fig(fig, METRIC_DIR / f"metrics_{task_id}")


def plot_shap_each_task():
    shap = pd.read_csv(CSV_DIR / "shap_long.csv")
    for (task_id, task), g in shap.groupby(["task_id", "task"]):
        g = g.sort_values("fraction", ascending=True)
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        ax.barh(g["feature"], g["fraction"])
        ax.set_xlabel("SHAP importance fraction")
        ax.set_title(task)
        ax.set_xlim(0, max(0.05, g["fraction"].max() * 1.25))
        save_fig(fig, SHAP_DIR / f"shap_{task_id}")


def main():
    for p in [MAIN_DIR, CONF_DIR, METRIC_DIR, SHAP_DIR]:
        p.mkdir(parents=True, exist_ok=True)
    plot_model_compare()
 #   plot_n_sweep()
    plot_eexp_all_summary()
    plot_shap_heatmap()
    plot_confusion_each_task()
    plot_metrics_each_task()
    plot_shap_each_task()
    print("Done. Figures saved to:", FIG_DIR)


if __name__ == "__main__":
    main()
