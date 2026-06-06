# -*- coding: utf-8 -*-
"""
predict.py

Use a saved ensemble NN model to predict labels for new samples.

Example:
python code/predict.py \
  --model models/All_T_12_CF_IF_LP.pkl \
  --input new_samples.csv \
  --output pred.csv

The input CSV must contain the feature columns required by the selected model.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from ml_core import load_final_ensemble, predict_saved_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to saved .pkl model file")
    ap.add_argument("--input", required=True, help="Input CSV containing required feature columns")
    ap.add_argument("--output", required=True, help="Output CSV for predictions")
    args = ap.parse_args()

    model = load_final_ensemble(args.model)
    df = pd.read_csv(args.input)
    missing = [c for c in model["feature_cols"] if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required feature columns: {missing}")
    pred = predict_saved_model(model, df)
    pred.to_csv(args.output, index=False)
    print(f"Saved predictions to: {args.output}")
    print(f"Task: {model['task_name']}")
    print(f"Classes: {model['class_names']}")


if __name__ == "__main__":
    main()
