# Models folder

This folder contains final full-data ensemble softmax NN models for direct prediction. Each `.pkl` file is named as:

```text
<FeatureSet>_<TaskID>.pkl
```

where `<FeatureSet>` is either `Eexp` or `All`. Examples:

- `Eexp_T_12_CF_IF.pkl`: Eexp-only model for 12w CF vs IF.
- `All_T_20_CF_IF_LP.pkl`: all-index model for 20w CF vs IF vs LP.

## Model architecture

- Ensemble size: `N = 10` independent subnetworks.
- Each subnetwork: one hidden layer with 8 ReLU units and a softmax output layer.
- Loss during training: class-weighted cross-entropy with L2 regularization.
- Preprocessing stored inside each model: median imputation, log transform of mechanical-scale variables, and standardization.

## How to predict new samples

Use `code/predict.py`. Example for an all-index model:

```bash
python code/predict.py \
  --model models/All_T_12_CF_IF_LP.pkl \
  --input data/example_input_all.csv \
  --output pred_all.csv
```

Example for an Eexp-only model:

```bash
python code/predict.py \
  --model models/Eexp_T_12_CF_IF.pkl \
  --input data/example_input_eexp.csv \
  --output pred_eexp.csv
```

The output CSV contains the predicted label and class probabilities. The input CSV must include all feature columns required by the selected model.

## Model index

See `csv/model_index.csv` for all model files, corresponding tasks, feature columns, class labels, and architecture settings.
