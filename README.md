# Evaluation and Decision Tree — Sheet 5 Mini-Lab

## Folder contents
- `decision_tree_evaluation.py` — independent task using scikit-learn Wine data.
- `walkthrough_reproduction/walkthrough.py` — separate walkthrough-style reproduction. **Important:** the exact Sheet 3 code/input was not included with the assignment text shared here. Replace this clearly marked illustrative sample with the exact Sheet 3 sample to claim an exact reproduction.
- `outputs/actual_output.txt` — actual console output from the independent task.
- `outputs/metrics.json` — machine-readable summary of the run.

## Requirements
- Python 3.9+
- scikit-learn
- NumPy

Install:
```bash
python -m pip install -r requirements.txt
```

Run the independent task:
```bash
python decision_tree_evaluation.py
```

Run the separate walkthrough folder:
```bash
python walkthrough_reproduction/walkthrough.py
```

## Data provenance
The classification data comes from `sklearn.datasets.load_wine`, a built-in scikit-learn dataset (178 rows, 13 numeric features, 3 wine classes). No external dataset download is required.
The regression example uses five self-created numeric actual/predicted values included in the source file.

## Split strategy and settings
A stratified split creates 60% training, 20% development, and 20% held-out test partitions (random state 42). Stratification preserves approximate class proportions. Decision trees do not require feature scaling, so no scaler is used. Five-fold `StratifiedKFold` is used for training-partition model comparison and the depth/minimum-leaf grid.

## Model selection and test-set policy
Depths 1, 3, and 5 are compared using training-partition cross-validation and macro F1. A small grid searches `max_depth` and `min_samples_leaf` using training folds. The selected model is checked on the development partition, then evaluated once on the held-out test partition. The test set is not a tuning dataset: repeatedly selecting settings based on test results would make the reported test score optimistically biased.

## Boundary and regression checks
The independent script also reports a separate numeric regression example using MAE, RMSE, and R². For a basic boundary check, the walkthrough accepts one sample and multiple samples; extend with empty-input and duplicate-input tests if your Sheet 3 function defines those behaviors. A classifier cannot predict an empty batch in scikit-learn; validate empty input explicitly before calling `predict`.

## Key observations
See `outputs/actual_output.txt` for the run-specific metrics, confusion matrix, per-class scores, and an example class error. In general, a depth-1 tree may underfit, while an unrestricted tree may achieve very high training performance but generalize less well. Macro F1 weights all three classes equally.

## Reproducibility
The random state is fixed at 42. The script writes fresh output files under `outputs/` each time it runs.
