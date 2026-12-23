"""Decision-tree evaluation mini-lab using scikit-learn's Wine dataset."""
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    f1_score, precision_recall_fscore_support,
    mean_absolute_error, mean_squared_error, r2_score
)

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

def main():
    wine = load_wine()
    X, y = wine.data, wine.target
    names = list(wine.target_names)

    # Stratified 60/20/20 split: preserve class proportions in every partition.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    lines = []
    lines.append("DECISION TREE EVALUATION — WINE DATASET")
    lines.append(f"Dataset: sklearn load_wine | rows={len(y)} | features={X.shape[1]}")
    lines.append("Split: stratified 60% train / 20% development / 20% test; random_state=42")
    lines.append(f"Partition sizes: train={len(y_train)}, development={len(y_dev)}, test={len(y_test)}")
    lines.append(f"Class names: {names}")
    lines.append("")

    # Compare required depths on training folds.
    lines.append("1) DEPTH COMPARISON (5-fold stratified CV on training partition)")
    depth_scores = {}
    for depth in (1, 3, 5):
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
        depth_scores[depth] = float(scores.mean())
        lines.append(f"depth={depth}: fold macro-F1={np.round(scores, 4).tolist()}, mean={scores.mean():.4f}")
    lines.append("")

    # Train shallow and unrestricted trees; compare train and development performance.
    lines.append("2) SHALLOW VS UNRESTRICTED TREE")
    for label, model in [
        ("shallow depth=1", DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)),
        ("unrestricted", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ]:
        model.fit(X_train, y_train)
        tr = f1_score(y_train, model.predict(X_train), average="macro")
        dv = f1_score(y_dev, model.predict(X_dev), average="macro")
        lines.append(f"{label}: train macro-F1={tr:.4f}, development macro-F1={dv:.4f}")
    lines.append("")

    # Small depth/leaf-size grid, selected using stratified folds from training data.
    # The development set is used to compare the chosen candidate against the baseline;
    # the test set remains untouched until final evaluation.
    lines.append("3) DEPTH / MINIMUM-LEAF GRID (5-fold stratified CV on training partition)")
    param_grid = {
        "max_depth": [1, 2, 3, 4, 5, None],
        "min_samples_leaf": [1, 2, 4]
    }
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=param_grid, scoring="f1_macro", cv=cv, n_jobs=-1,
        refit=True
    )
    search.fit(X_train, y_train)
    lines.append(f"Best parameters: {search.best_params_}")
    lines.append(f"Best training-CV macro-F1: {search.best_score_:.4f}")
    best_model = search.best_estimator_
    dev_pred = best_model.predict(X_dev)
    lines.append(f"Selected model development macro-F1: {f1_score(y_dev, dev_pred, average='macro'):.4f}")
    lines.append("")

    # Final one-time held-out test evaluation.
    test_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2])
    macro_f1 = f1_score(y_test, test_pred, average="macro")
    lines.append("4) FINAL HELD-OUT TEST RESULTS")
    lines.append("Confusion matrix (rows=actual, columns=predicted; order=class 0, 1, 2):")
    lines.append(np.array2string(cm))
    lines.append(f"Accuracy: {accuracy_score(y_test, test_pred):.4f}")
    lines.append(f"Macro F1: {macro_f1:.4f}")
    lines.append("Per-class precision / recall / F1 / support:")
    report = classification_report(y_test, test_pred, target_names=names, digits=4, zero_division=0)
    lines.append(report)

    # Explain one actual error if any; otherwise explicitly report no errors.
    mistakes = np.flatnonzero(test_pred != y_test)
    lines.append("5) EXAMPLE CLASS ERROR")
    if len(mistakes):
        i = int(mistakes[0])
        lines.append(
            f"Test example at held-out index {i}: actual={names[int(y_test[i])]}, "
            f"predicted={names[int(test_pred[i])]}. A decision tree makes threshold-based "
            "feature splits; overlapping chemical measurements can place a sample on the "
            "same path as another class. This is a model error, not proof that the true label is wrong."
        )
    else:
        lines.append("No misclassified test examples occurred, so there is no class error to inspect.")

    # Separate regression example: small, self-created numeric values.
    actual = np.array([3.0, 5.0, 7.0, 9.0, 11.0])
    predicted = np.array([2.5, 5.5, 6.0, 10.0, 10.0])
    lines.append("")
    lines.append("6) SEPARATE REGRESSION METRICS (synthetic numeric example)")
    lines.append(f"Actual: {actual.tolist()}")
    lines.append(f"Predicted: {predicted.tolist()}")
    lines.append(f"MAE: {mean_absolute_error(actual, predicted):.4f}")
    lines.append(f"RMSE: {np.sqrt(mean_squared_error(actual, predicted)):.4f}")
    lines.append(f"R2: {r2_score(actual, predicted):.4f}")
    lines.append("")
    lines.append("OBSERVATIONS")
    lines.append("- A very shallow tree can underfit; an unrestricted tree can memorize training examples.")
    lines.append("- Macro F1 gives each class equal weight, which is useful when class counts differ.")
    lines.append("- The test partition is held back for a final unbiased estimate; tuning against it would leak test information.")

    output = "\n".join(lines)
    (OUT / "actual_output.txt").write_text(output, encoding="utf-8")
    results = {
        "split": {"train": len(y_train), "development": len(y_dev), "test": len(y_test)},
        "depth_cv_macro_f1": depth_scores,
        "best_params": search.best_params_,
        "best_cv_macro_f1": float(search.best_score_),
        "test_macro_f1": float(macro_f1),
        "test_confusion_matrix": cm.tolist(),
        "test_accuracy": float(accuracy_score(y_test, test_pred))
    }
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(output)

if __name__ == "__main__":
    main()
