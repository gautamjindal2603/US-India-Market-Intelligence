"""Train and evaluate the US-India Nifty opening-direction models.

Evaluation design:
- Sort observations chronologically.
- Reserve the latest 20% as a final holdout test set.
- Use expanding-window TimeSeriesSplit only on the earlier 80% to select a model.
- Never shuffle observations.
- Exclude target-derived columns (nifty_gap and nifty_ret) from predictors.
"""
from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "us_india_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
required = {"india_date", "nifty_up"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

df["india_date"] = pd.to_datetime(df["india_date"], errors="coerce")
df = df.dropna(subset=["india_date", "nifty_up"]).sort_values("india_date").reset_index(drop=True)
df["nifty_up"] = df["nifty_up"].astype(int)

# Exclude dates, target, and same-day outcomes to prevent target leakage.
excluded = {"india_date", "us_date", "nifty_up", "nifty_gap", "nifty_ret"}
features = [c for c in df.columns if c not in excluded]
X = df[features].apply(pd.to_numeric, errors="coerce")
y = df["nifty_up"]

if len(df) < 100:
    raise ValueError("Dataset is too small for the selected time-series evaluation design.")
if y.nunique() != 2:
    raise ValueError("Target nifty_up must contain both classes 0 and 1.")

# Keep the most recent 20% completely untouched until final evaluation.
holdout_start = int(len(df) * 0.80)
X_dev, X_test = X.iloc[:holdout_start], X.iloc[holdout_start:]
y_dev, y_test = y.iloc[:holdout_start], y.iloc[holdout_start:]

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))
    ]),
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(max_depth=4, min_samples_leaf=20,
                                          class_weight="balanced", random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=400, max_depth=5,
                                         min_samples_leaf=15, class_weight="balanced",
                                         random_state=42, n_jobs=-1))
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingClassifier(n_estimators=100, learning_rate=0.03,
                                               max_depth=2, min_samples_leaf=15,
                                               random_state=42))
    ])
}

# Cross-validation is performed only within the development period.
tscv = TimeSeriesSplit(n_splits=5)
cv_rows = []
scoring = {"balanced_accuracy": "balanced_accuracy", "f1": "f1", "roc_auc": "roc_auc"}
for name, estimator in models.items():
    scores = cross_validate(estimator, X_dev, y_dev, cv=tscv, scoring=scoring,
                            return_train_score=False, error_score="raise")
    cv_rows.append({
        "Model": name,
        "CV Balanced Accuracy": float(np.mean(scores["test_balanced_accuracy"])),
        "CV F1": float(np.mean(scores["test_f1"])),
        "CV ROC-AUC": float(np.mean(scores["test_roc_auc"]))
    })

cv_table = pd.DataFrame(cv_rows).sort_values(
    ["CV Balanced Accuracy", "CV F1"], ascending=False
).reset_index(drop=True)
best_name = cv_table.loc[0, "Model"]
best_model = clone(models[best_name])
best_model.fit(X_dev, y_dev)

# One final evaluation on the unseen latest 20%.
pred = best_model.predict(X_test)
proba = best_model.predict_proba(X_test)[:, 1]
test_metrics = {
    "model_name": best_name,
    "rows_total": int(len(df)),
    "development_rows": int(len(X_dev)),
    "holdout_rows": int(len(X_test)),
    "holdout_start_date": str(df.loc[holdout_start, "india_date"].date()),
    "holdout_end_date": str(df["india_date"].iloc[-1].date()),
    "accuracy": float(accuracy_score(y_test, pred)),
    "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
    "precision_up": float(precision_score(y_test, pred, zero_division=0)),
    "recall_up": float(recall_score(y_test, pred, zero_division=0)),
    "f1_up": float(f1_score(y_test, pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, proba)),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    "classification_report": classification_report(
        y_test, pred, target_names=["DOWN", "UP"], output_dict=True, zero_division=0
    ),
    "features": features
}

# Majority-class baseline on the same holdout.
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_dev, y_dev)
dummy_pred = dummy.predict(X_test)
test_metrics["majority_baseline_accuracy"] = float(accuracy_score(y_test, dummy_pred))
test_metrics["majority_baseline_balanced_accuracy"] = float(
    balanced_accuracy_score(y_test, dummy_pred)
)

# Simple S&P sign heuristic for context (not an ML model).
if "sp500_chg" in X_test:
    heuristic_pred = (X_test["sp500_chg"].fillna(0) >= 0).astype(int)
    test_metrics["sp500_sign_baseline_accuracy"] = float(
        accuracy_score(y_test, heuristic_pred)
    )

# Save artifacts used by the dashboard and report.
joblib.dump({"model": best_model, "features": features, "model_name": best_name},
            MODEL_DIR / "best_model.pkl")
cv_table.to_csv(MODEL_DIR / "model_metrics.csv", index=False)
with open(MODEL_DIR / "model_evaluation.json", "w", encoding="utf-8") as f:
    json.dump(test_metrics, f, indent=2)

predictions = pd.DataFrame({
    "india_date": df["india_date"].iloc[holdout_start:].dt.strftime("%Y-%m-%d").values,
    "actual": y_test.values,
    "predicted": pred,
    "probability_up": proba
})
predictions.to_csv(MODEL_DIR / "holdout_predictions.csv", index=False)

print("\nTIME-SERIES CROSS-VALIDATION (development data only)")
print(cv_table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print(f"\nSelected model: {best_name}")
print(f"Final holdout period: {test_metrics['holdout_start_date']} to {test_metrics['holdout_end_date']}")
print(f"Final holdout accuracy: {test_metrics['accuracy']:.3f}")
print(f"Final holdout balanced accuracy: {test_metrics['balanced_accuracy']:.3f}")
print(f"Majority baseline accuracy: {test_metrics['majority_baseline_accuracy']:.3f}")
print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
print(np.array(test_metrics["confusion_matrix"]))
print("\nClassification report:")
print(classification_report(y_test, pred, target_names=["DOWN", "UP"], zero_division=0))
print("\nSaved model and evaluation files in the models/ folder.")
