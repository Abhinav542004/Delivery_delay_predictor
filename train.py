"""Train and evaluate delivery delay prediction models."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["distance_km", "weight_kg", "order_value_inr"]
CATEGORICAL_FEATURES = [
    "courier_partner",
    "origin_hub",
    "payment_mode",
    "weather_condition",
]
TARGET_COLUMN = "is_delayed"


def build_pipeline(classifier) -> Pipeline:
    """Create a preprocessing and classification pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def main() -> None:
    """Load shipment data, compare models, and save the best pipeline."""
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "shipments.csv"
    model_path = base_dir / "models" / "delay_pipeline.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        ),
    }

    best_name = ""
    best_pipeline = None
    best_roc_auc = -1.0
    best_metrics = {}

    for name, estimator in candidates.items():
        pipeline = build_pipeline(estimator)
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        print(
            f"{name}: Accuracy={acc:.4f}, F1-score={f1:.4f}, ROC-AUC={roc_auc:.4f}"
        )

        if roc_auc > best_roc_auc:
            best_roc_auc = roc_auc
            best_name = name
            best_pipeline = pipeline
            best_metrics = {
                "model_name": name,
                "accuracy": round(float(acc), 4),
                "f1_score": round(float(f1), 4),
                "roc_auc": round(float(roc_auc), 4),
                "confusion_matrix": cm.tolist(),
            }

    metrics_path = base_dir / "models" / "metrics.json"
    joblib.dump(best_pipeline, model_path)
    metrics_path.write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    print(f"Saved best model ({best_name}, ROC-AUC={best_roc_auc:.4f}) to {model_path}")
    print(f"Saved test metrics to {metrics_path}")


if __name__ == "__main__":
    main()
