from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

MODEL_PATH = Path("models/invoice_fraud_model.pkl")


def _build_pipeline() -> Pipeline:

    numeric_features = [
        "invoice_amount",
        "tax_amount",
        "line_items_count",
        "payment_terms",
        "invoice_age_days",
        "tax_rate",
        "amount_per_item"
    ]

    categorical_features = [
        "vendor_name",
        "currency"
    ]

    numeric_transformer = "passthrough"
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"   
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    return model


def train_model(df: pd.DataFrame) -> Dict[str, Any]:

    df = df.dropna(subset=["flagged_fraud"]).copy()

    df.fillna(
        {
            "vendor_name": "Unknown",
            "currency": "Unknown"
        },
        inplace=True
    )

    df["tax_rate"] = df["tax_amount"] / df["invoice_amount"]
    df["amount_per_item"] = df["invoice_amount"] / df["line_items_count"]

    df.replace([float("inf"), -float("inf")], None, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)

    feature_cols = [
        "vendor_name",
        "invoice_amount",
        "tax_amount",
        "line_items_count",
        "payment_terms",
        "currency",
        "invoice_age_days",
        "tax_rate",
        "amount_per_item"
    ]

    X = df[feature_cols]
    y = df["flagged_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = _build_pipeline()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metrics["model_path"] = str(MODEL_PATH)

    return metrics


def load_model() -> Pipeline:

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train it first."
        )

    return joblib.load(MODEL_PATH)


def predict_fraud(payload: dict, threshold: float = 0.3) -> Dict[str, Any]:

    model = load_model()

    df_input = pd.DataFrame([{
        "vendor_name": payload["vendor_name"],
        "invoice_amount": payload["invoice_amount"],
        "tax_amount": payload["tax_amount"],
        "line_items_count": payload["line_items_count"],
        "payment_terms": payload["payment_terms"],
        "currency": payload["currency"],
        "invoice_age_days": payload["invoice_age_days"],
    }])

    df_input["tax_rate"] = df_input["tax_amount"] / df_input["invoice_amount"]
    df_input["amount_per_item"] = (df_input["invoice_amount"] / df_input["line_items_count"])

    probability = model.predict_proba(df_input)[0][1]
    prediction = "Fraudulent" if probability >= threshold else "Normal"

    return {
        "fraud_probability": float(round(probability, 4)),
        "prediction": prediction
    }
