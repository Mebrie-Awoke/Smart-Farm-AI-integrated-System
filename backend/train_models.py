"""Train tabular SmartFarm models and save evaluation reports.

Dataset root defaults to backend/data/raw. Override with SMARTFARM_DATA_DIR.
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from dotenv import load_dotenv

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")
DATA_DIR = Path(os.getenv("SMARTFARM_DATA_DIR", BACKEND_DIR / "data" / "raw"))
MODEL_DIR = Path(os.getenv("SMARTFARM_MODEL_DIR", BACKEND_DIR))
RANDOM_STATE = 42
TEST_SIZE = 0.20


def save_pickle(value, filename: str):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with (MODEL_DIR / filename).open("wb") as file:
        pickle.dump(value, file)


def split_classifier(X, y):
    counts = pd.Series(y).value_counts()
    stratify = y if len(counts) > 1 and counts.min() >= 2 else None
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )


def evaluate_classifier(model, X_test, y_test, labels, name):
    predictions = model.predict(X_test)
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    result = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_avg": report["macro avg"],
        "weighted_avg": report["weighted avg"],
        "per_class": {
            str(key): value for key, value in report.items()
            if key not in {"accuracy", "macro avg", "weighted avg"}
        },
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
    }
    print(f"{name} test accuracy: {result['accuracy']:.4f}")
    return result


def train_fertilizer():
    path = DATA_DIR / "Soil" / "data_core.csv"
    df = pd.read_csv(path)
    required = [
        "Temparature", "Humidity", "Moisture", "Soil Type", "Crop Type",
        "Nitrogen", "Potassium", "Phosphorous", "Fertilizer Name",
    ]
    df = df.dropna(subset=required).copy()
    soil_encoder = LabelEncoder()
    crop_encoder = LabelEncoder()
    df["Soil Type"] = soil_encoder.fit_transform(df["Soil Type"].astype(str))
    df["Crop Type"] = crop_encoder.fit_transform(df["Crop Type"].astype(str))
    features = [
        "Temparature", "Humidity", "Moisture", "Soil Type", "Crop Type",
        "Nitrogen", "Potassium", "Phosphorous",
    ]
    X_train, X_test, y_train, y_test = split_classifier(df[features], df["Fertilizer Name"])
    model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced")
    model.fit(X_train, y_train)
    save_pickle(model, "fertilizer_model.pkl")
    save_pickle(soil_encoder, "le_soil.pkl")
    save_pickle(crop_encoder, "le_crop.pkl")
    return evaluate_classifier(model, X_test, y_test, sorted(df["Fertilizer Name"].unique()), "Fertilizer")


def train_crop_recommendation():
    path = DATA_DIR / "Crop Recommendation" / "crop_remmendation_dataset.csv"
    df = pd.read_csv(path)
    features = ["N", "P", "K", "Soil_pH", "Soil_Moisture", "Temperature", "Humidity", "Rainfall"]
    df = df.dropna(subset=features + ["Recommended_Crop"]).copy()
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["Recommended_Crop"].astype(str))
    X_train, X_test, y_train, y_test = split_classifier(df[features], y)
    model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced")
    model.fit(X_train, y_train)
    save_pickle(model, "crop_recommendation_model.pkl")
    save_pickle(encoder, "le_rec_crop.pkl")
    return evaluate_classifier(model, X_test, y_test, list(range(len(encoder.classes_))), "Crop recommendation")


def train_yield():
    path = DATA_DIR / "Crop Recommendation" / "crop_yield_data.csv"
    df = pd.read_csv(path)
    features = ["rainfall_mm", "soil_quality_index", "farm_size_hectares", "sunlight_hours", "fertilizer_kg"]
    df = df.dropna(subset=features + ["crop_yield"]).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df["crop_yield"], test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    result = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }
    save_pickle(model, "yield_model.pkl")
    print(f"Yield test MAE: {result['mae']:.4f}; RMSE: {result['rmse']:.4f}; R2: {result['r2']:.4f}")
    return result


def main():
    reports = {}
    jobs = [
        ("fertilizer", train_fertilizer),
        ("crop_recommendation", train_crop_recommendation),
        ("yield_prediction", train_yield),
    ]
    for name, train in jobs:
        try:
            reports[name] = {"status": "completed", "metrics": train()}
        except Exception as exc:
            reports[name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"{name} training failed: {exc}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with (MODEL_DIR / "tabular_model_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "random_state": RANDOM_STATE,
                "test_size": TEST_SIZE,
                "scikit_learn_version": sklearn.__version__,
                "models": reports,
                "note": "Metrics are from held-out test splits created during this training run.",
            },
            file,
            indent=2,
        )
    if any(item["status"] == "failed" for item in reports.values()):
        raise SystemExit("One or more model training jobs failed. See tabular_model_metrics.json.")


if __name__ == "__main__":
    main()
