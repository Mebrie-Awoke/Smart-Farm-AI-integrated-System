"""Train tabular SmartFarm models from the committed project's source datasets."""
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


def configured_path(name: str, default: Path) -> Path:
    value = Path(os.getenv(name, str(default)))
    return value.resolve() if value.is_absolute() else (BACKEND_DIR / value).resolve()


DEFAULT_DATA_DIR = BACKEND_DIR / "Datasets"
DATA_DIR = configured_path("SMARTFARM_DATA_DIR", DEFAULT_DATA_DIR)
if not DATA_DIR.is_dir() and DEFAULT_DATA_DIR.is_dir():
    print(f"Configured data directory is unavailable; using {DEFAULT_DATA_DIR}.")
    DATA_DIR = DEFAULT_DATA_DIR
MODEL_DIR = configured_path("SMARTFARM_MODEL_DIR", BACKEND_DIR)
RANDOM_STATE = 42
TEST_SIZE = 0.20


def save_pickle(value, filename: str):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with (MODEL_DIR / filename).open("wb") as file:
        pickle.dump(value, file)


def dataset_file(filename: str) -> Path:
    candidates = [DATA_DIR / filename, DEFAULT_DATA_DIR / filename]
    for candidate in dict.fromkeys(candidates):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Dataset file {filename!r} was not found under {DATA_DIR} or {DEFAULT_DATA_DIR}."
    )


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
    path = dataset_file("Fertilizer Prediction.csv")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    required = [
        "Temparature", "Humidity", "Moisture", "Soil Type", "Crop Type",
        "Nitrogen", "Potassium", "Phosphorous", "Fertilizer Name",
    ]
    df = df.dropna(subset=required).copy()
    numeric_features = [
        "Temparature", "Humidity", "Moisture", "Nitrogen", "Potassium", "Phosphorous",
    ]
    for column in numeric_features:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=numeric_features)
    soil_encoder = LabelEncoder()
    crop_encoder = LabelEncoder()
    df["Soil Type"] = soil_encoder.fit_transform(df["Soil Type"].astype(str))
    df["Crop Type"] = crop_encoder.fit_transform(df["Crop Type"].astype(str))
    features = [
        "Temparature", "Humidity", "Moisture", "Soil Type", "Crop Type",
        "Nitrogen", "Potassium", "Phosphorous",
    ]
    X_train, X_test, y_train, y_test = split_classifier(
        df[features].to_numpy(dtype=float), df["Fertilizer Name"].to_numpy()
    )
    model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced")
    model.fit(X_train, y_train)
    save_pickle(model, "fertilizer_model.pkl")
    save_pickle(soil_encoder, "le_soil.pkl")
    save_pickle(crop_encoder, "le_crop.pkl")
    return evaluate_classifier(model, X_test, y_test, sorted(df["Fertilizer Name"].unique()), "Fertilizer")


def train_crop_recommendation():
    path = dataset_file("Crop_recommendation.csv")
    df = pd.read_csv(path)
    features = ["N", "P", "K", "ph", "temperature", "humidity", "rainfall"]
    df = df.dropna(subset=features + ["label"]).copy()
    for column in features:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=features)
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"].astype(str))
    X_train, X_test, y_train, y_test = split_classifier(
        df[features].to_numpy(dtype=float), y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced")
    model.fit(X_train, y_train)
    save_pickle(model, "crop_recommendation_model.pkl")
    save_pickle(encoder, "le_rec_crop.pkl")
    return evaluate_classifier(model, X_test, y_test, list(range(len(encoder.classes_))), "Crop recommendation")


def train_yield():
    existing_model = MODEL_DIR / "yield_model.pkl"
    candidates = [
        DATA_DIR / "Crop Recommendation" / "crop_yield_data.csv",
        DATA_DIR / "crop_yield_data.csv",
        DEFAULT_DATA_DIR / "Crop Recommendation" / "crop_yield_data.csv",
        DEFAULT_DATA_DIR / "crop_yield_data.csv",
    ]
    path = next((candidate for candidate in dict.fromkeys(candidates) if candidate.is_file()), None)
    if path is None:
        if not existing_model.is_file():
            raise FileNotFoundError(
                "No compatible yield-training CSV or existing yield_model.pkl is available."
            )
        return {
            "status": "retained_existing",
            "reason": "No yield dataset with the existing API's five input fields was supplied; the available 2024 dataset lacks farm size and fertilizer quantity.",
        }

    df = pd.read_csv(path)
    features = ["rainfall", "soil_quality", "farm_size", "sunlight", "fertilizer_amount"]
    target = "crop_yield"
    missing = [column for column in features + [target] if column not in df.columns]
    if missing:
        if not existing_model.is_file():
            raise FileNotFoundError(
                f"{path.name} is incompatible and the existing yield_model.pkl is missing."
            )
        return {
            "status": "retained_existing",
            "reason": (
                f"{path.name} is incompatible with the existing prediction form; "
                f"missing columns: {', '.join(missing)}. Existing yield model was retained."
            ),
        }
    df = df.dropna(subset=features + [target]).copy()
    for column in features + [target]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=features + [target])
    X_train, X_test, y_train, y_test = train_test_split(
        df[features].to_numpy(dtype=float), df[target].to_numpy(dtype=float),
        test_size=TEST_SIZE, random_state=RANDOM_STATE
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
    model_contracts = {
        "fertilizer": {
            "features": ["Temparature", "Humidity", "Moisture", "Soil Type", "Crop Type", "Nitrogen", "Potassium", "Phosphorous"],
            "target": "Fertilizer Name",
            "dataset": "Fertilizer Prediction.csv",
        },
        "crop_recommendation": {
            "features": ["N", "P", "K", "ph", "temperature", "humidity", "rainfall"],
            "target": "label",
            "dataset": "Crop_recommendation.csv",
        },
        "yield_prediction": {
            "features": ["rainfall", "soil_quality", "farm_size", "sunlight", "fertilizer_amount"],
            "target": "crop_yield",
            "dataset": "crop_yield_data.csv",
            "note": "The supplied Smart_Farming_Crop_Yield_2024.csv lacks farm size and fertilizer quantity, so the existing yield model is retained rather than retrained on unrelated columns.",
        },
    }
    jobs = [
        ("fertilizer", train_fertilizer),
        ("crop_recommendation", train_crop_recommendation),
        ("yield_prediction", train_yield),
    ]
    for name, train in jobs:
        try:
            result = train()
            if isinstance(result, dict) and result.get("status") == "retained_existing":
                reports[name] = result
                print(f"{name} model retained: {result['reason']}")
            else:
                reports[name] = {"status": "completed", "metrics": result}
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
                "note": "Metrics are from held-out splits for models trained in this run; retained models are identified by their status.",
            },
            file,
            indent=2,
        )
    (MODEL_DIR / "tabular_model_metadata.json").write_text(
        json.dumps(
            {
                "model_version": "2.0",
                "scikit_learn_version": sklearn.__version__,
                "models": model_contracts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if any(item["status"] == "failed" for item in reports.values()):
        raise SystemExit("One or more model training jobs failed. See tabular_model_metrics.json.")


if __name__ == "__main__":
    main()
