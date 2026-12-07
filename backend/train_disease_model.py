"""Train a v3 plant-disease classifier with staged MobileNetV2 fine-tuning.

The v3 model is saved as a candidate by default. It never overwrites v2 or becomes
the production model unless DISEASE_PROMOTE_V3=true is explicitly supplied after
reviewing the independent test report.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from dotenv import load_dotenv
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")


def configured_path(name: str, default: Path) -> Path:
    value = Path(os.getenv(name, str(default)))
    return value.resolve() if value.is_absolute() else (BACKEND_DIR / value).resolve()


DEFAULT_DATA_DIR = (
    BACKEND_DIR / "Datasets" / "archive" / "New Plant Diseases Dataset(Augmented)"
    / "New Plant Diseases Dataset(Augmented)"
)
DATA_DIR = configured_path("SMARTFARM_DISEASE_DATA_DIR", DEFAULT_DATA_DIR)
MODEL_DIR = configured_path("SMARTFARM_MODEL_DIR", BACKEND_DIR)
IMAGE_SIZE = (224, 224)
BATCH_SIZE = int(os.getenv("DISEASE_BATCH_SIZE", "32"))
HEAD_EPOCHS = int(os.getenv("DISEASE_HEAD_EPOCHS", "12"))
FINE_TUNE_EPOCHS = int(os.getenv("DISEASE_FINE_TUNE_EPOCHS", "10"))
MAX_SAMPLES_PER_CLASS = int(os.getenv("DISEASE_MAX_SAMPLES_PER_CLASS", "0"))
FINE_TUNE_LAYERS = int(os.getenv("DISEASE_FINE_TUNE_LAYERS", "30"))
PROMOTE_V3 = os.getenv("DISEASE_PROMOTE_V3", "false").strip().lower() in {"1", "true", "yes"}
SEED = 42
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".ppm", ".tif", ".tiff"}

for name, value in {
    "DISEASE_BATCH_SIZE": BATCH_SIZE,
    "DISEASE_HEAD_EPOCHS": HEAD_EPOCHS,
    "DISEASE_FINE_TUNE_EPOCHS": FINE_TUNE_EPOCHS,
    "DISEASE_FINE_TUNE_LAYERS": FINE_TUNE_LAYERS,
}.items():
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
if MAX_SAMPLES_PER_CLASS < 0:
    raise ValueError("DISEASE_MAX_SAMPLES_PER_CLASS cannot be negative.")


def find_split(root: Path, names: tuple[str, ...]) -> Path | None:
    return next((root / name for name in names if (root / name).is_dir()), None)


def dataset_frame(directory: Path):
    class_names = sorted(path.name for path in directory.iterdir() if path.is_dir())
    if not class_names:
        raise ValueError(f"No class folders found under {directory}.")
    rows = []
    for class_name in class_names:
        files = sorted(
            path for path in (directory / class_name).rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"No supported images found for class {class_name!r}.")
        if MAX_SAMPLES_PER_CLASS and len(files) > MAX_SAMPLES_PER_CLASS:
            indices = np.linspace(0, len(files) - 1, num=MAX_SAMPLES_PER_CLASS, dtype=int)
            files = [files[index] for index in indices]
        rows.extend({"filename": str(path), "class_name": class_name} for path in files)
    return rows, class_names


def build_generators():
    train_dir = find_split(DATA_DIR, ("Train", "train"))
    validation_dir = find_split(DATA_DIR, ("Validation", "validation", "valid"))
    test_dir = find_split(DATA_DIR, ("Test", "test"))
    if train_dir is None or validation_dir is None:
        raise FileNotFoundError(
            f"Expected Train/train and Validation/valid directories under {DATA_DIR}."
        )

    # Apply realistic transformations only to training images. MobileNetV2
    # preprocessing is applied after the image transformations.
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.12,
        height_shift_range=0.12,
        shear_range=0.10,
        zoom_range=0.15,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=(0.80, 1.20),
        fill_mode="nearest",
    )
    evaluation_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_rows, train_classes = dataset_frame(train_dir)
    validation_rows, validation_classes = dataset_frame(validation_dir)
    if train_classes != validation_classes:
        raise ValueError("Train and Validation folders must contain identical class names.")

    common = {
        "x_col": "filename",
        "y_col": "class_name",
        "classes": train_classes,
        "target_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "class_mode": "categorical",
    }
    train = train_datagen.flow_from_dataframe(
        dataframe=pd.DataFrame(train_rows), **common, shuffle=True, seed=SEED
    )
    validation = evaluation_datagen.flow_from_dataframe(
        dataframe=pd.DataFrame(validation_rows), **common, shuffle=False
    )
    if train.samples == 0 or validation.samples == 0:
        raise ValueError("Train and Validation directories must each contain images.")

    test = None
    if test_dir is not None:
        test_rows, test_classes = dataset_frame(test_dir)
        if train_classes != test_classes:
            raise ValueError("Test folders must contain exactly the same classes as Train.")
        test = evaluation_datagen.flow_from_dataframe(
            dataframe=pd.DataFrame(test_rows), **common, shuffle=False
        )
        if test.class_indices != train.class_indices or test.samples == 0:
            raise ValueError("Test must contain images for exactly the same classes as Train.")

    if train.class_indices != validation.class_indices:
        raise ValueError("Train and Validation class mappings do not match.")
    if len(train.class_indices) < 2:
        raise ValueError("At least two disease classes are required.")
    return train, validation, test


def build_model(number_of_classes: int) -> tuple[Model, Model]:
    backbone = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3),
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    # ImageDataGenerator applies augmentation and MobileNetV2 preprocessing once.
    x = backbone(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.35)(x)
    outputs = Dense(number_of_classes, activation="softmax")(x)
    model = Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, backbone


def evaluate_split(model, generator):
    generator.reset()
    probabilities = model.predict(generator, verbose=1)
    predicted = np.argmax(probabilities, axis=1)
    actual = generator.classes
    class_names = list(generator.class_indices.keys())
    class_ids = list(range(len(class_names)))
    report = classification_report(
        actual, predicted, labels=class_ids, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=class_ids)
    return report, matrix, len(actual)


def save_evaluation(report, matrix, split_name: str):
    with (MODEL_DIR / f"disease_v3_{split_name}_report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    np.savetxt(
        MODEL_DIR / f"disease_v3_{split_name}_confusion_matrix.csv",
        matrix, delimiter=",", fmt="%d",
    )


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    train, validation, test = build_generators()

    labels = np.asarray(train.classes)
    class_ids = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=class_ids, y=labels)
    class_weights = {int(class_id): float(weight) for class_id, weight in zip(class_ids, weights)}

    model, backbone = build_model(len(train.class_indices))
    candidate_path = MODEL_DIR / "disease_model_v3_candidate.keras"
    checkpoint = MODEL_DIR / "disease_model_v3_best.keras"
    callbacks = [
        ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7, verbose=1),
    ]

    print("\nStage 1/2: training the new classification head with MobileNetV2 frozen.")
    head_history = model.fit(
        train, validation_data=validation, epochs=HEAD_EPOCHS,
        callbacks=callbacks, class_weight=class_weights,
    )

    print("\nStage 2/2: fine-tuning the final MobileNetV2 layers.")
    backbone.trainable = True
    for layer in backbone.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    # Batch normalization statistics remain stable on a comparatively small dataset.
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    # Keep the best checkpoint from either phase: fine-tuning must beat the
    # head-only validation loss before it can replace the saved checkpoint.
    best_head_val_loss = min(head_history.history.get("val_loss", [float("inf")]))
    fine_tune_callbacks = [
        ModelCheckpoint(
            str(checkpoint), monitor="val_loss", save_best_only=True,
            initial_value_threshold=best_head_val_loss, verbose=1,
        ),
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7, verbose=1),
    ]
    fine_history = model.fit(
        train, validation_data=validation, epochs=FINE_TUNE_EPOCHS,
        callbacks=fine_tune_callbacks, class_weight=class_weights,
    )

    # Evaluate the best checkpoint, not merely the final epoch.
    model = tf.keras.models.load_model(checkpoint)
    validation_report, validation_matrix, validation_samples = evaluate_split(model, validation)
    save_evaluation(validation_report, validation_matrix, "validation")

    test_report = None
    test_samples = 0
    if test is not None:
        test_report, test_matrix, test_samples = evaluate_split(model, test)
        save_evaluation(test_report, test_matrix, "test")

    model.save(candidate_path)
    classes_path = MODEL_DIR / "class_indices_v3.json"
    classes_path.write_text(json.dumps(train.class_indices, indent=2), encoding="utf-8")

    metadata = {
        "model_name": "MobileNetV2 fine-tuned plant disease classifier",
        "model_version": "3.0-candidate",
        "tensorflow_version": tf.__version__,
        "model_file": candidate_path.name,
        "class_mapping_file": classes_path.name,
        "preprocessing": "mobilenet_v2",
        "input_size": list(IMAGE_SIZE),
        "training_samples": int(train.samples),
        "validation_samples": int(validation_samples),
        "test_samples": int(test_samples),
        "head_epochs_completed": len(head_history.epoch),
        "fine_tune_epochs_completed": len(fine_history.epoch),
        "batch_size": BATCH_SIZE,
        "max_samples_per_class": MAX_SAMPLES_PER_CLASS,
        "fine_tune_layers": FINE_TUNE_LAYERS,
        "class_weighting": "balanced",
        "augmentation": [
            "rotation", "width_shift", "height_shift", "shear", "zoom",
            "horizontal_flip", "vertical_flip", "brightness",
        ],
        "evaluation_split": "independent_test" if test_report is not None else "validation_only",
        "validation_metrics": {
            "accuracy": validation_report["accuracy"],
            "macro_avg": validation_report["macro avg"],
            "weighted_avg": validation_report["weighted avg"],
        },
        "test_metrics": ({
            "accuracy": test_report["accuracy"],
            "macro_avg": test_report["macro avg"],
            "weighted_avg": test_report["weighted avg"],
        } if test_report is not None else None),
        "production_promoted": False,
    }
    candidate_metadata = MODEL_DIR / "disease_model_v3_candidate_metadata.json"
    candidate_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if PROMOTE_V3:
        if test_report is None:
            raise RuntimeError(
                "Refusing to promote v3: no independent Test/test directory was found. "
                "Keep v2 active and provide an independent test set first."
            )
        active_model = MODEL_DIR / "disease_model_v3.keras"
        active_classes = MODEL_DIR / "class_indices_v3.json"
        model.save(active_model)
        metadata.update({
            "model_version": "3.0",
            "model_file": active_model.name,
            "production_promoted": True,
        })
        active_metadata = MODEL_DIR / "disease_model_metadata.json"
        temporary = MODEL_DIR / "disease_model_metadata.json.tmp"
        temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temporary.replace(active_metadata)
        print(f"Promoted v3 metadata. Model: {active_model}; classes: {active_classes}")
    else:
        print("V3 remains a candidate. Existing production metadata and v2 model were not changed.")

    print(f"Candidate model: {candidate_path}")
    print(f"Validation accuracy: {validation_report['accuracy']:.4f}")
    if test_report is not None:
        print(f"Independent test accuracy: {test_report['accuracy']:.4f}")
    else:
        print("No independent Test/test directory found; do not promote this candidate.")
    print("Review per-class reports and confusion matrices before any production promotion.")


if __name__ == "__main__":
    main()
