"""Train the plant-disease image classifier with reproducible preprocessing.

Expected data layout:
  backend/data/crop_disease/Train/<class>/*
  backend/data/crop_disease/Validation/<class>/*
An optional Test directory is evaluated once after training and is never used
for training or model selection.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from dotenv import load_dotenv

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")
DATA_DIR = Path(os.getenv("SMARTFARM_DISEASE_DATA_DIR", BACKEND_DIR / "data" / "crop_disease"))
MODEL_DIR = Path(os.getenv("SMARTFARM_MODEL_DIR", BACKEND_DIR))
IMAGE_SIZE = (224, 224)
BATCH_SIZE = int(os.getenv("DISEASE_BATCH_SIZE", "32"))
EPOCHS = int(os.getenv("DISEASE_EPOCHS", "15"))
SEED = 42


def build_generators():
    train_dir = DATA_DIR / "Train"
    validation_dir = DATA_DIR / "Validation"
    if not train_dir.is_dir() or not validation_dir.is_dir():
        raise FileNotFoundError(
            f"Expected Train and Validation directories under {DATA_DIR}. "
            "See backend/data/README.md."
        )

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.10,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    evaluation_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=SEED,
    )
    validation = evaluation_datagen.flow_from_directory(
        validation_dir,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )
    if train.samples == 0 or validation.samples == 0:
        raise ValueError("Train and Validation directories must each contain images.")

    test = None
    test_dir = DATA_DIR / "Test"
    if test_dir.is_dir():
        test = evaluation_datagen.flow_from_directory(
            test_dir,
            target_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
            shuffle=False,
        )
        if test.class_indices != train.class_indices or test.samples == 0:
            raise ValueError("Test must contain images for exactly the same classes as Train.")

    if train.class_indices != validation.class_indices:
        raise ValueError("Train and Validation folders must contain identical class names.")
    if train.num_classes < 2:
        raise ValueError("At least two disease classes are required.")
    return train, validation, test


def build_model(number_of_classes: int) -> Model:
    backbone = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3),
    )
    backbone.trainable = False

    features = GlobalAveragePooling2D()(backbone.output)
    features = Dropout(0.30)(features)
    outputs = Dense(number_of_classes, activation="softmax")(features)
    model = Model(inputs=backbone.input, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_split(model, generator):
    generator.reset()
    probabilities = model.predict(generator, verbose=1)
    predicted = np.argmax(probabilities, axis=1)
    actual = generator.classes
    class_names = list(generator.class_indices.keys())
    class_ids = list(range(len(class_names)))
    report = classification_report(
        actual,
        predicted,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(actual, predicted, labels=class_ids)
    return report, matrix, len(actual)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    train, validation, test = build_generators()
    model = build_model(train.num_classes)

    best_path = MODEL_DIR / "disease_model_best.keras"
    callbacks = [
        ModelCheckpoint(
            filepath=str(best_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    model.fit(
        train,
        validation_data=validation,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # Validation is used for model selection; Test is only evaluated afterward.
    model = tf.keras.models.load_model(best_path)
    validation_report, validation_matrix, validation_samples = evaluate_split(model, validation)
    test_report = None
    test_matrix = None
    test_samples = 0
    if test is not None:
        test_report, test_matrix, test_samples = evaluate_split(model, test)

    # Version model and class mapping together; metadata is the final pointer.
    final_model_path = MODEL_DIR / "disease_model_v2.keras"
    model.save(final_model_path)
    with (MODEL_DIR / "class_indices_v2.json").open("w", encoding="utf-8") as file:
        json.dump(train.class_indices, file, indent=2)

    metadata = {
        "model_name": "MobileNetV2 transfer-learning leaf classifier",
        "model_version": "2.0",
        "model_file": "disease_model_v2.keras",
        "class_mapping_file": "class_indices_v2.json",
        "preprocessing": "mobilenet_v2",
        "input_size": list(IMAGE_SIZE),
        "evaluation_split": "validation",
        "validation_samples": int(validation_samples),
        "test_samples": int(test_samples),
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
    }
    metadata_path = MODEL_DIR / "disease_model_metadata.json"
    temporary_metadata_path = MODEL_DIR / "disease_model_metadata.json.tmp"
    temporary_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary_metadata_path.replace(metadata_path)

    with (MODEL_DIR / "disease_validation_report.json").open("w", encoding="utf-8") as file:
        json.dump(validation_report, file, indent=2)
    np.savetxt(
        MODEL_DIR / "disease_validation_confusion_matrix.csv",
        validation_matrix,
        delimiter=",",
        fmt="%d",
    )
    if test_report is not None:
        with (MODEL_DIR / "disease_test_report.json").open("w", encoding="utf-8") as file:
            json.dump(test_report, file, indent=2)
        np.savetxt(
            MODEL_DIR / "disease_test_confusion_matrix.csv",
            test_matrix,
            delimiter=",",
            fmt="%d",
        )

    print(f"Saved model: {final_model_path}")
    print(f"Validation accuracy: {validation_report['accuracy']:.4f}")
    if test_report is not None:
        print(f"Independent test accuracy: {test_report['accuracy']:.4f}")
    else:
        print("No Test directory found; only validation metrics were generated.")
    print("Per-class metrics and confusion matrices are saved in the backend model directory.")


if __name__ == "__main__":
    main()
