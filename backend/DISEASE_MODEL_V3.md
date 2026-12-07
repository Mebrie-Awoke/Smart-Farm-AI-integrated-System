# Smart Farm disease classifier v3

The v3 training script builds a candidate MobileNetV2 classifier at 224×224
resolution. It does not overwrite the current v2 model.

## What changed

- Uses 224×224 images instead of 96×96.
- Uses realistic training-only image augmentation (rotation, translation,
  zoom, shear, brightness and flips).
- Trains the classification head first, then fine-tunes the final MobileNetV2
  layers at a lower learning rate.
- Uses balanced class weights to reduce the effect of uneven class counts.
- Uses early stopping, learning-rate reduction and best-validation checkpointing.
- Writes per-class precision, recall, F1 and confusion-matrix reports.
- Evaluates a Test/test folder only after model selection on Validation.
- Saves v3 as a candidate by default; v2 remains the active production model.

## Dataset structure

Configure `SMARTFARM_DISEASE_DATA_DIR` to a folder with this structure:

```text
dataset/
  Train/
    Apple___Apple_scab/
    Apple___Black_rot/
    ...
  Validation/
    Apple___Apple_scab/
    Apple___Black_rot/
    ...
  Test/                 # strongly recommended; independent images
    Apple___Apple_scab/
    Apple___Black_rot/
    ...
```

All three splits must contain the same class-folder names. Keep test images
independent from training and validation images. Prefer real farm photos from
different plants, farms, phones, lighting and backgrounds. Do not place copies
or near-duplicates of training images in Test.

The current 38 class labels are retained. If the dataset's class names differ,
the script stops rather than silently changing the label mapping.

## Run locally

From the backend directory, activate the existing virtual environment and run:

```bash
source venv/bin/activate
python -m pip install -r requirements.txt
python train_disease_model.py
```

Optional environment variables:

| Variable | Default | Purpose |
|---|---:|---|
| `SMARTFARM_DISEASE_DATA_DIR` | bundled dataset path | Dataset root |
| `SMARTFARM_MODEL_DIR` | backend directory | Where candidate artifacts/reports are written |
| `DISEASE_BATCH_SIZE` | 32 | Batch size |
| `DISEASE_HEAD_EPOCHS` | 12 | Classification-head training limit |
| `DISEASE_FINE_TUNE_EPOCHS` | 10 | Fine-tuning limit |
| `DISEASE_FINE_TUNE_LAYERS` | 30 | Final MobileNetV2 layers to unfreeze |
| `DISEASE_MAX_SAMPLES_PER_CLASS` | 0 | 0 means use every available image; positive value caps each class |
| `DISEASE_PROMOTE_V3` | false | Explicitly update active metadata after an independent test exists |

Example for a memory-limited machine:

```bash
export DISEASE_BATCH_SIZE=16
export DISEASE_MAX_SAMPLES_PER_CLASS=500
python train_disease_model.py
```

For best results, use a GPU runtime (for example, Google Colab) and use the
full dataset. If training runs out of memory, reduce batch size before
reducing image resolution.

## Candidate artifacts

The default run writes:

- `disease_model_v3_candidate.keras`
- `class_indices_v3.json`
- `disease_model_v3_candidate_metadata.json`
- `disease_v3_validation_report.json`
- `disease_v3_validation_confusion_matrix.csv`
- Test report and confusion matrix, when a Test/test split exists.

Do not deploy the candidate just because its confidence scores look higher.
Review independent test accuracy, macro F1, per-class recall and the confusion
matrix, especially for visually similar diseases. The v2 model and active
`disease_model_metadata.json` remain unchanged during the default run.

## Explicit promotion

Only after reviewing the independent test results and confirming they are
better and sufficiently reliable for the intended use, run a new training
process with:

```bash
DISEASE_PROMOTE_V3=true python train_disease_model.py
```

Promotion is refused if there is no independent Test/test split. When promoted,
the script writes `disease_model_v3.keras`, retains `class_indices_v3.json`,
and atomically updates `disease_model_metadata.json` to point to v3. Deploy
the model file, class mapping and metadata together as one backend release.
Keep v2 artifacts as a rollback option.

## Important limitation

The softmax maximum is a model score, not automatically a calibrated real-world
probability that a plant has a disease. Calibration and a field evaluation set
should be added after a reliable independent test dataset is available.
