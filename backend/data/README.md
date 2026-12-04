# Training data

Training datasets are intentionally not committed to this repository.

Place the plant disease image dataset in this structure:

```text
backend/data/crop_disease/
├── Train/
│   ├── class_name_1/
│   └── class_name_2/
└── Validation/
    ├── class_name_1/
    └── class_name_2/
```

Each class directory must contain images belonging to that class. Keep the validation split separate from training data. If you provide a Test folder, keep it untouched until training and model selection are complete. The training script evaluates it once after selecting the best checkpoint. Configure another location with the `SMARTFARM_DISEASE_DATA_DIR`
environment variable.

Before presenting model performance, evaluate on a separate, untouched test
set and report per-class precision, recall, F1-score, macro-F1, and a confusion
matrix. Never report training accuracy as test accuracy.
