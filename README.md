# Nepali Grammar Error Detection

This project trains models to detect grammatical errors in Nepali sentences.
Stage 1 locates error tokens. Stage 2 trains a joint detector and error
classifier using the Stage 1 model.

## Requirements

- Python 3.10 or newer
- Internet access the first time you load the pretrained XLM-RoBERTa model
- A CUDA-capable GPU is recommended for training. CPU training may be very slow.

Run commands below from the project root (`F:\major_project`) in PowerShell.

## 1. Set up the environment

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, either allow it for the current
terminal or call the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Check the data

The project already includes prepared files in `data\splits`:

- `train_bio.csv`
- `validation_bio.csv`
- `test_bio.csv`

You can train with these files directly. The original source corpus is
`data\raw\corpus.csv`.

To regenerate the Stage 1 split files from the raw corpus:

```powershell
python -m src.data.prepare_stage1 --input data/raw/corpus.csv --output data/splits
```

This prepares, validates, removes exact duplicate sentence pairs, and creates
random 80/10/10 train, validation, and test splits. It does not reproduce all
the notebook's near-duplicate grouping and balanced split workflow, so use the
provided splits if you need the notebook-prepared data.

To create the separate Stage 2 CSV exports (not required for training):

```powershell
python -m src.data.prepare_stage2
```

Stage 2 training reads the `*_bio.csv` files, not these `*_stage2.csv` exports.

## 3. Train Stage 1

```powershell
python -m src.training.train_stage1
```

The default settings are in `configs/stage1.yaml`. The trained adapter and
tokenizer are saved under `models\stage1`; checkpoints and logs go under
`outputs\stage1`.

## 4. Train Stage 2

Stage 2 needs the trained Stage 1 adapter, so train Stage 1 first.

```powershell
python -m src.training.train_stage2
```

The default settings are in `configs/stage2.yaml`. The Stage 2 classifier and
trained Stage 1 adapter are saved under `models\stage2`; checkpoints and logs
go under `outputs\stage2`.

## 5. Predict error locations with Stage 1

After Stage 1 training, run:

```powershell
python -m src.inference.predict_pipeline --text "तिमी हरेक दिन स्कुलमा चिठी लेख्छौँ।"
```

This currently reports Stage 1 BIO error labels (`B-ERR`, `I-ERR`, and
`B-MISS`). It does not yet run the Stage 2 classifier as an end-to-end
prediction command.

## Tests

```powershell
python -m pytest
```

## Folder overview

```text
configs/       Training settings
data/raw/      Original corpus
data/splits/   Train, validation, and test CSV files
notebooks/     Original notebooks
scripts/       Convenience command wrappers
src/data/      Data preparation
src/datasets/  Dataset loading and model input preparation
src/models/    Model definitions
src/training/  Training workflows
src/evaluation/  Metric helpers
src/inference/ Prediction
src/utils/     Shared helpers and paths
tests/         Automated tests
models/        Trained model files
outputs/       Training checkpoints and logs
```
