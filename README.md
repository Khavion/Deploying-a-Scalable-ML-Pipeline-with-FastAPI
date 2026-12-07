# Deploying a Machine Learning Model with FastAPI

[![Python CI](https://github.com/Khavion/Deploying-a-Scalable-ML-Pipeline-with-FastAPI/actions/workflows/manual.yml/badge.svg)](https://github.com/Khavion/Deploying-a-Scalable-ML-Pipeline-with-FastAPI/actions/workflows/manual.yml)

A census income classifier (`>50K` or `<=50K`) that is trained, unit tested, checked by GitHub Actions on every push and served with FastAPI.

## Project layout

| Path | What it is |
|---|---|
| `data/census.csv` | Cleaned UCI Adult census data (no spaces after commas) |
| `ml/data.py` | `process_data` (one-hot encoding and label binarizing) and `apply_label` |
| `ml/model.py` | `train_model`, `inference`, `compute_model_metrics`, `save_model`, `load_model`, `performance_on_categorical_slice` |
| `train_model.py` | Loads the data, makes a stratified 80/20 split, trains and saves the model, encoder and label binarizer, prints test metrics and writes `slice_output.txt` |
| `model/` | Saved `model.pkl`, `encoder.pkl` and `lb.pkl` used by the API |
| `slice_output.txt` | Precision, recall and F1 for every value of every categorical feature |
| `model_card.md` | Model card with metrics, limits and ethical notes |
| `main.py` | FastAPI app: `GET /` returns a welcome message, `POST /data/` returns a prediction |
| `local_api.py` | Sends the GET and POST requests to the running API and prints status codes and results |
| `test_ml.py` | 10 pytest tests for the data, model functions, slice metrics and API |
| `.github/workflows/manual.yml` | CI: flake8 and pytest on every push to `main` |
| `screenshots/` | `continuous_integration.png`, `unit_test.png`, `local_api.png` |

## Setup

```
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Train the model

```
python train_model.py
```

Test-set result: Precision 0.7920, Recall 0.5925, F1 0.6779.

## Run the tests and the linter

```
pytest test_ml.py -v
flake8 .
```

flake8 settings are in `setup.cfg`.

## Run the API locally

Terminal 1:

```
uvicorn main:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```
python local_api.py
```

Expected output: status 200 with the welcome message for the GET, then status 200 with `<=50K` for the sample record in the POST. Interactive docs are at `http://127.0.0.1:8000/docs`.

## Screenshots

- `screenshots/continuous_integration.png`: the GitHub Actions run with flake8 and pytest passing
- `screenshots/unit_test.png`: `pytest test_ml.py -v` with all tests passing
- `screenshots/local_api.png`: `local_api.py` output against the running API
