"""Unit tests for the ML pipeline, the data processing and the API."""
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)

PROJECT_PATH = os.path.dirname(os.path.abspath(__file__))
CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


@pytest.fixture(scope="module")
def data():
    """Load the census data once for the whole module."""
    return pd.read_csv(os.path.join(PROJECT_PATH, "data", "census.csv"))


@pytest.fixture(scope="module")
def split(data):
    """Small stratified split so the tests stay fast."""
    sample = data.sample(n=4000, random_state=0)
    train, test = train_test_split(
        sample, test_size=0.25, random_state=0, stratify=sample["salary"]
    )
    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label="salary",
        training=True
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=CAT_FEATURES, label="salary",
        training=False, encoder=encoder, lb=lb
    )
    return train, test, X_train, y_train, X_test, y_test, encoder, lb


@pytest.fixture(scope="module")
def model(split):
    """Model trained on the small training split."""
    _, _, X_train, y_train, _, _, _, _ = split
    return train_model(X_train, y_train)


def test_data_has_expected_columns_and_no_spaces(data):
    """The cleaned census data has the 15 expected columns, two label values
    and no leading spaces left in the categorical values."""
    assert data.shape[1] == 15
    assert set(data["salary"].unique()) == {"<=50K", ">50K"}
    for col in CAT_FEATURES:
        assert not data[col].astype(str).str.startswith(" ").any()


def test_process_data_shapes_and_binary_labels(split):
    """process_data returns aligned X and y, the same number of encoded
    columns for train and test, and 0/1 labels."""
    train, test, X_train, y_train, X_test, y_test, _, _ = split
    assert X_train.shape[0] == len(train) == y_train.shape[0]
    assert X_test.shape[0] == len(test) == y_test.shape[0]
    assert X_train.shape[1] == X_test.shape[1]
    assert set(np.unique(y_train)) <= {0, 1}


def test_train_model_returns_random_forest(model):
    """train_model returns a fitted RandomForestClassifier."""
    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "estimators_")


def test_inference_returns_one_binary_prediction_per_row(model, split):
    """inference gives one 0/1 prediction for every test row."""
    _, _, _, _, X_test, _, _, _ = split
    preds = inference(model, X_test)
    assert preds.shape == (X_test.shape[0],)
    assert set(np.unique(preds)) <= {0, 1}


def test_compute_model_metrics_known_values():
    """Precision, recall and F1 match hand-computed values."""
    y = np.array([1, 1, 0, 0, 1])
    preds = np.array([1, 0, 0, 1, 1])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(2 / 3)
    assert fbeta == pytest.approx(2 / 3)


def test_save_and_load_model_round_trip(model, split, tmp_path):
    """A saved and reloaded model gives identical predictions."""
    _, _, _, _, X_test, _, _, _ = split
    path = tmp_path / "model.pkl"
    save_model(model, str(path))
    loaded = load_model(str(path))
    np.testing.assert_array_equal(
        inference(model, X_test), inference(loaded, X_test)
    )


def test_performance_on_categorical_slice_in_range(model, split):
    """Slice metrics are floats between 0 and 1."""
    _, test, _, _, _, _, encoder, lb = split
    for value in test["sex"].unique():
        metrics = performance_on_categorical_slice(
            test, "sex", value, CAT_FEATURES, "salary", encoder, lb, model
        )
        assert all(0.0 <= m <= 1.0 for m in metrics)


@pytest.fixture(scope="module")
def client():
    """FastAPI test client that uses the committed model artifacts."""
    from main import app
    return TestClient(app)


def test_api_get_root(client):
    """GET / returns 200 and the welcome message."""
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {
        "message": "Welcome to the Census Income Inference API!"
    }


def test_api_post_low_income(client):
    """POST /data/ predicts <=50K for a young part-time worker."""
    sample = {
        "age": 22, "workclass": "Private", "fnlgt": 201490,
        "education": "HS-grad", "education-num": 9,
        "marital-status": "Never-married", "occupation": "Adm-clerical",
        "relationship": "Own-child", "race": "White", "sex": "Female",
        "capital-gain": 0, "capital-loss": 0, "hours-per-week": 20,
        "native-country": "United-States",
    }
    r = client.post("/data/", json=sample)
    assert r.status_code == 200
    assert r.json() == {"result": "<=50K"}


def test_api_post_high_income(client):
    """POST /data/ predicts >50K for a married executive with capital
    gains."""
    sample = {
        "age": 45, "workclass": "Private", "fnlgt": 160187,
        "education": "Masters", "education-num": 14,
        "marital-status": "Married-civ-spouse",
        "occupation": "Exec-managerial", "relationship": "Husband",
        "race": "White", "sex": "Male", "capital-gain": 14084,
        "capital-loss": 0, "hours-per-week": 50,
        "native-country": "United-States",
    }
    r = client.post("/data/", json=sample)
    assert r.status_code == 200
    assert r.json() == {"result": ">50K"}
