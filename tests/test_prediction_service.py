
import math

import pytest

import numpy as np
import pytest

from src.factorymindai.services.prediction_service import (
    validate_machine_data,
    predict_machine_failure,
    load_prediction_artifact,
)

from src.factorymindai.services.prediction_service import (
    validate_machine_data,
)


VALID_MACHINE_DATA = {
    "machine_type": "L",
    "air_temperature": 300.0,
    "process_temperature": 310.0,
    "rotational_speed": 1500.0,
    "torque": 40.0,
    "tool_wear": 100.0,
}


def test_valid_machine_data():
    validate_machine_data(VALID_MACHINE_DATA)


def test_missing_sensor_field():
    data = VALID_MACHINE_DATA.copy()
    del data["torque"]

    with pytest.raises(ValueError, match="Missing sensor fields"):
        validate_machine_data(data)


def test_invalid_machine_type():
    data = VALID_MACHINE_DATA.copy()
    data["machine_type"] = "X"

    with pytest.raises(ValueError, match="Invalid machine type"):
        validate_machine_data(data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("air_temperature", -10),
        ("process_temperature", 0),
        ("rotational_speed", -100),
        ("torque", -5),
        ("tool_wear", -1),
    ],
)
def test_invalid_sensor_values(field, value):
    data = VALID_MACHINE_DATA.copy()
    data[field] = value

    with pytest.raises(ValueError):
        validate_machine_data(data)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_sensor_values(value):
    data = VALID_MACHINE_DATA.copy()
    data["torque"] = value

    with pytest.raises(ValueError, match="must be finite"):
        validate_machine_data(data)


def test_boolean_is_not_accepted_as_numeric():
    data = VALID_MACHINE_DATA.copy()
    data["torque"] = True

    with pytest.raises(ValueError, match="numeric value"):
        validate_machine_data(data)


def test_non_dictionary_input():
    with pytest.raises(ValueError, match="dictionary"):
        validate_machine_data(None)

MODEL_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature Difference [K]",
]


class DummyModel:
    def predict_proba(self, data):
        return np.array([[0.15, 0.85]])


def mock_model(monkeypatch, threshold=0.5, model=None):
    if model is None:
        model = DummyModel()

    monkeypatch.setattr(
        "src.factorymindai.services.prediction_service.load_prediction_artifact",
        lambda: (model, threshold, MODEL_FEATURES),
    )


def test_successful_machine_prediction(monkeypatch):
    mock_model(monkeypatch)

    result = predict_machine_failure(VALID_MACHINE_DATA)

    assert result["machine_failure_prediction"] == 1
    assert result["failure_probability"] == 0.85
    assert result["threshold"] == 0.5
    assert result["status"] == "Potential failure detected"


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), True],
)
def test_invalid_prediction_threshold(monkeypatch, threshold):
    mock_model(monkeypatch, threshold=threshold)

    with pytest.raises(ValueError, match="Invalid prediction threshold"):
        predict_machine_failure(VALID_MACHINE_DATA)


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([[0.2, 1.5]]),
        np.array([[0.2, float("nan")]]),
        np.array([[0.5]]),
    ],
)
def test_invalid_model_probability(monkeypatch, probabilities):

    class InvalidModel:
        def predict_proba(self, data):
            return probabilities

    mock_model(monkeypatch, model=InvalidModel())

    with pytest.raises(ValueError):
        predict_machine_failure(VALID_MACHINE_DATA)


def test_model_inference_failure(monkeypatch):

    class FailingModel:
        def predict_proba(self, data):
            raise RuntimeError("Model inference failed")

    mock_model(monkeypatch, model=FailingModel())

    with pytest.raises(RuntimeError, match="Model inference failed"):
        predict_machine_failure(VALID_MACHINE_DATA)


def test_missing_model_artifact(monkeypatch, tmp_path):
    missing_model = tmp_path / "missing_model.pkl"

    monkeypatch.setattr(
        "src.factorymindai.services.prediction_service.MODEL_PATH",
        missing_model,
    )

    with pytest.raises(FileNotFoundError, match="ML model artifact not found"):
        load_prediction_artifact.__wrapped__()