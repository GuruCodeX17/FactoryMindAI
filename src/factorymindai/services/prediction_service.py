
import math
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "models" / "factorymind_model.pkl"

REQUIRED_FIELDS = {
    "machine_type",
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
}

VALID_MACHINE_TYPES = {"L", "M", "H"}


@lru_cache(maxsize=1)
def load_prediction_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("ML model artifact not found.")

    artifact = joblib.load(MODEL_PATH)

    if not isinstance(artifact, dict):
        raise ValueError("Invalid ML model artifact.")

    if not all(
        key in artifact
        for key in ("pipeline", "threshold", "features")
    ):
        raise ValueError("ML model artifact is incomplete.")

    return (
        artifact["pipeline"],
        artifact["threshold"],
        artifact["features"]
    )


def validate_machine_data(machine_data: dict) -> None:
    if not isinstance(machine_data, dict):
        raise ValueError("Machine data must be a dictionary.")

    missing_fields = REQUIRED_FIELDS - machine_data.keys()

    if missing_fields:
        raise ValueError(
            f"Missing sensor fields: {', '.join(sorted(missing_fields))}"
        )

    if machine_data["machine_type"] not in VALID_MACHINE_TYPES:
        raise ValueError("Invalid machine type. Use L, M, or H.")

    numeric_fields = REQUIRED_FIELDS - {"machine_type"}

    for field in numeric_fields:
        value = machine_data[field]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field} must be a numeric value.")

        if not math.isfinite(value):
            raise ValueError(f"{field} must be finite.")

        if field == "tool_wear":
            if value < 0:
                raise ValueError("tool_wear cannot be negative.")
        elif value <= 0:
            raise ValueError(f"{field} must be greater than zero.")


def predict_machine_failure(machine_data: dict) -> dict:
    validate_machine_data(machine_data)

    model, threshold, features = load_prediction_artifact()

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Invalid prediction threshold.")

    if not isinstance(features, (list, tuple)) or not features:
        raise ValueError("Invalid model feature configuration.")

    temperature_difference = (
        machine_data["process_temperature"]
        - machine_data["air_temperature"]
    )

    input_data = {
        "Type": machine_data["machine_type"],
        "Air temperature [K]": machine_data["air_temperature"],
        "Process temperature [K]": machine_data["process_temperature"],
        "Rotational speed [rpm]": machine_data["rotational_speed"],
        "Torque [Nm]": machine_data["torque"],
        "Tool wear [min]": machine_data["tool_wear"],
        "Temperature Difference [K]": temperature_difference
    }

    input_df = pd.DataFrame([input_data], columns=features)

    probabilities = model.predict_proba(input_df)

    if (
        getattr(probabilities, "ndim", 0) != 2
        or probabilities.shape[0] != 1
        or probabilities.shape[1] < 2
    ):
        raise ValueError("ML model returned an invalid probability result.")

    probability = float(probabilities[0][1])

    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("ML model returned an invalid probability.")

    prediction = int(probability >= threshold)

    return {
        "machine_failure_prediction": prediction,
        "failure_probability": round(probability, 4),
        "threshold": round(float(threshold), 4),
        "status": (
            "Potential failure detected"
            if prediction == 1
            else "No failure predicted"
        )
    }
