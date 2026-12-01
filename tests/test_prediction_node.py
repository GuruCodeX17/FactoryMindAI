import pytest
from src.factorymindai.agent.nodes import prediction_node


def test_prediction_node_success(monkeypatch):

    def mock_predict_machine_failure(machine_data):
        return {
            "machine_failure_prediction": 1,
            "failure_probability": 0.85,
            "threshold": 0.5,
            "status": "Potential failure detected"
        }

    monkeypatch.setattr(
        "src.factorymindai.agent.nodes.predict_machine_failure",
        mock_predict_machine_failure
    )

    state = {
        "machine_data": {
            "machine_type": "L",
            "air_temperature": 300.0,
            "process_temperature": 310.0,
            "rotational_speed": 1500.0,
            "torque": 40.0,
            "tool_wear": 100.0
        }
    }

    result = prediction_node(state)

    assert result["prediction"]["machine_failure_prediction"] == 1
    assert result["prediction"]["failure_probability"] == 0.85
    assert "Potential failure detected" in result["final_answer"]
    assert "error" not in result


def test_prediction_node_missing_data():

    result = prediction_node({})

    assert result["error"] == "Machine sensor data is required."

def test_prediction_node_handles_model_exception(monkeypatch):
    def mock_prediction(machine_data):
        raise RuntimeError("Internal model error")

    monkeypatch.setattr(
        "src.factorymindai.agent.nodes.predict_machine_failure",
        mock_prediction
    )

    result = prediction_node({
        "machine_data": {
            "machine_type": "L",
            "air_temperature": 300.0,
            "process_temperature": 310.0,
            "rotational_speed": 1500.0,
            "torque": 40.0,
            "tool_wear": 100.0
        }
    })

    assert "error" in result
    assert "temporarily unavailable" in result["error"]
    assert "Internal model error" not in result["error"]


@pytest.mark.parametrize(
    "invalid_result",
    [
        None,
        {},
        {"machine_failure_prediction": 1},
        {
            "machine_failure_prediction": True,
            "failure_probability": 0.85,
            "threshold": 0.5,
            "status": "Potential failure detected",
        },
        {
            "machine_failure_prediction": 2,
            "failure_probability": 0.85,
            "threshold": 0.5,
            "status": "Potential failure detected",
        },
        {
            "machine_failure_prediction": 1,
            "failure_probability": float("nan"),
            "threshold": 0.5,
            "status": "Potential failure detected",
        },
        {
            "machine_failure_prediction": 1,
            "failure_probability": 0.85,
            "threshold": 1.5,
            "status": "Potential failure detected",
        },
        {
            "machine_failure_prediction": 1,
            "failure_probability": 0.85,
            "threshold": 0.5,
            "status": "",
        },
    ],
)
def test_prediction_node_rejects_invalid_results(
    monkeypatch, invalid_result
):
    monkeypatch.setattr(
        "src.factorymindai.agent.nodes.predict_machine_failure",
        lambda machine_data: invalid_result
    )

    result = prediction_node({
        "machine_data": {
            "machine_type": "L",
            "air_temperature": 300.0,
            "process_temperature": 310.0,
            "rotational_speed": 1500.0,
            "torque": 40.0,
            "tool_wear": 100.0
        }
    })

    assert "error" in result
    assert "prediction" not in result
    assert "temporarily unavailable" in result["error"]