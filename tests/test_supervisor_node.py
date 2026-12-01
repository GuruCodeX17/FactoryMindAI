from src.factorymindai.agent.nodes import supervisor_node
from src.factorymindai.agent import nodes

def test_supervisor_routes_to_rag():
    state = {
        "question": "What is preventive maintenance?"
    }

    result = supervisor_node(state)

    assert result["intent"] == "rag"


def test_supervisor_routes_to_prediction():
    state = {
        "question": "Predict machine failure using sensor data."
    }

    result = supervisor_node(state)

    assert result["intent"] == "prediction"


def test_supervisor_routes_to_combined():
    state = {
        "question": (
            "Predict machine failure and recommend "
            "what maintenance action should be taken."
        ),
        "machine_data": {
            "machine_type": "L",
            "air_temperature": 300.0,
            "process_temperature": 310.0,
            "rotational_speed": 1500.0,
            "torque": 40.0,
            "tool_wear": 100.0
        }
    }

    result = supervisor_node(state)

    assert result["intent"] == "combined"


def test_supervisor_routes_to_unknown():
    state = {
        "question": "Hello, how are you?"
    }

    result = supervisor_node(state)

    assert result["intent"] == "unknown"


def test_supervisor_handles_empty_question():
    result = supervisor_node({})

    assert result["intent"] == "unknown"
    assert result["error"] == "Question cannot be empty."


def test_supervisor_fallback_on_llm_exception(monkeypatch):
    class FakeLLM:
        def with_structured_output(self, *args, **kwargs):
            raise RuntimeError("Groq API unavailable")

    monkeypatch.setattr(
        nodes,
        "get_llm",
        lambda: FakeLLM()
    )

    result = supervisor_node({
        "question": "Predict machine failure using sensor data."
    })

    assert result["intent"] == "prediction"


def test_supervisor_fallback_on_invalid_llm_response(monkeypatch):
    class FakeStructuredLLM:
        def invoke(self, prompt):
            return "Invalid supervisor response"

    class FakeLLM:
        def with_structured_output(self, *args, **kwargs):
            return FakeStructuredLLM()

    monkeypatch.setattr(
        nodes,
        "get_llm",
        lambda: FakeLLM()
    )

    result = supervisor_node({
        "question": "What is preventive maintenance?"
    })

    assert result["intent"] == "rag"


def test_supervisor_fallback_combined_workflow(monkeypatch):
    class FakeLLM:
        def with_structured_output(self, *args, **kwargs):
            raise RuntimeError("Groq API unavailable")

    monkeypatch.setattr(
        nodes,
        "get_llm",
        lambda: FakeLLM()
    )

    machine_data = {
        "machine_type": "L",
        "air_temperature": 300.0,
        "process_temperature": 310.0,
        "rotational_speed": 1500.0,
        "torque": 40.0,
        "tool_wear": 100.0
    }

    result = supervisor_node({
        "question": (
            "Predict machine failure and recommend "
            "what maintenance action should be taken."
        ),
        "machine_data": machine_data
    })

    assert result["intent"] == "combined"
