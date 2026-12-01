
import pytest

from src.factorymindai.agent.nodes import (
    validate_mcp_arguments,
    format_mcp_response
)


@pytest.mark.parametrize(
    "tool_name, arguments",
    [
        (
            "get_machine_status",
            {"machine_id": "M-001"}
        ),
        (
            "get_maintenance_history",
            {"machine_id": "M-002"}
        ),
        (
            "search_spare_parts",
            {"search_query": "bearing"}
        ),
        (
            "check_stock_availability",
            {
                "part_id": "P-001",
                "requested_quantity": 5
            }
        ),
        (
            "get_part_requirements",
            {"maintenance_task": "bearing_replacement"}
        )
    ]
)
def test_valid_mcp_arguments(tool_name, arguments):
    assert validate_mcp_arguments(tool_name, arguments) is True


@pytest.mark.parametrize(
    "tool_name, arguments",
    [
        ("get_machine_status", {"machine_id": "INVALID"}),
        ("get_machine_status", {"machine_id": "M-001", "extra": True}),
        ("search_spare_parts", {"search_query": ""}),
        ("check_stock_availability", {"part_id": "P-001", "requested_quantity": -1}),
        ("check_stock_availability", {"part_id": "P-001", "requested_quantity": True}),
        ("get_part_requirements", {"maintenance_task": "unknown_task"}),
        ("unknown_tool", {})
    ]
)
def test_invalid_mcp_arguments(tool_name, arguments):
    assert validate_mcp_arguments(tool_name, arguments) is False


def test_mcp_arguments_reject_non_dictionary():
    assert validate_mcp_arguments("get_machine_status", None) is False


def test_maintenance_history_formatting():

    result = {
        "machine_id": "M-001",
        "maintenance_records": [
            {
                "date": "2026-11-10",
                "issue": "High vibration",
                "action": "Bearing inspection"
            }
        ]
    }

    answer = format_mcp_response(
        tool_name="get_maintenance_history",
        result=result
    )

    assert "M-001" in answer
    assert "High vibration" in answer
    assert "Bearing inspection" in answer

import pytest

from src.factorymindai.agent import nodes


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_mcp_node_rejects_invalid_server(monkeypatch):

    result = await nodes.mcp_node({
        "mcp_server": "unknown",
        "mcp_tool": "get_machine_status",
        "mcp_arguments": {"machine_id": "M-001"}
    })

    assert result["error"] == "Invalid MCP server selected."


@pytest.mark.anyio
async def test_mcp_node_rejects_invalid_tool():

    result = await nodes.mcp_node({
        "mcp_server": "maintenance",
        "mcp_tool": "search_spare_parts",
        "mcp_arguments": {"search_query": "bearing"}
    })

    assert result["error"] == "Invalid MCP tool selected for this server."


@pytest.mark.anyio
async def test_mcp_node_rejects_invalid_arguments():

    result = await nodes.mcp_node({
        "mcp_server": "maintenance",
        "mcp_tool": "get_machine_status",
        "mcp_arguments": {"machine_id": "INVALID"}
    })

    assert result["error"] == (
        "Invalid arguments provided for the selected MCP tool."
    )


@pytest.mark.anyio
async def test_mcp_node_success(monkeypatch):

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    async def mock_call_mcp_tool(
        clients, server_name, tool_name, arguments
    ):
        return {
            "machine_id": "M-001",
            "status": "Normal",
            "temperature": 45,
            "vibration": 0.2
        }

    monkeypatch.setattr(
        nodes,
        "Client",
        lambda params: FakeClient()
    )

    monkeypatch.setattr(
        nodes,
        "create_server_parameters",
        lambda filename: "fake_parameters"
    )

    monkeypatch.setattr(
        nodes,
        "call_mcp_tool",
        mock_call_mcp_tool
    )

    result = await nodes.mcp_node({
        "mcp_server": "maintenance",
        "mcp_tool": "get_machine_status",
        "mcp_arguments": {"machine_id": "M-001"}
    })

    assert "mcp_result" in result
    assert "final_answer" in result
    assert "M-001" in result["final_answer"]


@pytest.mark.anyio
async def test_mcp_node_tool_error(monkeypatch):

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    async def mock_call_mcp_tool(**kwargs):
        return {"error": "Machine not found."}

    monkeypatch.setattr(
        nodes,
        "Client",
        lambda params: FakeClient()
    )

    monkeypatch.setattr(
        nodes,
        "create_server_parameters",
        lambda filename: "fake_parameters"
    )

    monkeypatch.setattr(
        nodes,
        "call_mcp_tool",
        mock_call_mcp_tool
    )

    result = await nodes.mcp_node({
        "mcp_server": "maintenance",
        "mcp_tool": "get_machine_status",
        "mcp_arguments": {"machine_id": "M-001"}
    })

    assert result["error"] == "Machine not found."


@pytest.mark.anyio
async def test_mcp_node_handles_execution_exception(monkeypatch):

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    async def mock_call_mcp_tool(**kwargs):
        raise RuntimeError("Internal connection details")

    monkeypatch.setattr(
        nodes,
        "Client",
        lambda params: FakeClient()
    )

    monkeypatch.setattr(
        nodes,
        "create_server_parameters",
        lambda filename: "fake_parameters"
    )

    monkeypatch.setattr(
        nodes,
        "call_mcp_tool",
        mock_call_mcp_tool
    )

    result = await nodes.mcp_node({
        "mcp_server": "maintenance",
        "mcp_tool": "get_machine_status",
        "mcp_arguments": {"machine_id": "M-001"}
    })

    assert result["error"] == (
        "MCP service is temporarily unavailable. Please try again."
    )

    assert "Internal connection details" not in result["error"]
