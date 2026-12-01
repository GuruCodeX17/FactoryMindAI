
from typing import TypedDict, Any, Literal


class FactoryMindState(TypedDict, total=False):

    # User input
    question: str
    top_k: int

    # Agent routing decision
    intent: Literal[
        "rag",
        "prediction",
        "combined",
        "maintenance",
        "inventory",
        "work_order",
        "unknown",
    ]

    # Machine sensor input
    machine_data: dict[str, Any]

    # MCP execution
    mcp_server: str
    mcp_tool: str
    mcp_arguments: dict[str, Any]
    mcp_result: dict[str, Any]

    # RAG response
    rag_result: dict[str, Any]
    sources: list[dict[str, Any]]

    # ML prediction
    prediction: dict[str, Any]

    # Final response
    final_answer: str

    # Error handling
    error: str

    # Human-in-the-Loop approval
    work_order: dict[str, Any]
    approval_status: Literal[
        "pending",
        "approved",
        "rejected",
    ]
    approval_reason: str

    # Work-order execution result
    work_order_result: dict[str, Any]
