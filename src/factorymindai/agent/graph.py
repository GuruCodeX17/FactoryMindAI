
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END

from src.factorymindai.agent.state import FactoryMindState
from src.factorymindai.agent.nodes import (
    supervisor_node,
    rag_node,
    prediction_node,
    mcp_node,
    prepare_work_order_node,
    human_approval_node,
    execute_work_order_node,
)


def unknown_node(state: FactoryMindState) -> dict:
    return {
        "final_answer": (
            "I'm FactoryMind AI, an industrial predictive "
            "maintenance assistant. I can help with machine "
            "failure prediction, maintenance knowledge, "
            "machine status and inventory information."
        )
    }


def combined_response_node(state: FactoryMindState) -> dict:
    prediction = state.get("prediction", {})
    rag_result = state.get("rag_result", {})

    prediction_status = prediction.get(
        "status", "Prediction unavailable"
    )
    probability = prediction.get("failure_probability")

    rag_answer = rag_result.get(
        "answer", "No maintenance information retrieved."
    )

    if probability is not None:
        prediction_text = (
            f"{prediction_status}. "
            f"Failure probability: {probability:.2%}."
        )
    else:
        prediction_text = prediction_status

    return {
        "final_answer": (
            f"Machine Analysis:\n{prediction_text}\n\n"
            f"Maintenance Guidance:\n{rag_answer}"
        )
    }


def route_intent(state: FactoryMindState) -> str:
    intent = state.get("intent", "unknown")

    if intent in [
        "rag",
        "prediction",
        "combined",
        "maintenance",
        "inventory",
        "work_order",
    ]:
        return intent

    return "unknown"


def route_after_prediction(state: FactoryMindState) -> str:
    if state.get("intent") == "combined":
        return "rag"

    return "end"


def route_after_rag(state: FactoryMindState) -> str:
    if state.get("intent") == "combined":
        return "combined_response"

    return "end"


def route_after_prepare(state: FactoryMindState) -> str:
    if state.get("approval_status") == "pending":
        return "human_approval"

    return "work_order_cancelled"


def route_after_approval(state: FactoryMindState) -> str:
    if state.get("approval_status") == "approved":
        return "execute_work_order"

    return "work_order_cancelled"


def work_order_cancelled_node(state: FactoryMindState) -> dict:
    return {
        "final_answer": (
            "Maintenance work order was not created. "
            f"Reason: {state.get('approval_reason') or state.get('error') or 'Approval was not granted.'}"
        )
    }


workflow = StateGraph(FactoryMindState)

# Register agent nodes
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("rag", rag_node)
workflow.add_node("prediction", prediction_node)
workflow.add_node("mcp", mcp_node)
workflow.add_node("combined_response", combined_response_node)
workflow.add_node("unknown", unknown_node)

# Register human approval nodes
workflow.add_node("prepare_work_order", prepare_work_order_node)
workflow.add_node("human_approval", human_approval_node)
workflow.add_node("execute_work_order", execute_work_order_node)
workflow.add_node("work_order_cancelled", work_order_cancelled_node)

# Starting point
workflow.add_edge(START, "supervisor")

# Supervisor routing
workflow.add_conditional_edges(
    "supervisor",
    route_intent,
    {
        "rag": "rag",
        "prediction": "prediction",
        "combined": "prediction",
        "maintenance": "mcp",
        "inventory": "mcp",
        "work_order": "prepare_work_order",
        "unknown": "unknown",
    },
)

# Prediction routing
workflow.add_conditional_edges(
    "prediction",
    route_after_prediction,
    {
        "rag": "rag",
        "end": END,
    },
)

# RAG routing
workflow.add_conditional_edges(
    "rag",
    route_after_rag,
    {
        "combined_response": "combined_response",
        "end": END,
    },
)

# Human approval workflow
workflow.add_conditional_edges(
    "prepare_work_order",
    route_after_prepare,
    {
        "human_approval": "human_approval",
        "work_order_cancelled": "work_order_cancelled",
    },
)

workflow.add_conditional_edges(
    "human_approval",
    route_after_approval,
    {
        "execute_work_order": "execute_work_order",
        "work_order_cancelled": "work_order_cancelled",
    },
)

# End points
workflow.add_edge("mcp", END)
workflow.add_edge("combined_response", END)
workflow.add_edge("unknown", END)
workflow.add_edge("execute_work_order", END)
workflow.add_edge("work_order_cancelled", END)

# Enable checkpointing for pause and resume
memory = MemorySaver()

factorymind_graph = workflow.compile(checkpointer=memory)
