
import math
import re
import logging

from contextlib import AsyncExitStack

from langgraph.types import interrupt
from mcp import Client

from src.factorymindai.agent.state import FactoryMindState
from src.factorymindai.agent.schemas import SupervisorDecision

from src.factorymindai.mcp_client import (
    create_server_parameters,
    call_mcp_tool
)

from src.factorymindai.rag.generator import (
    get_llm,
    generate_rag_answer
)

from src.factorymindai.services.prediction_service import (
    predict_machine_failure
)

logger = logging.getLogger(__name__)
# Allowed MCP tools for each server
ALLOWED_MCP_TOOLS = {
    "maintenance": {
        "get_machine_status",
        "get_maintenance_history"
    },
    "inventory": {
        "search_spare_parts",
        "check_stock_availability",
        "get_part_requirements"
    }
}
# ============================================================
# 1. RAG NODE
# ============================================================



def rag_node(state: FactoryMindState) -> dict:
    """
    Retrieve maintenance knowledge using the original
    question and, when available, ML prediction context.
    """

    try:
        # 1. Validate question
        question = state.get("question", "")

        if not isinstance(question, str) or not question.strip():
            return {
                "error": "Question cannot be empty."
            }

        question = question.strip()

        # 2. Get state values
        top_k = state.get("top_k", 3)
        prediction = state.get("prediction", {})

        rag_question = question

        # 3. Validate prediction structure
        if isinstance(prediction, dict) and prediction:

            status = prediction.get(
                "status",
                "Not available"
            )

            probability = prediction.get(
                "failure_probability"
            )

            prediction_context = (
                "\n\nMachine prediction context:\n"
                f"Machine status: {status}\n"
            )

            # 4. Validate probability
            if (
                isinstance(probability, (int, float))
                and not isinstance(probability, bool)
                and 0 <= probability <= 1
            ):
                prediction_context += (
                    f"Estimated failure probability: "
                    f"{probability:.2%}\n"
                )

            prediction_context += (
                "Use this prediction context to retrieve "
                "relevant preventive maintenance guidance. "
                "Do not treat the prediction as a confirmed failure."
            )

            rag_question += prediction_context

        # 5. Generate RAG response
        result = generate_rag_answer(
            question=rag_question,
            top_k=top_k
        )

        return {
            "rag_result": result,
            "sources": result.get("sources", []),
            "final_answer": result.get("answer", "")
        }

    except Exception:
        logger.exception("RAG processing failed")

        return {
            "error": "RAG processing failed. Please try again."
        }



# ============================================================
# 2. ML PREDICTION NODE
# ============================================================

def prediction_node(state: FactoryMindState) -> dict:
    """
    Predict machine failure and safely handle invalid results.
    """

    try:
        machine_data = state.get("machine_data")

        if not machine_data:
            return {
                "error": "Machine sensor data is required."
            }

        result = predict_machine_failure(machine_data)

        if not isinstance(result, dict):
            raise ValueError("Invalid prediction result.")

        required_fields = {
            "machine_failure_prediction",
            "failure_probability",
            "threshold",
            "status",
        }

        if not required_fields.issubset(result):
            raise ValueError("Prediction result is incomplete.")

        prediction = result["machine_failure_prediction"]
        probability = result["failure_probability"]
        threshold = result["threshold"]
        status = result["status"]

        if (
            isinstance(prediction, bool)
            or not isinstance(prediction, int)
            or prediction not in (0, 1)
        ):
            raise ValueError("Invalid prediction class.")

        for value in (probability, threshold):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError("Invalid prediction probability.")

        if not isinstance(status, str) or not status.strip():
            raise ValueError("Invalid prediction status.")

        return {
            "prediction": result,
            "final_answer": (
                f"{status}. "
                f"Failure probability: {probability:.2%}. "
                "This is a model estimate, not a guarantee "
                "that the machine is safe."
            )
        }

    except Exception:
        logger.exception("Prediction node failed.")

        return {
            "error": (
                "ML prediction is temporarily unavailable. "
                "Please try again."
            )
        }
# ============================================================
# 3. SUPERVISOR NODE
# ============================================================

def supervisor_fallback(
    question: str,
    machine_data: dict | None
) -> SupervisorDecision:
    """
    Safely select a non-MCP route when supervisor LLM fails.
    """

    question_lower = question.lower()

    prediction_keywords = [
        "predict",
        "prediction",
        "failure probability",
        "failure risk",
        "machine failure",
    ]

    recommendation_keywords = [
        "recommend",
        "recommendation",
        "preventive maintenance",
        "maintenance action",
        "what should i do",
        "what maintenance action",
        "troubleshoot",
        "how can i",
    ]

    needs_prediction = any(
        keyword in question_lower
        for keyword in prediction_keywords
    )

    needs_recommendation = any(
        keyword in question_lower
        for keyword in recommendation_keywords
    )

    if needs_prediction and needs_recommendation and machine_data:
        intent = "combined"

    elif needs_prediction:
        intent = "prediction"

    elif needs_recommendation:
        intent = "rag"

    elif any(
        keyword in question_lower
        for keyword in [
            "manual",
            "documentation",
            "safety",
            "maintenance procedure",
            "explain",
            "how does",
            "what is",
        ]
    ):
        intent = "rag"

    else:
        intent = "unknown"

    return SupervisorDecision(
        intent=intent,
        mcp_server="none",
        mcp_tool="none",
        arguments={},
    )

def supervisor_node(state: FactoryMindState) -> dict:
    """
    Use Groq LLM to classify user requests and select
    the appropriate agent or MCP tool.
    """

    raw_question = state.get("question", "")
    machine_data = state.get("machine_data")

    if not isinstance(raw_question, str) or not raw_question.strip():
        return {
            "intent": "unknown",
            "error": "Question cannot be empty."
        }

    question = raw_question.strip()
    # --------------------------------------------------------
    # Extract machine and part IDs using Python
    # --------------------------------------------------------

    machine_match = re.search(
        r"\bM-\d{3}\b",
        question,
        re.IGNORECASE
    )

    part_match = re.search(
        r"\bP-\d{3}\b",
        question,
        re.IGNORECASE
    )

    machine_id = (
        machine_match.group().upper()
        if machine_match else None
    )

    part_id = (
        part_match.group().upper()
        if part_match else None
    )

    # --------------------------------------------------------
    # Groq LLM structured-output classification
    # --------------------------------------------------------

    try:
        llm = get_llm().with_structured_output(
            SupervisorDecision,
            method="json_schema",
            strict=False
        )

        prompt = f"""
        You are the supervisor of FactoryMindAI, an industrial
        predictive maintenance agent system.

        Classify the user's request.

        Available intents:
    rag, prediction, combined, maintenance,
    inventory, work_order, unknown.
        Available MCP tools:

        Maintenance server:
        - get_machine_status
        - get_maintenance_history

        Inventory server:
        - check_stock_availability
        - get_part_requirements
        - search_spare_parts

        Rules:
        1. Machine status questions must select
           get_machine_status.
        2. Maintenance history questions must select
           get_maintenance_history.
        3. Stock availability questions must select
           check_stock_availability.
        4. Spare part requirement questions must select
           get_part_requirements.
        5. Spare parts search questions must select
           search_spare_parts.
        6. For MCP requests, select the exact tool name.
        7. Never invent machine IDs or part IDs.
        8. For non-MCP requests, use mcp_tool="none".
        9. Do not create maintenance work orders.
        10. General troubleshooting questions should use RAG.
        11. If the user requests prediction and maintenance
            recommendations together, select combined.
        12. If the user explicitly requests creating,
        raising or scheduling a maintenance work order,
        select intent="work_order".

        13. Never execute or directly create a work order.
        Work-order execution requires human approval.
        User question: {question}
        """

        decision = llm.invoke(prompt)

        # Validate the structured LLM response.
        if isinstance(decision, dict):
            decision = SupervisorDecision.model_validate(decision)

        elif not isinstance(decision, SupervisorDecision):
            raise ValueError("Invalid supervisor response.")

    except Exception:
        logger.exception(
            "Supervisor LLM failed. Using deterministic fallback."
        )

        decision = supervisor_fallback(
            question,
            machine_data
        )

    # Extract only validated decision fields.
    intent = decision.intent
    mcp_server = decision.mcp_server
    mcp_tool = decision.mcp_tool
    arguments = decision.arguments
    question_lower = question.lower()

    # --------------------------------------------------------
    # Deterministic routing safeguards
    # --------------------------------------------------------

    prediction_keywords = [
        "predict",
        "prediction",
        "failure probability",
        "failure risk",
        "machine failure"
    ]

    recommendation_keywords = [
        "recommend",
        "recommendation",
        "preventive maintenance",
        "maintenance action",
        "what should i do",
        "what maintenance action",
        "troubleshoot",
        "how can i"
    ]

    needs_prediction = any(
        keyword in question_lower
        for keyword in prediction_keywords
    )

    needs_recommendation = any(
        keyword in question_lower
        for keyword in recommendation_keywords
    )

    # Combined workflow takes priority when sensor data exists
    if (
        needs_prediction
        and needs_recommendation
        and machine_data
    ):
        intent = "combined"
        mcp_tool = "none"
        mcp_server = "none"

    # General troubleshooting belongs to RAG
    elif (
        not machine_id
        and needs_recommendation
        and not needs_prediction
    ):
        intent = "rag"
        mcp_tool = "none"
        mcp_server = "none"

    # --------------------------------------------------------
    # Validate MCP tool selection
    # --------------------------------------------------------

    maintenance_tools = {
        "get_machine_status",
        "get_maintenance_history"
    }

    inventory_tools = {
        "check_stock_availability",
        "get_part_requirements",
        "search_spare_parts"
    }

    # Infer a tool if the LLM did not select one
    if mcp_tool == "none":

        if intent == "maintenance":

            if any(
                word in question_lower
                for word in [
                    "history",
                    "previous maintenance",
                    "service records"
                ]
            ):
                mcp_tool = "get_maintenance_history"

            else:
                mcp_tool = "get_machine_status"

        elif intent == "inventory":

            if any(
                word in question_lower
                for word in [
                    "stock",
                    "availability",
                    "quantity",
                    "in stock"
                ]
            ):
                mcp_tool = "check_stock_availability"

            elif any(
                word in question_lower
                for word in [
                    "requirement",
                    "replacement",
                    "repair"
                ]
            ):
                mcp_tool = "get_part_requirements"

            else:
                mcp_tool = "search_spare_parts"

    # --------------------------------------------------------
    # Maintenance MCP validation
    # --------------------------------------------------------

    if mcp_tool in maintenance_tools:

        if intent != "maintenance" or not machine_id:
            return {
                "intent": "unknown",
                "error": "A valid machine ID is required."
            }

        return {
            "intent": "maintenance",
            "mcp_server": "maintenance",
            "mcp_tool": mcp_tool,
            "mcp_arguments": {
                "machine_id": machine_id
            }
        }

    # --------------------------------------------------------
    # Inventory MCP validation
    # --------------------------------------------------------

    if mcp_tool in inventory_tools:

        if intent != "inventory":
            return {
                "intent": "unknown",
                "error": "Invalid inventory intent."
            }

        # Stock availability
        if mcp_tool == "check_stock_availability":

            if not part_id:
                return {
                    "intent": "unknown",
                    "error": (
                        "Please provide a part ID, "
                        "such as P-001."
                    )
                }

            quantity_match = re.search(
                r"\bquantity\s*(\d+)\b|"
                r"\b(\d+)\s*(?:units|pieces)\b",
                question,
                re.IGNORECASE
            )

            requested_quantity = 1

            if quantity_match:
                requested_quantity = int(
                    quantity_match.group(1)
                    or quantity_match.group(2)
                )

            if not 1 <= requested_quantity <= 10000:
                return {
                    "intent": "unknown",
                    "error": (
                        "Requested quantity must be "
                        "between 1 and 10000."
                    )
                }

            return {
                "intent": "inventory",
                "mcp_server": "inventory",
                "mcp_tool": mcp_tool,
                "mcp_arguments": {
                    "part_id": part_id,
                    "requested_quantity": requested_quantity
                }
            }

        # Required spare parts for maintenance
        if mcp_tool == "get_part_requirements":

            maintenance_tasks = {
                "bearing_replacement": [
                    "bearing replacement",
                    "replace bearing"
                ],
                "cooling_system_repair": [
                    "cooling system repair",
                    "repair cooling system"
                ],
                "hydraulic_system_repair": [
                    "hydraulic system repair",
                    "repair hydraulic system"
                ],
                "temperature_sensor_replacement": [
                    "temperature sensor replacement",
                    "replace temperature sensor"
                ]
            }

            task = arguments.get("maintenance_task")

            # Verify the LLM's suggested task
            if task not in maintenance_tasks:

                task = next(
                    (
                        task_name
                        for task_name, phrases
                        in maintenance_tasks.items()
                        if any(
                            phrase in question_lower
                            for phrase in phrases
                        )
                    ),
                    None
                )

            if not task:
                return {
                    "intent": "unknown",
                    "error": (
                        "Please specify a supported "
                        "maintenance task."
                    )
                }

            return {
                "intent": "inventory",
                "mcp_server": "inventory",
                "mcp_tool": mcp_tool,
                "mcp_arguments": {
                    "maintenance_task": task
                }
            }

        # Spare parts search
        if mcp_tool == "search_spare_parts":

            search_query = arguments.get(
                "search_query",
                ""
            )

            if not isinstance(search_query, str):
                search_query = ""

            search_query = search_query.strip()[:100]

            return {
                "intent": "inventory",
                "mcp_server": "inventory",
                "mcp_tool": mcp_tool,
                "mcp_arguments": {
                    "search_query": search_query
                }
            }

    # --------------------------------------------------------
    # Reject unexpected MCP tools
    # --------------------------------------------------------

    # Handle explicit maintenance work-order requests.
    if intent == "work_order":
        if not machine_id:
            return {
                "intent": "unknown",
                "error": (
                    "Please provide a valid machine ID "
                    "to create a work order."
                )
            }

        return {
            "intent": "work_order",
            "mcp_server": "maintenance",
            "mcp_tool": "create_maintenance_work_order",
            "mcp_arguments": {
                "machine_id": machine_id,
                "issue": question
            }
        }

    # Existing read-only MCP tools are handled separately.
    if mcp_tool != "none":
        return {
            "intent": "unknown",
            "error": "The selected MCP tool is not allowed."
        }

    if intent == "combined" and not machine_data:
        intent = "rag"

    if intent not in {"rag", "prediction", "combined"}:
        intent = "unknown"

    return {"intent": intent}

# ============================================================
# 4. MCP RESPONSE FORMATTER
# ============================================================

def format_mcp_response(
    tool_name: str,
    result: dict
) -> str:
    """
    Convert structured MCP tool results into readable responses.
    """

    if not isinstance(result, dict):
        return f"MCP tool completed. Result: {result}"

    # Machine status
    if tool_name == "get_machine_status":

        machine_id = result.get("machine_id", "Unknown")
        status = result.get("status", "Unknown")
        temperature = result.get(
            "temperature",
            "Not available"
        )
        vibration = result.get(
            "vibration",
            "Not available"
        )

        return (
            f"Machine {machine_id} is currently in {status} status.\n"
            f"Temperature: {temperature}\n"
            f"Vibration: {vibration}\n"
            "Please review these readings as part of the maintenance check."
        )

    # Maintenance history
    if tool_name == "get_maintenance_history":

        machine_id = result.get("machine_id", "Unknown")
        records = result.get("maintenance_records", [])

        return (
            f"Maintenance history retrieved for machine {machine_id}.\n"
            f"Records: {records if records else result}"
        )

    # Stock availability
    if tool_name == "check_stock_availability":

        part_name = result.get(
            "part_name",
            result.get("part_id", "Unknown part")
        )

        available_quantity = result.get(
            "available_quantity",
            0
        )

        requested_quantity = result.get(
            "requested_quantity",
            1
        )

        available = result.get("available", False)

        if available:
            return (
                f"{part_name} is available in stock.\n"
                f"Available quantity: {available_quantity}\n"
                f"Requested quantity: {requested_quantity}"
            )

        return (
            f"Insufficient stock for {part_name}.\n"
            f"Available quantity: {available_quantity}\n"
            f"Requested quantity: {requested_quantity}\n"
            "Please check inventory or arrange replenishment."
        )

    # Spare parts search
    if tool_name == "search_spare_parts":

        parts = result.get("parts", [])

        if not parts:
            return "No matching spare parts were found."

        lines = ["Matching spare parts found:"]

        for part in parts:
            lines.append(
                f"- {part.get('part_name', 'Unknown part')} "
                f"(ID: {part.get('part_id', 'Unknown')}) | "
                f"Quantity: {part.get('quantity', 'Unknown')} | "
                f"Price: INR {part.get('unit_price', 'Unknown')}"
            )

        return "\n".join(lines)

    # Required parts for maintenance tasks
    if tool_name == "get_part_requirements":

        task = result.get(
            "maintenance_task",
            "Unknown"
        )

        parts = result.get(
            "parts",
            result.get("required_parts", [])
        )

        return (
            "Spare part requirements retrieved successfully.\n"
            f"Maintenance task: {task}\n"
            f"Required parts: {parts if parts else result}"
        )

    # Generic fallback
    lines = ["MCP tool executed successfully."]

    for key, value in result.items():
        readable_key = key.replace("_", " ").title()
        lines.append(f"{readable_key}: {value}")

    return "\n".join(lines)


# ============================================================
# 5. MCP NODE
# ============================================================

def validate_mcp_arguments(tool_name: str, arguments: dict) -> bool:
    """Validate arguments before executing an MCP tool."""

    if not isinstance(arguments, dict):
        return False

    if tool_name in {
        "get_machine_status",
        "get_maintenance_history"
    }:
        return (
            set(arguments.keys()) == {"machine_id"}
            and isinstance(arguments["machine_id"], str)
            and arguments["machine_id"] in {"M-001", "M-002"}
        )

    if tool_name == "search_spare_parts":
        return (
            set(arguments.keys()) == {"search_query"}
            and isinstance(arguments["search_query"], str)
            and bool(arguments["search_query"].strip())
            and len(arguments["search_query"]) <= 100
        )

    if tool_name == "check_stock_availability":
        part_id = arguments.get("part_id")
        quantity = arguments.get("requested_quantity", 1)

        return (
            set(arguments.keys()) in [
                {"part_id"},
                {"part_id", "requested_quantity"}
            ]
            and isinstance(part_id, str)
            and part_id in {"P-001", "P-002", "P-003", "P-004"}
            and isinstance(quantity, int)
            and not isinstance(quantity, bool)
            and 1 <= quantity <= 10000
        )

    if tool_name == "get_part_requirements":
        return (
            set(arguments.keys()) == {"maintenance_task"}
            and isinstance(arguments["maintenance_task"], str)
            and arguments["maintenance_task"] in {
                "bearing_replacement",
                "cooling_system_repair",
                "hydraulic_system_repair",
                "temperature_sensor_replacement"
            }
        )

    return False

async def mcp_node(state: FactoryMindState) -> dict:
    """
    Execute an MCP tool and generate a readable response.
    """

    server_name = state.get("mcp_server")
    tool_name = state.get("mcp_tool")
    arguments = state.get("mcp_arguments", {})

    # Validate MCP server
    if (
        not isinstance(server_name, str)
        or server_name not in ALLOWED_MCP_TOOLS
    ):
        return {
            "error": "Invalid MCP server selected."
        }

    # Validate MCP tool
    if (
        not isinstance(tool_name, str)
        or tool_name not in ALLOWED_MCP_TOOLS[server_name]
    ):
        return {
            "error": "Invalid MCP tool selected for this server."
        }

    # Validate MCP arguments
    if not validate_mcp_arguments(tool_name, arguments):
        return {
            "error": "Invalid arguments provided for the selected MCP tool."
        }

    try:
        server_filename = f"{server_name}_server.py"

        server_params = create_server_parameters(
            server_filename
        )

        async with AsyncExitStack() as stack:

            client = await stack.enter_async_context(
                Client(server_params)
            )

            clients = {
                server_name: client
            }

            result = await call_mcp_tool(
                clients=clients,
                server_name=server_name,
                tool_name=tool_name,
                arguments=arguments
            )
        # Handle errors returned by the MCP tool
        if isinstance(result, dict) and result.get("error"):
            return {
                "error": str(result["error"])
            }
        # Convert MCP results into readable responses
        formatted_answer = format_mcp_response(
            tool_name=tool_name,
            result=result
        )

        return {
            "mcp_result": result,
            "final_answer": formatted_answer
        }

    except Exception:
        logger.exception(
            "MCP execution failed: server=%s tool=%s",
            server_name,
            tool_name
        )

    return {
        "error": "MCP service is temporarily unavailable. Please try again."
    }
def prepare_work_order_node(state: FactoryMindState) -> dict:
    """Prepare and validate a maintenance work order."""

    arguments = state.get("mcp_arguments", {})

    if not isinstance(arguments, dict):
        return {
            "approval_status": "rejected",
            "error": "Invalid work-order arguments."
        }

    machine_id = arguments.get("machine_id")
    issue = arguments.get("issue")

    if (
        machine_id not in {"M-001", "M-002"}
        or not isinstance(issue, str)
        or not issue.strip()
        or len(issue) > 500
    ):
        return {
            "approval_status": "rejected",
            "error": "Invalid machine ID or maintenance issue."
        }

    return {
        "work_order": {
            "machine_id": machine_id,
            "issue": issue.strip()
        },
        "approval_status": "pending",
        "approval_reason": "",
        "work_order_result": {},
        "error": ""
    }


def human_approval_node(state: FactoryMindState) -> dict:
    """Pause the graph and request human approval."""

    work_order = state.get("work_order", {})

    if (
        state.get("approval_status") != "pending"
        or not isinstance(work_order, dict)
        or not work_order
    ):
        return {
            "approval_status": "rejected",
            "approval_reason": "Invalid or missing work-order request."
        }

    decision = interrupt({
        "type": "maintenance_work_order_approval",
        "message": "Please review this maintenance work order.",
        "work_order": work_order
    })

    if (
        not isinstance(decision, dict)
        or type(decision.get("approved")) is not bool
    ):
        return {
            "approval_status": "rejected",
            "approval_reason": "Invalid approval response."
        }

    approved = decision["approved"]
    reason = decision.get("reason", "")

    if not isinstance(reason, str):
        reason = ""

    return {
        "approval_status": "approved" if approved else "rejected",
        "approval_reason": reason[:300]
    }
async def execute_work_order_node(state: FactoryMindState) -> dict:
    """
    Execute work-order creation only after verified human approval.
    """

    # Security gate: approval must be explicitly recorded.
    if state.get("approval_status") != "approved":
        return {
            "error": "Work-order execution blocked: human approval is required."
        }

    work_order = state.get("work_order", {})

    if not isinstance(work_order, dict):
        return {
            "error": "Invalid work-order data."
        }

    machine_id = work_order.get("machine_id")
    issue = work_order.get("issue")

    # Revalidate data immediately before execution.
    if (
        set(work_order.keys()) != {"machine_id", "issue"}
        or machine_id not in {"M-001", "M-002"}
        or not isinstance(issue, str)
        or not issue.strip()
        or len(issue) > 500
    ):
        return {
            "error": "Work-order validation failed. Execution blocked."
        }

    try:
        server_params = create_server_parameters(
            "maintenance_server.py"
        )

        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(
                Client(server_params)
            )

            result = await call_mcp_tool(
                clients={"maintenance": client},
                server_name="maintenance",
                tool_name="create_maintenance_work_order",
                arguments={
                    "machine_id": machine_id,
                    "issue": issue.strip(),
                    "approved": True
                }
            )

        if isinstance(result, dict) and result.get("error"):
            return {
                "work_order_result": result,
                "error": str(result["error"])
            }

        return {
            "work_order_result": result,
            "final_answer": (
                "Maintenance work order successfully created "
                "after human approval.\n"
                f"Machine: {machine_id}\n"
                f"Issue: {issue.strip()}\n"
                f"Result: {result}"
            )
        }

    except Exception:
        logger.exception("Approved work-order execution failed.")

        return {
            "error": (
                "Work-order execution failed. "
                "Please check the maintenance service."
            )
        }