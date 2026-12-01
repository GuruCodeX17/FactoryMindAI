
import logging
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from langgraph.types import Command

from src.factorymindai.agent.graph import factorymind_graph


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agent", tags=["Agent"])


# --------------------------------------------------
# Request schemas
# --------------------------------------------------

class MachineDataInput(BaseModel):
    machine_type: Literal["L", "M", "H"]
    air_temperature: float = Field(gt=0)
    process_temperature: float = Field(gt=0)
    rotational_speed: float = Field(gt=0)
    torque: float = Field(gt=0)
    tool_wear: float = Field(ge=0)


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    machine_data: MachineDataInput | None = None
    top_k: int = Field(default=3, ge=1, le=10)


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    approved: bool
    reason: str = Field(default="", max_length=300)


# --------------------------------------------------
# Response builder
# --------------------------------------------------

def build_agent_response(
    question: str,
    result: dict,
    thread_id: str,
) -> dict:

    interrupts = result.get("__interrupt__", [])

    interrupt_details = [
        item.value if hasattr(item, "value") else item
        for item in interrupts
    ]

    # Workflow is waiting for human approval.
    if interrupt_details:
        return {
            "question": question,
            "thread_id": thread_id,
            "intent": result.get("intent", "unknown"),
            "status": "pending_approval",
            "approval_required": True,
            "approval_details": interrupt_details[0],
            "answer": (
                "Human approval is required before "
                "creating the maintenance work order."
            ),
            "prediction": result.get("prediction"),
            "sources": result.get("sources", []),
            "work_order_result": result.get("work_order_result", {}),
            "error": result.get("error") or None,
        }

    # Determine final workflow status.
    approval_status = result.get("approval_status")

    if approval_status == "rejected":
        status = "rejected"
    elif result.get("error"):
        status = "failed"
    else:
        status = "completed"

    return {
        "question": question,
        "thread_id": thread_id,
        "intent": result.get("intent", "unknown"),
        "status": status,
        "approval_required": False,
        "approval_status": approval_status,
        "approval_details": None,
        "answer": (
            result.get("final_answer")
            or result.get("error")
            or "Unable to generate an answer."
        ),
        "prediction": result.get("prediction"),
        "sources": result.get("sources", []),
        "work_order_result": result.get("work_order_result", {}),
        "error": result.get("error") or None,
    }


# --------------------------------------------------
# Ask Agent API
# --------------------------------------------------

@router.post("/ask")
async def ask_agent(request: AgentRequest):

    try:
        machine_data = (
            request.machine_data.model_dump()
            if request.machine_data is not None
            else None
        )

        # Generate a unique workflow ID.
        thread_id = str(uuid.uuid4())

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        # Execute the LangGraph workflow.
        result = await factorymind_graph.ainvoke(
            {
                "question": request.question,
                "machine_data": machine_data,
                "top_k": request.top_k,
            },
            config=config,
        )

        return build_agent_response(
            question=request.question,
            result=result,
            thread_id=thread_id,
        )

    except Exception:
        logger.exception("Agent processing failed")

        raise HTTPException(
            status_code=500,
            detail="Agent processing failed. Please try again later.",
        )


# --------------------------------------------------
# Human Approval API
# --------------------------------------------------

@router.post("/approve")
async def approve_work_order(request: ApprovalRequest):

    try:
        # Validate and normalize the workflow ID.
        try:
            thread_id = str(uuid.UUID(request.thread_id))

        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail="Invalid thread ID.",
            ) from error

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        # Retrieve saved LangGraph checkpoint.
        snapshot = await factorymind_graph.aget_state(config)

        if not snapshot.values:
            raise HTTPException(
                status_code=404,
                detail="No saved workflow was found for this thread ID.",
            )

        # Ensure workflow is waiting for approval.
        if (
            "human_approval" not in snapshot.next
            or snapshot.values.get("approval_status") != "pending"
            or not snapshot.values.get("work_order")
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "This workflow is not waiting "
                    "for work-order approval."
                ),
            )

        question = snapshot.values.get("question", "")

        # Resume the interrupted workflow.
        result = await factorymind_graph.ainvoke(
            Command(
                resume={
                    "approved": request.approved,
                    "reason": request.reason,
                }
            ),
            config=config,
        )

        return build_agent_response(
            question=question,
            result=result,
            thread_id=thread_id,
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Work-order approval processing failed")

        raise HTTPException(
            status_code=500,
            detail=(
                "Approval processing failed. "
                "Please try again later."
            ),
        )
