"""Agent state and LangGraph node input/output schemas."""

import operator
from typing import Annotated, Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage


# ============================================================================
# Type Aliases
# ============================================================================
SpecialistType = Literal["researcher", "data_analyst", "analyst", "writer", "coder"]
TaskComplexity = Literal["low", "medium", "high"]
TaskStatus = Literal["pending", "in_progress", "completed", "failed", "rejected"]
ReviewStatus = Literal["approved", "rejected", "escalate"]


# ============================================================================
# Task & Plan Models
# ============================================================================
class SubTask(BaseModel):
    id: str = Field(
        description="Unique identifier for the subtask, e.g. 'subtask_1'",
    )
    description: str = Field(
        description="Detailed, actionable description of what the specialist must accomplish",
    )
    assigned_specialist: SpecialistType = Field(
        description="Domain specialist assigned to execute this subtask: 'researcher', 'data_analyst', 'analyst', 'coder', or 'writer'",
    )
    required_inputs: List[str] = Field(
        default_factory=list,
        description="List of prerequisite subtask IDs (e.g., ['subtask_1']) or input keys needed before execution",
    )
    expected_output_format: str = Field(
        default="text",
        description="Expected format of the deliverable: e.g., 'markdown', 'json', 'python_code', 'text', 'csv'",
    )
    estimated_complexity: TaskComplexity = Field(
        default="medium",
        description="Estimated difficulty and resource cost: 'low', 'medium', or 'high'",
    )
    expected_complexity: Optional[TaskComplexity] = Field(
        default=None,
        description="Alias for estimated_complexity",
    )
    status: TaskStatus = Field(
        default="pending",
        description="Execution status: pending, in_progress, completed, failed, rejected",
    )
    result: Optional[Any] = Field(
        default=None,
        description="Result generated upon subtask completion",
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if execution failed",
    )

    def model_post_init(self, __context: Any) -> None:
        """Keep estimated_complexity and expected_complexity synchronized."""
        if self.expected_complexity and not self.estimated_complexity:
            object.__setattr__(self, "estimated_complexity", self.expected_complexity)
        elif self.estimated_complexity and not self.expected_complexity:
            object.__setattr__(self, "expected_complexity", self.estimated_complexity)

class ExecutionPlan(BaseModel):
    tasks: List[SubTask] = Field(
        default_factory=list,
        description="Ordered list of sequential, atomic subtasks to be executed by specialists",
    )
    current_task_index: int = Field(
        default=0,
        description="Index of the subtask currently active in execution",
    )
    reasoning: str = Field(
        default="",
        description="Strategic rationale explaining how the task was decomposed and how specialists collaborate",
    )


# Alias for backward compatibility
ExecuationPlan = ExecutionPlan


# ============================================================================
# Defined Input / Output Schemas for LangGraph Nodes
# ============================================================================

# --- Task Intake Schemas ---
class TaskIntakeInput(BaseModel):
    user_request: str = Field(description="The original user request prompt")
    task_id: Optional[str] = Field(default=None, description="Optional custom task identifier")
    session_id: Optional[str] = Field(default=None, description="Session tracking identifier")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Contextual intake metadata")


class TaskIntakeOutput(BaseModel):
    task_id: str
    user_request: str
    session_id: Optional[str] = None
    status: str = "intake_completed"


# --- Supervisor Layer Schemas ---
class SupervisorInput(BaseModel):
    task_id: str
    user_request: str
    context: Dict[str, Any] = Field(default_factory=dict)


class SupervisorOutput(BaseModel):
    execution_plan: ExecutionPlan
    reasoning: str = ""


class SupervisorSynthesisInput(BaseModel):
    user_request: str
    specialist_outputs: Dict[str, Any] = Field(default_factory=dict)


class SupervisorSynthesisOutput(BaseModel):
    final_output: str


# --- Delivery Schemas ---
class DeliveryInput(BaseModel):
    task_id: str
    user_request: str
    final_output: str
    specialist_outputs: Dict[str, Any] = Field(default_factory=dict)
    execution_plan: Optional[ExecutionPlan] = None


class DeliveryOutput(BaseModel):
    task_id: str
    delivered_content: str
    status: Literal["delivered", "failed", "escalated"] = "delivered"
    total_subtasks: int = 0
    completed_subtasks: int = 0
    confidence_score: float = 1.0
    summary: str = ""
    timestamp: str = ""


# --- Specialist Layer Schemas ---
class SpecialistInput(BaseModel):
    subtask_id: str
    subtask_description: str
    specialist_type: SpecialistType
    inputs: Dict[str, Any] = Field(default_factory=dict)
    reviewer_feedback: Optional[str] = None
    retry_approach: Optional[str] = None


class SpecialistOutput(BaseModel):
    subtask_id: str
    specialist_type: SpecialistType
    status: Literal["success", "error"] = "success"
    output: Any = None
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None
    approach_used: Optional[str] = None


# --- Reviewer Layer Schemas ---
class ReviewerInput(BaseModel):
    subtask_id: str
    subtask_description: str
    specialist_type: SpecialistType
    specialist_output: Any
    expected_format: str = "text"
    criteria: List[str] = Field(default_factory=list)


class ReviewerOutput(BaseModel):
    subtask_id: str
    status: ReviewStatus = "approved"
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)
    feedback: str = ""
    suggestions: List[str] = Field(default_factory=list)


# ============================================================================
# Global Orchestrator AgentState
# ============================================================================
class AgentState(BaseModel):
    task_id: str = ""
    user_request: str = ""
    session_id: Optional[str] = None

    # Langchain message history
    messages: Annotated[List[BaseMessage], operator.add] = Field(default_factory=list)

    # Long-term memory context retrieved
    retrieved_memories: List[Dict[str, Any]] = Field(default_factory=list)

    # Execution plan generated by the supervisor (Layer 1)
    execution_plan: Optional[ExecutionPlan] = None

    # Lifecycle stage tracking: intake -> planning -> executing -> reviewing -> synthesizing -> delivered / escalated
    execution_stage: str = "intake"

    # Active execution outputs (Layer 2)
    current_subtask_id: Optional[str] = None
    current_specialist_output: Optional[SpecialistOutput] = None
    specialist_outputs: Dict[str, Any] = Field(default_factory=dict)
    parallel_batch_ids: List[str] = Field(default_factory=list)

    # Reviewer validation & confidence tracking (Layer 3)
    review_status: ReviewStatus = "approved"
    review_feedback: Optional[str] = None
    confidence_score: float = 1.0
    min_confidence_threshold: float = 0.6
    reviewer_output: Optional[ReviewerOutput] = None

    # Error management & adaptive retry loops
    retry_counts: Dict[str, int] = Field(default_factory=dict)
    retry_approaches: Dict[str, str] = Field(default_factory=dict)
    max_retries: int = 2
    error_log: List[str] = Field(default_factory=list)

    # Final synthesized deliverable and delivery payload
    final_output: Optional[str] = None
    delivery_payload: Optional[Dict[str, Any]] = None
