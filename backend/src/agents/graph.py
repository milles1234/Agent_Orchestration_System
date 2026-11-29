"""LangGraph multi-agent orchestrator: Full lifecycle workflow.

Workflow Stages:
task intake -> planning -> parallel/sequential specialist agents execution -> review -> synthesis -> delivery

Conditional Edges:
1. If a specialist fails: retry with a different approach.
2. If the reviewer rejects output: route back to the specialist with feedback.
3. If confidence is low: route to human escalation.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Literal, Optional
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph, END

from backend.src.agents.state import (
    AgentState,
    DeliveryInput,
    DeliveryOutput,
    ExecutionPlan,
    ReviewerInput,
    ReviewerOutput,
    SpecialistInput,
    SpecialistOutput,
    SubTask,
    SupervisorInput,
    SupervisorOutput,
    SupervisorSynthesisInput,
    SupervisorSynthesisOutput,
    TaskIntakeInput,
    TaskIntakeOutput,
)
from backend.src.agents.supervisor.planner import TaskDecompositionEngine
from backend.src.agents.specialist.researcher import ResearchSpecialist
from backend.src.agents.specialist.data_analyst import DataAnalystSpecialist
from backend.src.agents.specialist.writer import WriterSpecialist
from backend.src.agents.specialist.coder import CoderSpecialist
from backend.src.agents.reviewer.evaluator import ReviewerEvaluator
from backend.src.memory import get_working_memory_for_task, clear_task_working_memory


# ============================================================================
# Routing Functions
# ============================================================================

def route_after_planning(state: AgentState) -> str:  
    """Evaluate supervisor planning output and route to execution or escalation."""
    if not state.execution_plan or not state.execution_plan.tasks:
        return "human_escalation"
    return "execution_router"


def route_to_assigned_specialist(state: AgentState) -> str:
    """Delegation Router: Inspects the active subtask or parallel batch and delegates

    to the corresponding specialist node or parallel execution runner.
    """
    plan = state.execution_plan
    if not plan or plan.current_task_index >= len(plan.tasks):
        return "synthesize"

    # Check if multiple independent subtasks are batched for parallel execution
    if state.parallel_batch_ids and len(state.parallel_batch_ids) > 1:
        return "parallel_specialist_runner"

    current_task = plan.tasks[plan.current_task_index]
    assigned = current_task.assigned_specialist.lower().strip()

    if assigned in ("researcher", "research"):
        return "researcher"
    elif assigned in ("analyst", "data_analyst", "data"):
        return "analyst"
    elif assigned in ("coder", "code", "code_execution"):
        return "coder"
    elif assigned in ("writer", "writing"):
        return "writer"

    return "researcher"


def route_after_specialist_execution(state: AgentState) -> str:
    """Conditional Edge:

    If a specialist fails, retry with a different approach.
    Otherwise, proceed to review.
    """
    plan = state.execution_plan
    if not plan or plan.current_task_index >= len(plan.tasks):
        return "synthesize"

    current_task = plan.tasks[plan.current_task_index]
    last_output = state.current_specialist_output

    # Check for specialist failure
    if last_output and last_output.status == "error":
        retries = state.retry_counts.get(current_task.id, 0)
        if retries < state.max_retries:
            return "retry_with_different_approach"
        else:
            return "human_escalation"

    return "reviewer"


def route_after_review(state: AgentState) -> str:
    """Conditional Edges:

    1. If confidence is low (< min_confidence_threshold or status='escalate') -> human escalation.
    2. If the reviewer rejects output -> route back to specialist with feedback.
    3. If approved -> proceed to supervisor decision / next subtask.
    """
    plan = state.execution_plan
    if not plan:
        return "human_escalation"

    # Requirement 4: Low confidence -> Route to human escalation
    if state.confidence_score < state.min_confidence_threshold or state.review_status == "escalate":
        return "human_escalation"

    # Requirement 3: Reviewer rejects output -> Route back to specialist with feedback
    if state.review_status == "rejected":
        current_task = plan.tasks[plan.current_task_index]
        retries = state.retry_counts.get(current_task.id, 0)
        if retries < state.max_retries:
            return "retry_with_feedback"
        else:
            return "human_escalation"

    # Approved -> advance or synthesize
    return "supervisor_decision"


def route_supervisor_decision(state: AgentState) -> str:
    """Determine whether more subtasks remain or if all deliverables are ready for synthesis."""
    plan = state.execution_plan
    if not plan:
        return "human_escalation"

    if plan.current_task_index < len(plan.tasks):
        return "execution_router"

    return "synthesize"


# ============================================================================
# Graph Builder
# ============================================================================

def build_orchestrator_graph(
    supervisor_llm: Optional[BaseChatModel] = None,
    specialist_llm: Optional[BaseChatModel] = None,
    reviewer_llm: Optional[BaseChatModel] = None,
    tools: Optional[Dict[str, List[BaseTool]]] = None,
) -> StateGraph:
    """Build and compile the multi-agent orchestration workflow:

    Task Intake -> Planning -> Parallel/Sequential Specialist Execution -> Review -> Synthesis -> Delivery
    """
    tools = tools or {}

    supervisor = TaskDecompositionEngine(llm=supervisor_llm)
    reviewer = ReviewerEvaluator(llm=reviewer_llm)

    specialists = {
        "researcher": ResearchSpecialist(
            name="researcher",
            llm=specialist_llm,
            tools=tools.get("researcher", []),
        ),
        "analyst": DataAnalystSpecialist(
            name="analyst",
            llm=specialist_llm,
            tools=tools.get("analyst", tools.get("data_analyst", [])),
        ),
        "coder": CoderSpecialist(
            name="coder",
            llm=specialist_llm,
            tools=tools.get("coder", []),
        ),
        "writer": WriterSpecialist(
            name="writer",
            llm=specialist_llm,
            tools=tools.get("writer", []),
        ),
    }

    # ========================================================================
    # 1. Task Intake Node
    # ========================================================================
    def task_intake_node(state: AgentState) -> Dict[str, Any]:
        """Task Intake: Ingests the initial request, assigns task tracking ID, initializes working memory, and validates input schema."""
        t_id = state.task_id or f"task_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

        intake_input = TaskIntakeInput(
            user_request=state.user_request,
            task_id=t_id,
            session_id=state.session_id,
        )

        _ = TaskIntakeOutput(
            task_id=intake_input.task_id or t_id,
            user_request=intake_input.user_request,
            session_id=intake_input.session_id,
            status="intake_completed",
        )

        # Initialize shared short-term working memory scoped to this task in Redis
        try:
            working_mem = get_working_memory_for_task(t_id)
            working_mem.initialize(metadata={"session_id": state.session_id})
        except Exception:
            pass

        return {
            "task_id": t_id,
            "execution_stage": "planning",
        }

    # ========================================================================
    # 2. Planning Node (Supervisor)
    # ========================================================================
    def supervisor_planning_node(state: AgentState) -> Dict[str, Any]:
        """Planning: Supervisor decomposes complex task into an ordered execution plan and persists to working memory."""
        _ = SupervisorInput(
            task_id=state.task_id or "task_0",
            user_request=state.user_request,
            context={"memories": state.retrieved_memories},
        )

        supervisor_output: SupervisorOutput = supervisor.plan_task(state)
        plan = supervisor_output.execution_plan

        # Store execution plan in shared working memory for all agents to inspect
        try:
            if plan and state.task_id:
                working_mem = get_working_memory_for_task(state.task_id)
                working_mem.set_execution_plan(plan)
        except Exception:
            pass

        # Identify if any subtasks can run in parallel at the start
        first_batch = _detect_parallel_batch(plan, 0) if plan and plan.tasks else []

        first_subtask_id = plan.tasks[0].id if plan and plan.tasks else None

        return {
            "execution_plan": plan,
            "current_subtask_id": first_subtask_id,
            "parallel_batch_ids": first_batch,
            "execution_stage": "executing",
        }

    # ========================================================================
    # 3. Execution Router Node
    # ========================================================================
    def execution_router_node(state: AgentState) -> Dict[str, Any]:
        """Routes execution to sequential specialists or parallel runner."""
        plan = state.execution_plan
        if not plan or plan.current_task_index >= len(plan.tasks):
            return {}

        batch = _detect_parallel_batch(plan, plan.current_task_index)
        return {"parallel_batch_ids": batch}

    # ========================================================================
    # 4. Specialist Execution Nodes (Sequential & Parallel)
    # ========================================================================
    def make_specialist_node(specialist_key: str):
        """Factory creating node for individual specialist execution."""
        def specialist_node_fn(state: AgentState) -> Dict[str, Any]:
            plan = state.execution_plan
            if not plan or plan.current_task_index >= len(plan.tasks):
                return {}

            current_task = plan.tasks[plan.current_task_index]
            specialist = specialists[specialist_key]

            feedback = state.review_feedback if state.review_status == "rejected" else None
            approach = state.retry_approaches.get(current_task.id)

            spec_input = SpecialistInput(
                subtask_id=current_task.id,
                subtask_description=current_task.description,
                specialist_type=current_task.assigned_specialist,
                inputs=state.specialist_outputs,
                reviewer_feedback=feedback,
                retry_approach=approach,
            )

            result: SpecialistOutput = specialist.execute(
                subtask_description=spec_input.subtask_description,
                inputs=spec_input.inputs,
                subtask_id=spec_input.subtask_id,
                reviewer_feedback=spec_input.reviewer_feedback,
                retry_approach=spec_input.retry_approach,
            )

            updated_outputs = dict(state.specialist_outputs)
            if result.status == "success":
                updated_outputs[current_task.id] = result.output
                # Save completed output into shared task working memory in Redis
                try:
                    if state.task_id:
                        working_mem = get_working_memory_for_task(state.task_id)
                        working_mem.set_subtask_output(current_task.id, result.output)
                except Exception:
                    pass

            return {
                "current_subtask_id": current_task.id,
                "current_specialist_output": result,
                "specialist_outputs": updated_outputs,
            }

        return specialist_node_fn

    def parallel_specialist_runner_node(state: AgentState) -> Dict[str, Any]:
        """Executes independent specialist subtasks in parallel using concurrent workers."""
        plan = state.execution_plan
        if not plan:
            return {}

        tasks_to_run = [
            t for t in plan.tasks
            if t.id in state.parallel_batch_ids
        ]

        updated_outputs = dict(state.specialist_outputs)
        last_result: Optional[SpecialistOutput] = None

        def run_single_subtask(subtask: SubTask) -> SpecialistOutput:
            assigned = subtask.assigned_specialist.lower().strip()
            spec_key = "researcher"
            if assigned in ("analyst", "data_analyst", "data"):
                spec_key = "analyst"
            elif assigned in ("coder", "code", "code_execution"):
                spec_key = "coder"
            elif assigned in ("writer", "writing"):
                spec_key = "writer"

            spec = specialists.get(spec_key, specialists["researcher"])
            approach = state.retry_approaches.get(subtask.id)
            feedback = state.review_feedback if state.review_status == "rejected" else None

            return spec.execute(
                subtask_description=subtask.description,
                inputs=updated_outputs,
                subtask_id=subtask.id,
                reviewer_feedback=feedback,
                retry_approach=approach,
            )

        with ThreadPoolExecutor(max_workers=min(len(tasks_to_run), 4)) as pool:
            results = list(pool.map(run_single_subtask, tasks_to_run))

        for res in results:
            last_result = res
            if res.status == "success":
                updated_outputs[res.subtask_id] = res.output
                try:
                    if state.task_id:
                        working_mem = get_working_memory_for_task(state.task_id)
                        working_mem.set_subtask_output(res.subtask_id, res.output)
                except Exception:
                    pass

        return {
            "current_specialist_output": last_result,
            "specialist_outputs": updated_outputs,
            "parallel_batch_ids": [],
        }

    # ========================================================================
    # 5. Retry Adaptation Node (Requirement 2: Different Approach on Failure)
    # ========================================================================
    def retry_with_different_approach_node(state: AgentState) -> Dict[str, Any]:
        """Adapts the specialist execution strategy when a failure is detected."""
        plan = state.execution_plan
        if not plan:
            return {}

        current_task = plan.tasks[plan.current_task_index]
        retries = state.retry_counts.get(current_task.id, 0) + 1
        new_retries = dict(state.retry_counts)
        new_retries[current_task.id] = retries

        # Select a different approach based on retry attempt
        approaches = [
            "fallback_tools: Disallow complex multi-step calls; use isolated core primitives and robust defaults.",
            "step_by_step_reasoning: Break down internal logic step-by-step; verify intermediate variables.",
            "simplified_scope: Focus strictly on essential output attributes without auxiliary decorations.",
        ]
        chosen_approach = approaches[(retries - 1) % len(approaches)]

        new_approaches = dict(state.retry_approaches)
        new_approaches[current_task.id] = chosen_approach

        err_msg = (
            f"Specialist [{current_task.assigned_specialist}] failed on {current_task.id} (attempt {retries}). "
            f"Retrying with alternate approach: {chosen_approach}"
        )
        error_updates = list(state.error_log)
        error_updates.append(err_msg)

        # Log error in shared working memory
        try:
            if state.task_id:
                working_mem = get_working_memory_for_task(state.task_id)
                working_mem.add_error_log(err_msg)
        except Exception:
            pass

        return {
            "retry_counts": new_retries,
            "retry_approaches": new_approaches,
            "error_log": error_updates,
        }

    # ========================================================================
    # 6. Retry with Reviewer Feedback Node (Requirement 3: Rejection Feedback)
    # ========================================================================
    def retry_with_feedback_node(state: AgentState) -> Dict[str, Any]:
        """Prepares state for re-executing specialist incorporating reviewer critique."""
        plan = state.execution_plan
        if not plan:
            return {}

        current_task = plan.tasks[plan.current_task_index]
        retries = state.retry_counts.get(current_task.id, 0) + 1
        new_retries = dict(state.retry_counts)
        new_retries[current_task.id] = retries

        err_msg = (
            f"Subtask {current_task.id} rejected by Reviewer (attempt {retries}). "
            f"Feedback provided: {state.review_feedback}"
        )
        error_updates = list(state.error_log)
        error_updates.append(err_msg)

        # Log rejection in shared working memory
        try:
            if state.task_id:
                working_mem = get_working_memory_for_task(state.task_id)
                working_mem.add_error_log(err_msg)
        except Exception:
            pass

        return {
            "retry_counts": new_retries,
            "error_log": error_updates,
        }

    # ========================================================================
    # 7. Reviewer Node
    # ========================================================================
    def reviewer_node(state: AgentState) -> Dict[str, Any]:
        """Reviewer validates specialist output and scores confidence."""
        plan = state.execution_plan
        if not plan or plan.current_task_index >= len(plan.tasks):
            return {"review_status": "approved", "confidence_score": 1.0}

        current_task = plan.tasks[plan.current_task_index]
        specialist_raw_output = state.specialist_outputs.get(current_task.id)

        _ = ReviewerInput(
            subtask_id=current_task.id,
            subtask_description=current_task.description,
            specialist_type=current_task.assigned_specialist,
            specialist_output=specialist_raw_output,
            expected_format=current_task.expected_output_format,
        )

        eval_result = reviewer.evaluate(state)
        eval_result["execution_stage"] = "reviewing"
        return eval_result

    # ========================================================================
    # 8. Supervisor Decision & Task Advancement Node
    # ========================================================================
    def supervisor_decision_node(state: AgentState) -> Dict[str, Any]:
        """Supervisor updates task completion, advances task index, and prepares next step."""
        plan = state.execution_plan
        if not plan:
            return {"review_status": "escalate"}

        current_task = plan.tasks[plan.current_task_index]
        current_task.status = "completed"
        current_task.result = state.specialist_outputs.get(current_task.id)

        # Synchronize completed subtask deliverable with shared task working memory in Redis
        try:
            if state.task_id:
                working_mem = get_working_memory_for_task(state.task_id)
                working_mem.set_subtask_output(current_task.id, current_task.result)
        except Exception:
            pass

        plan.current_task_index += 1

        next_subtask_id = (
            plan.tasks[plan.current_task_index].id
            if plan.current_task_index < len(plan.tasks)
            else None
        )

        return {
            "execution_plan": plan,
            "current_subtask_id": next_subtask_id,
            "review_feedback": None,
        }

    # ========================================================================
    # 9. Synthesis Node
    # ========================================================================
    def supervisor_synthesize_node(state: AgentState) -> Dict[str, Any]:
        """Supervisor synthesizes all reviewed deliverables into final deliverable."""
        synth_output: SupervisorSynthesisOutput = supervisor.synthesize_final_output(state)
        return {
            "final_output": synth_output.final_output,
            "execution_stage": "synthesizing",
        }

    # ========================================================================
    # 10. Delivery Node
    # ========================================================================
    def delivery_node(state: AgentState) -> Dict[str, Any]:
        """Delivery: Packages final verified deliverable, execution metrics, and sets final status."""
        plan = state.execution_plan
        total_tasks = len(plan.tasks) if plan else 0
        completed_tasks = sum(1 for t in plan.tasks if t.status == "completed") if plan else 0

        delivery_out = DeliveryOutput(
            task_id=state.task_id,
            delivered_content=state.final_output or "",
            status="delivered",
            total_subtasks=total_tasks,
            completed_subtasks=completed_tasks,
            confidence_score=state.confidence_score,
            summary=f"Successfully delivered task {state.task_id} with {completed_tasks}/{total_tasks} subtasks verified.",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        # Clear short-term working memory in Redis upon task completion as specified in SKILL.md
        try:
            if state.task_id:
                clear_task_working_memory(state.task_id)
        except Exception:
            pass

        return {
            "delivery_payload": delivery_out.model_dump(),
            "execution_stage": "delivered",
        }

    # ========================================================================
    # 11. Human Escalation Node
    # ========================================================================
    def human_escalation_node(state: AgentState) -> Dict[str, Any]:
        """Handles low confidence or unrecoverable specialist errors requiring human intervention."""
        reason = (
            f"Low confidence ({state.confidence_score:.2f} < {state.min_confidence_threshold:.2f})"
            if state.confidence_score < state.min_confidence_threshold
            else f"Reviewer rejection / execution error: {state.review_feedback}"
        )

        escalation_content = (
            f"# Human Escalation Required for Task: {state.task_id}\n\n"
            f"**Reason**: {reason}\n"
            f"**Confidence Score**: {state.confidence_score:.2f}\n"
            f"**Error Log**: {state.error_log}\n"
            f"**Completed Work So Far**:\n{state.specialist_outputs}\n\n"
            "---\n*Escalated by Agent Orchestration System for human supervisor resolution.*"
        )

        delivery_out = DeliveryOutput(
            task_id=state.task_id,
            delivered_content=escalation_content,
            status="escalated",
            confidence_score=state.confidence_score,
            summary=f"Task escalated for human intervention: {reason}",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        return {
            "review_status": "escalate",
            "final_output": escalation_content,
            "delivery_payload": delivery_out.model_dump(),
            "execution_stage": "escalated",
        }

    # ========================================================================
    # LangGraph StateGraph Construction
    # ========================================================================
    workflow = StateGraph(AgentState)

    # 1. Add all lifecycle nodes
    workflow.add_node("task_intake", task_intake_node)
    workflow.add_node("supervisor_planner", supervisor_planning_node)
    workflow.add_node("execution_router", execution_router_node)
    workflow.add_node("researcher", make_specialist_node("researcher"))
    workflow.add_node("analyst", make_specialist_node("analyst"))
    workflow.add_node("coder", make_specialist_node("coder"))
    workflow.add_node("writer", make_specialist_node("writer"))
    workflow.add_node("parallel_specialist_runner", parallel_specialist_runner_node)
    workflow.add_node("retry_with_different_approach", retry_with_different_approach_node)
    workflow.add_node("retry_with_feedback", retry_with_feedback_node)
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("supervisor_decision", supervisor_decision_node)
    workflow.add_node("synthesize", supervisor_synthesize_node)
    workflow.add_node("delivery", delivery_node)
    workflow.add_node("human_escalation", human_escalation_node)

    # 2. Entry point: task intake -> planning
    workflow.set_entry_point("task_intake")
    workflow.add_edge("task_intake", "supervisor_planner")

    # 3. Planning -> Execution Router
    workflow.add_conditional_edges(
        "supervisor_planner",
        route_after_planning,
        {
            "execution_router": "execution_router",
            "human_escalation": "human_escalation",
        },
    )

    # 4. Execution Router -> Parallel / Sequential Specialist Nodes
    workflow.add_conditional_edges(
        "execution_router",
        route_to_assigned_specialist,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "coder": "coder",
            "writer": "writer",
            "parallel_specialist_runner": "parallel_specialist_runner",
            "synthesize": "synthesize",
        },
    )

    # 5. Requirement 2: Specialist execution -> Reviewer OR Retry with Different Approach
    for spec_node in ["researcher", "analyst", "coder", "writer", "parallel_specialist_runner"]:
        workflow.add_conditional_edges(
            spec_node,
            route_after_specialist_execution,
            {
                "reviewer": "reviewer",
                "retry_with_different_approach": "retry_with_different_approach",
                "human_escalation": "human_escalation",
                "synthesize": "synthesize",
            },
        )

    # Retry with different approach loops back to execution router
    workflow.add_edge("retry_with_different_approach", "execution_router")

    # 6. Requirements 3 & 4: Reviewer -> Supervisor Decision, Retry with Feedback, or Human Escalation
    workflow.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "supervisor_decision": "supervisor_decision",
            "retry_with_feedback": "retry_with_feedback",
            "human_escalation": "human_escalation",
        },
    )

    # Retry with feedback loops back to execution router
    workflow.add_edge("retry_with_feedback", "execution_router")

    # 7. Supervisor Decision -> Execution Router (Next Specialist) or Synthesize
    workflow.add_conditional_edges(
        "supervisor_decision",
        route_supervisor_decision,
        {
            "execution_router": "execution_router",
            "synthesize": "synthesize",
            "human_escalation": "human_escalation",
        },
    )

    # 8. Synthesis -> Delivery -> END
    workflow.add_edge("synthesize", "delivery")
    workflow.add_edge("delivery", END)
    workflow.add_edge("human_escalation", END)

    return workflow.compile()


def _detect_parallel_batch(plan: ExecutionPlan, current_idx: int) -> List[str]:
    """Detects subtasks that share the same dependencies and can execute in parallel."""
    if not plan or current_idx >= len(plan.tasks):
        return []

    target_task = plan.tasks[current_idx]
    target_deps = set(target_task.required_inputs)

    batch = [target_task.id]
    for idx in range(current_idx + 1, len(plan.tasks)):
        candidate = plan.tasks[idx]
        # If candidate has the exact same prerequisites and doesn't depend on target_task
        if set(candidate.required_inputs) == target_deps and target_task.id not in candidate.required_inputs:
            batch.append(candidate.id)
        else:
            break

    return batch
