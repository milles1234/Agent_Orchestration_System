---
name: agent-architecture
description: Full lifecycle multi-agent orchestration in LangGraph with task intake, planning, parallel/sequential specialist execution, review, synthesis, and delivery, featuring adaptive failure recovery, reviewer feedback loops, and low-confidence human escalation.
---

# Agent Architecture & Lifecycle Workflow

This document details the LangGraph orchestration architecture (`backend/src/agents/graph.py`) implementing the full lifecycle:

$$\text{Task Intake} \longrightarrow \text{Planning} \longrightarrow \text{Specialist Execution (Parallel/Sequential)} \longrightarrow \text{Review} \longrightarrow \text{Synthesis} \longrightarrow \text{Delivery}$$

---

## 1. Complete Workflow Diagram

```mermaid
flowchart TD
    %% Lifecycle Nodes
    Intake([1. Task Intake]) --> Planner[2. Supervisor Planning]
    Planner --> ExecRouter{Execution Router}

    %% Specialist Layer (Parallel / Sequential)
    subgraph Specialists["3. Specialist Agents (Parallel / Sequential Execution)"]
        ExecRouter -->|research| Res[Research Specialist]
        ExecRouter -->|data analysis| Ana[Data Analyst Specialist]
        ExecRouter -->|code execution| Cod[Coder Specialist]
        ExecRouter -->|writing| Wri[Writer Specialist]
        ExecRouter -->|independent batch| ParRunner[Parallel Specialist Runner]
    end

    %% Requirement 2: Specialist Failure Handling
    Res --> SpecCheck{Specialist Succeeded?}
    Ana --> SpecCheck
    Cod --> SpecCheck
    Wri --> SpecCheck
    ParRunner --> SpecCheck

    SpecCheck -->|Yes: Success| Rev[4. Reviewer Agent]
    SpecCheck -->|No: Failure & Retries Left| RetryApproach[Retry with Different Approach<br/>fallback_tools / step_by_step / simplified]
    RetryApproach --> ExecRouter

    %% Requirements 3 & 4: Reviewer Decision & Conditional Edges
    Rev --> RevCheck{Review Verdict}

    RevCheck -->|Approved & High Confidence| SupDecision[Supervisor Decision Node<br/>Advance Subtask]
    RevCheck -->|Rejected & Retries Left| RetryFeedback[Retry with Reviewer Feedback<br/>Direct Critique Injection]
    RetryFeedback --> ExecRouter

    RevCheck -->|Confidence < Threshold / Escalate| Esc([Human Escalation Node])

    %% Advancement & Synthesis
    SupDecision -->|More Subtasks| ExecRouter
    SupDecision -->|All Subtasks Complete| Synth[5. Supervisor Synthesis]

    Synth --> Delivery([6. Final Delivery])
    Delivery --> EndNode([END])
    Esc --> EndNode
```

---

## 2. Core Implementation Requirements

### Requirement 1: Full Lifecycle Pipeline
1. **Task Intake (`task_intake_node`)**:
   - Ingests incoming task requests, assigns tracking IDs (`task_id`), validates schema (`TaskIntakeInput`), and transitions stage to `"planning"`.
2. **Planning (`supervisor_planning_node`)**:
   - Decomposes the task into an ordered [`ExecutionPlan`](file:///f:/Agent%20Orchestration%20System/agent-orchestration/backend/src/agents/state.py) containing [`SubTask`](file:///f:/Agent%20Orchestration%20System/agent-orchestration/backend/src/agents/state.py) items with assigned specialists, dependencies, output formats, and complexities.
3. **Specialist Agents Execution (`make_specialist_node` & `parallel_specialist_runner_node`)**:
   - Executes subtasks sequentially or in parallel batches where dependencies permit concurrent execution via `ThreadPoolExecutor`.
4. **Review (`reviewer_node`)**:
   - Validates specialist deliverables against subtask requirements, expected formats, and calculates confidence score.
5. **Synthesis (`supervisor_synthesize_node`)**:
   - Supervisor aggregates all validated specialist deliverables into a cohesive, executive-ready response.
6. **Delivery (`delivery_node`)**:
   - Packages [`DeliveryOutput`](file:///f:/Agent%20Orchestration%20System/agent-orchestration/backend/src/agents/state.py) containing content, deliverable status, completed subtasks, confidence score, and audit timestamp.

---

### Requirement 2: Conditional Edge — Specialist Failure $\rightarrow$ Retry with Different Approach

If an individual specialist agent encounters a runtime failure, tool error, or exception:

```
Specialist Fails (status == 'error')
       │
       ▼
route_after_specialist_execution()
       │
       ├─► (retries < max_retries) ──► retry_with_different_approach_node() ──► execution_router ──► Specialist
       │                                     ▲
       │                                     │ Adapts strategy:
       │                                     │ 1. fallback_tools
       │                                     │ 2. step_by_step_reasoning
       │                                     │ 3. simplified_scope
       │
       └─► (retries >= max_retries) ──► human_escalation_node() ──► END
```

The specialist receives `retry_approach` inside its prompt instructions:
```python
if retry_approach:
    human_template += (
        "\nALTERNATIVE EXECUTION STRATEGY / APPROACH:\n"
        f"{retry_approach}\n"
        "Please adapt your method to follow this alternate approach and avoid previous pitfalls.\n"
    )
```

---

### Requirement 3: Conditional Edge — Reviewer Rejection $\rightarrow$ Route Back with Feedback

If the Reviewer Agent determines the specialist output does not meet standards:

```
Reviewer Evaluates Output
       │
       ▼
route_after_review()
       │
       ├─► (review_status == 'rejected' & retries < max_retries)
       │         │
       │         ▼
       │   retry_with_feedback_node() ──► execution_router ──► Specialist Re-Executes with Feedback
       │
       └─► (retries >= max_retries) ──► human_escalation_node() ──► END
```

The specialist re-execution prompt dynamically injects the reviewer critique:
```
PREVIOUS REVIEW FEEDBACK TO ADDRESS:
The output lacks empirical risk evaluation metrics. Include concrete risk tables.
Please address this feedback directly in your output.
```

---

### Requirement 4: Conditional Edge — Low Confidence $\rightarrow$ Human Escalation

If the Reviewer's confidence score falls below the required threshold (default: $0.60$) or if the reviewer flags the task for escalation:

```
Reviewer Evaluates Confidence Score
       │
       ▼
route_after_review()
       │
       ├─► (confidence_score < min_confidence_threshold OR status == 'escalate')
       │         │
       │         ▼
       │   human_escalation_node()
       │         │
       │         ▼
       │   Packages escalation report with reason, error log, completed work, and flags human supervisor.
       │         │
       │         ▼
       │        END
```

---

## 3. Schema Definitions ([`state.py`](file:///f:/Agent%20Orchestration%20System/agent-orchestration/backend/src/agents/state.py))

- `TaskIntakeInput` / `TaskIntakeOutput`: Ingestion and tracking schemas.
- `SpecialistInput` / `SpecialistOutput`: Accepts `reviewer_feedback` and `retry_approach`.
- `ReviewerInput` / `ReviewerOutput`: Produces `confidence_score` ($0.0 - 1.0$), `status`, and `feedback`.
- `DeliveryInput` / `DeliveryOutput`: Packages final verified deliverables and execution telemetry.
- `AgentState`:
  - `min_confidence_threshold: float = 0.6`
  - `retry_counts: Dict[str, int]`
  - `retry_approaches: Dict[str, str]`
  - `execution_stage: Literal["intake", "planning", "executing", "reviewing", "synthesizing", "delivered", "escalated"]`
  - `delivery_payload: Optional[Dict[str, Any]]`

---

## 4. Verification Tests ([`test_three_layers.py`](file:///f:/Agent%20Orchestration%20System/agent-orchestration/tests/test_three_layers.py))

- `test_end_to_end_graph_execution`: Verifies complete traversal from intake to delivery.
- `test_conditional_edge_specialist_failure_retry_different_approach`: Verifies failure detection and alternative strategy dispatch.
- `test_conditional_edge_reviewer_rejection_routes_back_with_feedback`: Verifies rejection routing and feedback incorporation.
- `test_conditional_edge_low_confidence_escalation`: Verifies low confidence scores trigger human escalation.
