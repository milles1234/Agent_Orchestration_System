---
name: memory-system
description: Task-scoped Short-Term Working Memory backed by Redis sharing execution plans, subtask outputs, intermediate scratchpad findings, and error logs across specialist agents, with automatic cleanup on task completion.
---

# Memory System: Short-Term Working Memory

The **Short-Term Working Memory** system (`backend/src/memory/working_memory.py`) provides an ultra-fast, task-scoped shared memory store backed by Redis. During task execution, all agents (supervisor, specialists, and reviewer) read and write to this shared store to collaborate effectively.

---

## Architecture & Lifecycle

```
                     Task Intake
                          │
                          ▼
            [1. Initialize Working Memory in Redis]
            Key prefix: working_memory:{task_id}:*
                          │
         ┌────────────────┴────────────────┐
         │                                 │
         ▼                                 ▼
   Supervisor Agent                Specialist Agents
   - Stores Execution Plan         - Reads preceding subtask outputs
   - Updates task pointers         - Writes completed deliverables
                                   - Writes intermediate scratchpad results
                                   - Logs errors & retry approaches
         │                                 │
         └────────────────┬────────────────┘
                          │
                          ▼
                    Reviewer Agent
                    - Validates outputs against working memory
                          │
                          ▼
                    Task Delivery
                          │
                          ▼
            [2. Clear Working Memory in Redis]
            All working_memory:{task_id}:* keys deleted
```

---

## 1. Shared Working Memory Data Elements

Working memory holds four core data structures for each active task:

| Element | Redis Key | Redis Type | Description |
| :--- | :--- | :--- | :--- |
| **Execution Plan** | `working_memory:{task_id}:plan` | `String` (JSON) | Current `ExecutionPlan` with ordered subtasks, dependencies, formats, and complexities. |
| **Completed Subtask Outputs** | `working_memory:{task_id}:outputs` | `Hash` | Key-value store mapping `subtask_id` $\rightarrow$ verified specialist deliverable. |
| **Intermediate Results** | `working_memory:{task_id}:intermediate` | `Hash` | Agent scratchpad for sharing partial calculations, scraped data, or schema previews across steps. |
| **Error & Audit Logs** | `working_memory:{task_id}:errors` | `List` | Append-only chronological trace of failure messages, retry approaches, and reviewer critiques. |
| **Task Metadata** | `working_memory:{task_id}:meta` | `Hash` | Tracking data including `task_id`, `created_at`, `updated_at`, and `session_id`. |

---

## 2. Fast Access via Redis

- **Atomic Operations**:
  - `HSET` / `HGET` / `HGETALL` for subtask outputs and scratchpad key-values.
  - `RPUSH` / `LRANGE` for ordered append-only error logging.
  - `SET` / `GET` for the serialized execution plan.
- **Auto-Expiry TTL**: Every key has an automatic sliding TTL (default: 3600 seconds) preventing orphaned data if processes terminate unexpectedly.
- **Offline / Test Fallback**: In environments without a live Redis server, [`InMemoryRedisFallback`](file:///f:/Agent%20Orchestration%20System/agent-orchestration/backend/src/memory/redis_client.py) automatically provides identical thread-safe operations with zero configuration.

---

## 3. Task-Scoped Lifecycle & Automatic Clearance

- **Strict Task Scoping**: All keys are prefixed with `working_memory:{task_id}:`, guaranteeing total isolation between parallel workflows. Task A cannot read, overwrite, or leak into Task B.
- **Clear on Completion**: When a task reaches the `delivery_node` in LangGraph, `clear_task_working_memory(task_id)` is invoked, completely deleting all Redis keys associated with the task:
  ```python
  from backend.src.memory import clear_task_working_memory

  # Clears all working_memory:{task_id}:* keys upon final delivery
  clear_task_working_memory(task_id)
  ```

---

## 4. Python API & Usage

```python
from backend.src.memory import get_working_memory_for_task, clear_task_working_memory

# 1. Acquire task memory
mem = get_working_memory_for_task("task_001")
mem.initialize(metadata={"session_id": "sess_abc"})

# 2. Store execution plan
mem.set_execution_plan(plan)

# 3. Store completed subtask deliverable
mem.set_subtask_output("subtask_1", {"market_growth": 0.35, "sources": ["Gartner 2026"]})

# 4. Use scratchpad for intermediate findings
mem.set_intermediate_result("simulated_temp_values", [22.4, 23.1, 22.8])
val = mem.get_intermediate_result("simulated_temp_values")

# 5. Log retry or error
mem.add_error_log("Attempt 1 timed out; adapting to fallback_tools")

# 6. Retrieve complete memory snapshot
snapshot = mem.get_snapshot()

# 7. Clear memory upon task delivery
clear_task_working_memory("task_001")
assert mem.is_cleared() is True
```

---

## 5. Working Memory Tools for Specialist Agents

Specialist agents can directly interact with working memory via registered tools in `ToolRegistry`:

1. `store_intermediate_result(task_id, key, value)`: Persists scratchpad values for downstream agents.
2. `read_intermediate_result(task_id, key)`: Retrieves scratchpad values stored by upstream agents.
3. `get_shared_working_memory(task_id)`: Provides a complete overview of deliverables, scratchpad, and error logs.
