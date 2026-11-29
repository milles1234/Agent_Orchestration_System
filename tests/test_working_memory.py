"""Comprehensive test suite for Short-Term Working Memory backed by Redis."""

import pytest
from backend.src.agents.state import ExecutionPlan, SubTask, AgentState
from backend.src.memory import (
    RedisWorkingMemory,
    WorkingMemorySnapshot,
    get_working_memory_for_task,
    clear_task_working_memory,
    InMemoryRedisFallback,
)
from backend.src.agents.tools import (
    execute_store_intermediate_result,
    execute_read_intermediate_result,
    execute_get_shared_working_memory,
    default_tool_registry,
)
from backend.src.agents.graph import build_orchestrator_graph
from tests.test_three_layers import DummyMockLLM


def test_working_memory_lifecycle_and_scoping():
    """Verify task scoping, initialization, and cleanup upon completion."""
    mem_a = RedisWorkingMemory(task_id="task_alpha", redis_client=InMemoryRedisFallback())
    mem_b = RedisWorkingMemory(task_id="task_beta", redis_client=mem_a.client)

    mem_a.initialize({"purpose": "alpha_pipeline"})
    mem_b.initialize({"purpose": "beta_pipeline"})

    # Store distinct intermediate results
    mem_a.set_intermediate_result("metric_x", 42.5)
    mem_b.set_intermediate_result("metric_x", 99.9)

    assert mem_a.get_intermediate_result("metric_x") == 42.5
    assert mem_b.get_intermediate_result("metric_x") == 99.9

    # Clear task alpha and verify beta is unaffected
    mem_a.clear()
    assert mem_a.is_cleared() is True
    assert mem_a.get_intermediate_result("metric_x") is None
    assert mem_b.get_intermediate_result("metric_x") == 99.9

    # Clean up beta
    mem_b.clear()
    assert mem_b.is_cleared() is True


def test_working_memory_plan_storage():
    """Verify execution plan storage and retrieval in working memory."""
    mem = RedisWorkingMemory(task_id="task_plan_test", redis_client=InMemoryRedisFallback())
    mem.initialize()

    plan = ExecutionPlan(
        tasks=[
            SubTask(
                id="subtask_1",
                description="Literature review on autonomous agents",
                assigned_specialist="researcher",
                expected_output_format="markdown",
                estimated_complexity="medium",
            ),
            SubTask(
                id="subtask_2",
                description="Simulate benchmarks",
                assigned_specialist="coder",
                required_inputs=["subtask_1"],
                expected_output_format="python_code",
                estimated_complexity="high",
            ),
        ],
        current_task_index=0,
        reasoning="Two-stage sequential workflow.",
    )

    mem.set_execution_plan(plan)
    retrieved = mem.get_execution_plan()

    assert retrieved is not None
    assert len(retrieved.tasks) == 2
    assert retrieved.tasks[0].id == "subtask_1"
    assert retrieved.tasks[1].assigned_specialist == "coder"
    assert retrieved.reasoning == "Two-stage sequential workflow."

    mem.clear()


def test_working_memory_subtask_outputs_and_intermediate_scratchpad():
    """Verify completed subtask deliverables and intermediate scratchpad sharing."""
    mem = RedisWorkingMemory(task_id="task_collab", redis_client=InMemoryRedisFallback())
    mem.initialize()

    # Researcher publishes completed subtask output
    research_output = {
        "summary": "Key market finding: 35% growth in LLM orchestration frameworks.",
        "citations": ["Smith (2025)", "Doe (2026)"],
    }
    mem.set_subtask_output("subtask_1", research_output)

    # Analyst saves intermediate calculations to scratchpad
    mem.set_intermediate_result("raw_growth_rate", 0.35)
    mem.set_intermediate_result("sample_size", 1200)

    # Validate retrieval
    assert mem.get_subtask_output("subtask_1") == research_output
    assert mem.get_intermediate_result("raw_growth_rate") == 0.35
    assert mem.get_intermediate_result("sample_size") == 1200

    all_outputs = mem.get_all_subtask_outputs()
    assert "subtask_1" in all_outputs
    assert len(all_outputs) == 1

    all_intermediate = mem.get_all_intermediate_results()
    assert all_intermediate["raw_growth_rate"] == 0.35
    assert all_intermediate["sample_size"] == 1200

    mem.clear()


def test_working_memory_error_logging():
    """Verify error logging and audit history in working memory."""
    mem = RedisWorkingMemory(task_id="task_err_test", redis_client=InMemoryRedisFallback())
    mem.initialize()

    mem.add_error_log("Connection timeout during web search attempt 1")
    mem.add_error_log("Fallback tool selected for attempt 2")

    logs = mem.get_error_logs()
    assert len(logs) == 2
    assert "Connection timeout" in logs[0]
    assert "Fallback tool" in logs[1]

    # Test snapshot
    snapshot: WorkingMemorySnapshot = mem.get_snapshot()
    assert snapshot.task_id == "task_err_test"
    assert len(snapshot.error_logs) == 2

    mem.clear()


def test_working_memory_tools_integration():
    """Verify working memory tools accessible to specialist agents via ToolRegistry."""
    task_id = "task_tool_test"
    mem = get_working_memory_for_task(task_id)
    mem.initialize()

    # 1. Store intermediate result via tool
    res_store = execute_store_intermediate_result(task_id=task_id, key="computed_cost", value=145.80)
    assert res_store["success"] is True

    # 2. Read intermediate result via tool
    res_read = execute_read_intermediate_result(task_id=task_id, key="computed_cost")
    assert res_read["found"] is True
    assert res_read["value"] == 145.80

    # 3. Read shared memory overview via tool
    res_summary = execute_get_shared_working_memory(task_id=task_id)
    assert res_summary["task_id"] == task_id
    assert "computed_cost" in res_summary["intermediate_results"]

    # Verify tool registry has these tools registered
    assert default_tool_registry.get_tool("store_intermediate_result") is not None
    assert default_tool_registry.get_tool("read_intermediate_result") is not None
    assert default_tool_registry.get_tool("get_shared_working_memory") is not None

    clear_task_working_memory(task_id)


def test_working_memory_cleared_on_graph_delivery():
    """Verify that LangGraph workflow initializes working memory and clears it on delivery."""
    mock_llm = DummyMockLLM(custom_response="Thoroughly analyzed output with full verification.")
    app = build_orchestrator_graph(
        supervisor_llm=mock_llm,
        specialist_llm=mock_llm,
        reviewer_llm=mock_llm,
    )

    task_id = "wm_graph_integration_task"
    initial_state = AgentState(
        task_id=task_id,
        user_request="Research solar battery storage, analyze market efficiency, and write a summary.",
    )

    result = app.invoke(initial_state)

    assert result["execution_stage"] == "delivered"
    assert result["delivery_payload"]["status"] == "delivered"

    # Working memory should be cleared upon task delivery as mandated by SKILL.md
    mem = get_working_memory_for_task(task_id)
    assert mem.is_cleared() is True
