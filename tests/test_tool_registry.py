"""Comprehensive test suite for the Tool Registry, core tools, rate limiting, and execution logging."""

import os
from pathlib import Path
import tempfile
import time
import pytest

from backend.src.agents.tools import (
    ToolRegistry,
    RateLimiter,
    RateLimitExceededError,
    ToolCallLog,
    default_tool_registry,
    get_default_tools_for_specialist,
    execute_web_search,
    execute_file_read,
    execute_file_write,
    execute_sandboxed_code,
    execute_database_query,
    execute_api_call,
    WebSearchInput,
    WebSearchOutput,
    FileReadInput,
    FileReadOutput,
    FileWriteInput,
    FileWriteOutput,
    CodeExecutionInput,
    CodeExecutionOutput,
    DatabaseQueryInput,
    DatabaseQueryOutput,
    ApiCallInput,
    ApiCallOutput,
)


# ============================================================================
# 1. Tests for the 5 Core Tools
# ============================================================================

def test_core_web_search():
    """Verify web_search tool execution and schema compliance."""
    res = execute_web_search(query="Agentic AI workflows", max_results=2)
    assert res["success"] is True
    assert res["count"] == 2
    assert len(res["results"]) == 2
    assert "Agentic AI workflows" in res["results"][0]["title"]
    assert res["results"][0]["url"].startswith("http")


def test_core_file_read_and_write():
    """Verify file_write and file_read tools with temporary files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = Path(tmpdir) / "sample.txt"

        # Write
        write_res = execute_file_write(
            file_path=str(test_file),
            content="Line 1: Hello World\nLine 2: Multi-agent systems\nLine 3: Tool Registry\n",
        )
        assert write_res["success"] is True
        assert write_res["bytes_written"] > 0
        assert test_file.exists()

        # Read full
        read_res = execute_file_read(file_path=str(test_file))
        assert read_res["success"] is True
        assert read_res["line_count"] == 3
        assert "Multi-agent systems" in read_res["content"]

        # Read line range
        line_res = execute_file_read(file_path=str(test_file), start_line=2, end_line=2)
        assert line_res["success"] is True
        assert line_res["line_count"] == 1
        assert "Line 2" in line_res["content"]

        # Non-existent file handling
        missing_res = execute_file_read(file_path=str(Path(tmpdir) / "does_not_exist.txt"))
        assert missing_res["success"] is False
        assert "not found" in missing_res["error"].lower()


def test_core_code_execution_sandboxed():
    """Verify sandboxed code execution tool."""
    code = """
import math
total = sum([x**2 for x in range(1, 5)])
print(f"Computed total: {total}")
pi_val = math.pi
"""
    result = execute_sandboxed_code(code=code)
    assert result["success"] is True
    assert "Computed total: 30" in result["stdout"]
    assert result["return_variables"]["total"] == "30"
    assert result["execution_time_ms"] >= 0.0

    # Error handling inside sandbox
    broken_code = "10 / 0"
    err_result = execute_sandboxed_code(code=broken_code)
    assert err_result["success"] is False
    assert "ZeroDivisionError" in err_result["error"]


def test_core_database_query():
    """Verify database query tool with pre-seeded sqlite tables."""
    # Query pre-seeded metrics table
    res = execute_database_query("SELECT metric_name, value FROM metrics WHERE category = ?", params=["performance"])
    assert res["success"] is True
    assert res["row_count"] >= 2
    assert "metric_name" in res["columns"]
    assert any(row["metric_name"] == "api_latency_ms" for row in res["rows"])

    # Disallow destructive DDL
    bad_res = execute_database_query("DROP TABLE metrics")
    assert bad_res["success"] is False
    assert "disallowed" in bad_res["error"].lower()


def test_core_api_call():
    """Verify API call tool handling."""
    # Test valid / simulated API call or invalid host handling without crashing
    res = execute_api_call(url="https://httpbin.org/get", timeout_seconds=2)
    # Even if offline, must return structured ApiCallOutput
    assert isinstance(res, dict)
    assert "status_code" in res
    assert "latency_ms" in res
    assert "success" in res


# ============================================================================
# 2. Tests for Rate Limiting
# ============================================================================

def test_rate_limiter_sliding_window():
    """Verify RateLimiter sliding window enforcement."""
    limiter = RateLimiter(max_calls=3, window_seconds=1.0)

    # 3 calls should pass
    limiter.acquire("test_tool")
    limiter.acquire("test_tool")
    limiter.acquire("test_tool")
    assert limiter.current_usage() == 3

    # 4th call must raise RateLimitExceededError
    with pytest.raises(RateLimitExceededError) as exc_info:
        limiter.acquire("test_tool")
    assert "Rate limit exceeded" in str(exc_info.value)
    assert exc_info.value.retry_after_seconds > 0

    # Sleep past window and verify replenishment
    time.sleep(1.05)
    limiter.acquire("test_tool")
    assert limiter.current_usage() == 1


def test_tool_registry_rate_limit_integration():
    """Verify that a tool wrapped by ToolRegistry returns structured error on rate limit."""
    registry = ToolRegistry()

    def dummy_op(x: int) -> int:
        return x * 2

    tool = registry.register(
        name="dummy_calculator",
        description="Multiplies input by two",
        func=dummy_op,
        rate_limit_per_minute=2,
    )

    # First 2 calls succeed
    r1 = tool.invoke({"x": 10})
    r2 = tool.invoke({"x": 20})
    assert r1 == 20
    assert r2 == 40

    # 3rd call exceeds limit
    r3 = tool.invoke({"x": 30})
    assert isinstance(r3, dict)
    assert r3.get("error") == "rate_limit_exceeded"
    assert "retry_after_seconds" in r3


# ============================================================================
# 3. Tests for Execution Logging & Telemetry
# ============================================================================

def test_tool_registry_execution_logging():
    """Verify that every tool call records input, output, latency, and status."""
    registry = ToolRegistry()

    def greeting(name: str) -> str:
        return f"Hello, {name}!"

    def faulty(val: int) -> None:
        raise ValueError("Invalid operation")

    good_tool = registry.register(name="greeting_tool", description="greets user", func=greeting)
    bad_tool = registry.register(name="faulty_tool", description="fails", func=faulty)

    # Execute good
    good_res = good_tool.invoke({"name": "AgentSmith"})
    assert good_res == "Hello, AgentSmith!"

    # Execute bad
    bad_res = bad_tool.invoke({"val": 42})
    assert bad_res["error"] == "execution_failed"

    # Inspect logs
    logs = registry.get_call_logs()
    assert len(logs) == 2

    good_log = logs[0]
    assert good_log.tool_name == "greeting_tool"
    assert good_log.inputs == {"name": "AgentSmith"}
    assert good_log.output == "Hello, AgentSmith!"
    assert good_log.status == "success"
    assert good_log.latency_ms >= 0.0

    bad_log = logs[1]
    assert bad_log.tool_name == "faulty_tool"
    assert bad_log.status == "failure"
    assert "ValueError" in bad_log.error

    # Metrics
    metrics = registry.get_metrics("greeting_tool")
    assert metrics["total_calls"] == 1
    assert metrics["success_count"] == 1
    assert metrics["success_rate"] == 1.0

    all_metrics = registry.get_metrics()
    assert all_metrics["total_calls"] == 2
    assert all_metrics["failure_count"] == 1
    assert all_metrics["success_rate"] == 0.5


# ============================================================================
# 4. Tests for Specialist Access Control
# ============================================================================

def test_specialist_tool_filtering():
    """Verify that specialist agents receive the appropriate tools based on domain tags."""
    researcher_tools = default_tool_registry.get_tools_for_specialist("researcher")
    coder_tools = default_tool_registry.get_tools_for_specialist("coder")
    analyst_tools = default_tool_registry.get_tools_for_specialist("analyst")

    r_names = [t.name for t in researcher_tools]
    c_names = [t.name for t in coder_tools]
    a_names = [t.name for t in analyst_tools]

    # Researcher should have web_search and file_read
    assert "web_search" in r_names
    assert "file_read" in r_names

    # Coder should have code_execution, file_read, file_write
    assert "code_execution" in c_names
    assert "file_write" in c_names

    # Analyst should have database_query, code_execution
    assert "database_query" in a_names
    assert "code_execution" in a_names


def test_default_registry_integration_with_specialists():
    """Verify that get_default_tools_for_specialist returns wrapped registered tools."""
    tools = get_default_tools_for_specialist("coder")
    assert len(tools) > 0

    tool_map = {t.name: t for t in tools}
    assert "code_execution" in tool_map

    # Execute code execution tool via LangChain invoke
    exec_tool = tool_map["code_execution"]
    res = exec_tool.invoke({"code": "msg = 'Registry integrated successfully'; print(msg)"})
    assert res["success"] is True
    assert "Registry integrated successfully" in res["stdout"]

    # Verify log was written to default_tool_registry
    logs = default_tool_registry.get_call_logs(tool_name="code_execution")
    assert len(logs) > 0
    assert logs[-1].status == "success"
