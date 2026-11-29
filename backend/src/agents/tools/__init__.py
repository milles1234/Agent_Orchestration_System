"""Central Tools Package integrating ToolRegistry, core tools, and domain tool suites."""

from typing import List, Optional
from langchain_core.tools import BaseTool

from backend.src.agents.tools.registry import (
    ToolRegistry,
    ToolMetadata,
    ToolCallLog,
    RateLimiter,
    RateLimitExceededError,
    WrappedRegisteredTool,
    default_tool_registry,
)
from backend.src.agents.tools.core_tools import (
    execute_web_search,
    WebSearchInput,
    WebSearchOutput,
    execute_file_read,
    FileReadInput,
    FileReadOutput,
    execute_file_write,
    FileWriteInput,
    FileWriteOutput,
    execute_sandboxed_code,
    CodeExecutionInput,
    CodeExecutionOutput,
    execute_database_query,
    DatabaseQueryInput,
    DatabaseQueryOutput,
    execute_api_call,
    ApiCallInput,
    ApiCallOutput,
    execute_store_intermediate_result,
    StoreIntermediateResultInput,
    StoreIntermediateResultOutput,
    execute_read_intermediate_result,
    ReadIntermediateResultInput,
    ReadIntermediateResultOutput,
    execute_get_shared_working_memory,
    SharedWorkingMemoryInput,
    SharedWorkingMemoryOutput,
)
from backend.src.agents.tools.research_tools import get_research_tools, web_search, fetch_document, cite_source
from backend.src.agents.tools.data_tools import get_data_tools, calculate_statistics, query_dataset, aggregate_data
from backend.src.agents.tools.writing_tools import get_writing_tools, format_markdown_report, proofread_text, summarize_text
from backend.src.agents.tools.coding_tools import get_coding_tools, execute_python_code, validate_syntax


def initialize_default_registry(registry: ToolRegistry) -> None:
    """Register all 5 core tools and specialized domain utilities into the ToolRegistry."""
    # 1. Web Search
    registry.register(
        name="web_search",
        description="Search the web or knowledge repository for factual data, research findings, and verified references.",
        func=execute_web_search,
        args_schema=WebSearchInput,
        output_schema=WebSearchOutput,
        rate_limit_per_minute=30,
        allowed_specialists=["researcher", "analyst", "writer"],
        tags=["web", "search", "research"],
    )

    # 2. File Read / Write
    registry.register(
        name="file_read",
        description="Read file contents with byte limits and optional line range selection.",
        func=execute_file_read,
        args_schema=FileReadInput,
        output_schema=FileReadOutput,
        rate_limit_per_minute=120,
        allowed_specialists=["researcher", "coder", "analyst", "writer"],
        tags=["file", "read", "io"],
    )

    registry.register(
        name="file_write",
        description="Write or append content safely into target workspace files.",
        func=execute_file_write,
        args_schema=FileWriteInput,
        output_schema=FileWriteOutput,
        rate_limit_per_minute=60,
        allowed_specialists=["coder", "writer"],
        tags=["file", "write", "io"],
    )

    # 3. Code Execution (Sandboxed)
    registry.register(
        name="code_execution",
        description="Execute Python code in an isolated sandbox, capturing stdout, stderr, execution time, and variables.",
        func=execute_sandboxed_code,
        args_schema=CodeExecutionInput,
        output_schema=CodeExecutionOutput,
        rate_limit_per_minute=30,
        allowed_specialists=["coder", "analyst"],
        tags=["code", "execution", "python", "sandbox"],
    )

    # 4. Database Query
    registry.register(
        name="database_query",
        description="Execute SQL queries against the analytics database with parameter binding and schema introspection.",
        func=execute_database_query,
        args_schema=DatabaseQueryInput,
        output_schema=DatabaseQueryOutput,
        rate_limit_per_minute=60,
        allowed_specialists=["analyst", "coder", "researcher"],
        tags=["database", "sql", "query", "data"],
    )

    # 5. API Calls
    registry.register(
        name="api_call",
        description="Perform external or internal HTTP requests with custom headers, query params, and JSON payloads.",
        func=execute_api_call,
        args_schema=ApiCallInput,
        output_schema=ApiCallOutput,
        rate_limit_per_minute=45,
        allowed_specialists=["researcher", "coder", "analyst"],
        tags=["api", "http", "network"],
    )

    # 6. Working Memory Tools (Shared Task Memory)
    registry.register(
        name="store_intermediate_result",
        description="Store intermediate scratchpad findings or calculation in Redis working memory for other agents.",
        func=execute_store_intermediate_result,
        args_schema=StoreIntermediateResultInput,
        output_schema=StoreIntermediateResultOutput,
        rate_limit_per_minute=120,
        allowed_specialists=["researcher", "coder", "analyst", "writer"],
        tags=["memory", "scratchpad", "working_memory"],
    )

    registry.register(
        name="read_intermediate_result",
        description="Read an intermediate result or scratchpad entry stored by another specialist agent.",
        func=execute_read_intermediate_result,
        args_schema=ReadIntermediateResultInput,
        output_schema=ReadIntermediateResultOutput,
        rate_limit_per_minute=120,
        allowed_specialists=["researcher", "coder", "analyst", "writer"],
        tags=["memory", "scratchpad", "working_memory"],
    )

    registry.register(
        name="get_shared_working_memory",
        description="Retrieve an overview of shared task memory (completed deliverables, scratchpad, error logs).",
        func=execute_get_shared_working_memory,
        args_schema=SharedWorkingMemoryInput,
        output_schema=SharedWorkingMemoryOutput,
        rate_limit_per_minute=60,
        allowed_specialists=["researcher", "coder", "analyst", "writer"],
        tags=["memory", "scratchpad", "working_memory"],
    )

    # Register domain utility tools as well
    registry.register_tool(
        tool=calculate_statistics,
        rate_limit_per_minute=120,
        allowed_specialists=["analyst"],
        tags=["math", "statistics", "data"],
    )
    registry.register_tool(
        tool=format_markdown_report,
        rate_limit_per_minute=120,
        allowed_specialists=["writer"],
        tags=["markdown", "formatting", "writing"],
    )
    registry.register_tool(
        tool=validate_syntax,
        rate_limit_per_minute=120,
        allowed_specialists=["coder"],
        tags=["syntax", "ast", "python"],
    )


# Automatically populate the default singleton registry
initialize_default_registry(default_tool_registry)


def get_default_tools_for_specialist(specialist_domain: str) -> List[BaseTool]:
    """Retrieve all registered, rate-limited, and audited tools configured for a specialist domain."""
    normalized = specialist_domain.lower().strip()

    # Map aliases
    domain_map = {
        "research": "researcher",
        "data_analyst": "analyst",
        "data analysis": "analyst",
        "data": "analyst",
        "code execution": "coder",
        "code": "coder",
        "writing": "writer",
    }
    canonical = domain_map.get(normalized, normalized)

    tools = default_tool_registry.get_tools_for_specialist(canonical)
    if tools:
        return tools

    # Fallback to domain helper packages if registry produces empty
    if canonical == "researcher":
        return get_research_tools()
    elif canonical == "analyst":
        return get_data_tools()
    elif canonical == "writer":
        return get_writing_tools()
    elif canonical == "coder":
        return get_coding_tools()

    return []


__all__ = [
    # Registry & Core
    "ToolRegistry",
    "ToolMetadata",
    "ToolCallLog",
    "RateLimiter",
    "RateLimitExceededError",
    "WrappedRegisteredTool",
    "default_tool_registry",
    "initialize_default_registry",
    "get_default_tools_for_specialist",
    # 5 Core Tools
    "execute_web_search",
    "WebSearchInput",
    "WebSearchOutput",
    "execute_file_read",
    "FileReadInput",
    "FileReadOutput",
    "execute_file_write",
    "FileWriteInput",
    "FileWriteOutput",
    "execute_sandboxed_code",
    "CodeExecutionInput",
    "CodeExecutionOutput",
    "execute_database_query",
    "DatabaseQueryInput",
    "DatabaseQueryOutput",
    "execute_api_call",
    "ApiCallInput",
    "ApiCallOutput",
    # Utility Tools
    "web_search",
    "fetch_document",
    "cite_source",
    "calculate_statistics",
    "query_dataset",
    "aggregate_data",
    "format_markdown_report",
    "proofread_text",
    "summarize_text",
    "execute_python_code",
    "validate_syntax",
]
