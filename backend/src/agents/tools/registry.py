"""Central Tool Registry with input/output schemas, rate limiting, and execution logging."""

from collections import deque
from datetime import datetime, timezone
import time
import threading
from typing import Any, Callable, Dict, List, Literal, Optional, Type
import uuid

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field


# ============================================================================
# Schemas & Models
# ============================================================================

class RateLimitExceededError(Exception):
    """Raised when a tool invocation exceeds its configured rate limit."""

    def __init__(self, tool_name: str, max_calls: int, window_seconds: float, retry_after_seconds: float):
        self.tool_name = tool_name
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.retry_after_seconds = retry_after_seconds
        super().__init__(
            f"Rate limit exceeded for tool '{tool_name}'. Limit: {max_calls} calls per "
            f"{window_seconds:.1f}s. Retry after {retry_after_seconds:.2f}s."
        )


class ToolCallLog(BaseModel):
    """Audit log record for an individual tool invocation."""

    call_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_name: str
    inputs: Dict[str, Any] = Field(default_factory=dict)
    output: Optional[Any] = None
    latency_ms: float = 0.0
    status: Literal["success", "failure"] = "success"
    error: Optional[str] = None
    caller_agent: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ToolMetadata(BaseModel):
    """Metadata specification for a registered tool."""

    name: str
    description: str
    args_schema: Optional[Type[BaseModel]] = None
    output_schema: Optional[Type[BaseModel]] = None
    rate_limit_per_minute: int = 60
    allowed_specialists: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)


# ============================================================================
# Sliding Window Rate Limiter
# ============================================================================

class RateLimiter:
    """Thread-safe sliding window rate limiter."""

    def __init__(self, max_calls: int = 60, window_seconds: float = 60.0):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, tool_name: str) -> None:
        """Check if an invocation is allowed. Raises RateLimitExceededError if limit reached."""
        with self._lock:
            now = time.time()
            cutoff = now - self.window_seconds

            # Evict timestamps older than sliding window
            while self.calls and self.calls[0] <= cutoff:
                self.calls.popleft()

            if len(self.calls) >= self.max_calls:
                oldest = self.calls[0]
                retry_after = max(0.01, (oldest + self.window_seconds) - now)
                raise RateLimitExceededError(
                    tool_name=tool_name,
                    max_calls=self.max_calls,
                    window_seconds=self.window_seconds,
                    retry_after_seconds=retry_after,
                )

            # Record call timestamp
            self.calls.append(now)

    def current_usage(self) -> int:
        """Returns the number of calls made in the active window."""
        with self._lock:
            now = time.time()
            cutoff = now - self.window_seconds
            while self.calls and self.calls[0] <= cutoff:
                self.calls.popleft()
            return len(self.calls)


# ============================================================================
# Registered Tool Wrapper
# ============================================================================

class WrappedRegisteredTool(BaseTool):
    """LangChain BaseTool subclass that transparently enforces rate limits

    and records execution logs (input, output, latency, success/failure).
    """

    registry_ref: Any = Field(default=None, exclude=True)
    metadata_info: ToolMetadata
    limiter: RateLimiter = Field(default_factory=RateLimiter, exclude=True)
    execution_func: Callable[..., Any] = Field(exclude=True)

    def __init__(
        self,
        registry_ref: Any,
        metadata_info: ToolMetadata,
        limiter: RateLimiter,
        execution_func: Callable[..., Any],
        **kwargs: Any,
    ):
        schema = metadata_info.args_schema
        super().__init__(
            name=metadata_info.name,
            description=metadata_info.description,
            args_schema=schema,
            **kwargs,
        )
        self.registry_ref = registry_ref
        self.metadata_info = metadata_info
        self.limiter = limiter
        self.execution_func = execution_func

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        # Extract inputs for logging
        combined_inputs: Dict[str, Any] = {}
        if kwargs:
            combined_inputs.update(kwargs)
        if args:
            combined_inputs["_args"] = list(args)

        caller_agent = combined_inputs.pop("_caller_agent", None)

        start_time = time.perf_counter()
        status: Literal["success", "failure"] = "success"
        error_msg: Optional[str] = None
        result: Any = None

        try:
            # 1. Enforce rate limiting
            self.limiter.acquire(self.name)

            # 2. Execute underlying tool function
            result = self.execution_func(*args, **kwargs)

            # 3. Optional output schema validation
            if self.metadata_info.output_schema and isinstance(result, dict):
                try:
                    result = self.metadata_info.output_schema(**result).model_dump()
                except Exception:
                    pass

            return result

        except RateLimitExceededError as rle:
            status = "failure"
            error_msg = str(rle)
            # Return structured error output so agent doesn't crash
            return {
                "error": "rate_limit_exceeded",
                "message": error_msg,
                "retry_after_seconds": rle.retry_after_seconds,
            }

        except Exception as exc:
            status = "failure"
            error_msg = f"{type(exc).__name__}: {str(exc)}"
            return {
                "error": "execution_failed",
                "message": error_msg,
            }

        finally:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 3)

            # 4. Record execution log
            log_entry = ToolCallLog(
                tool_name=self.name,
                inputs=combined_inputs,
                output=result,
                latency_ms=elapsed_ms,
                status=status,
                error=error_msg,
                caller_agent=caller_agent,
            )
            if self.registry_ref is not None:
                self.registry_ref.record_log(log_entry)


# ============================================================================
# Central Tool Registry
# ============================================================================

class ToolRegistry:
    """Central registry where tools are registered with:

    - Name & description
    - Input & output schemas
    - Configurable rate limits
    - Execution audit logging (input, output, latency, status)
    - Specialist domain access control
    """

    def __init__(self) -> None:
        self._tools: Dict[str, WrappedRegisteredTool] = {}
        self._metadata: Dict[str, ToolMetadata] = {}
        self._limiters: Dict[str, RateLimiter] = {}
        self._logs: List[ToolCallLog] = []
        self._lock = threading.Lock()

    def register(
        self,
        name: str,
        description: str,
        func: Callable[..., Any],
        args_schema: Optional[Type[BaseModel]] = None,
        output_schema: Optional[Type[BaseModel]] = None,
        rate_limit_per_minute: int = 60,
        allowed_specialists: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
    ) -> WrappedRegisteredTool:
        """Register a tool with its metadata, schemas, rate limiter, and logging wrapper."""
        with self._lock:
            meta = ToolMetadata(
                name=name,
                description=description,
                args_schema=args_schema,
                output_schema=output_schema,
                rate_limit_per_minute=rate_limit_per_minute,
                allowed_specialists=allowed_specialists or [],
                tags=tags or [],
            )

            limiter = RateLimiter(max_calls=rate_limit_per_minute, window_seconds=60.0)

            wrapped_tool = WrappedRegisteredTool(
                registry_ref=self,
                metadata_info=meta,
                limiter=limiter,
                execution_func=func,
            )

            self._tools[name] = wrapped_tool
            self._metadata[name] = meta
            self._limiters[name] = limiter

            return wrapped_tool

    def register_tool(
        self,
        tool: BaseTool,
        output_schema: Optional[Type[BaseModel]] = None,
        rate_limit_per_minute: int = 60,
        allowed_specialists: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
    ) -> WrappedRegisteredTool:
        """Register an existing LangChain BaseTool."""
        return self.register(
            name=tool.name,
            description=tool.description,
            func=tool.invoke,
            args_schema=getattr(tool, "args_schema", None),
            output_schema=output_schema,
            rate_limit_per_minute=rate_limit_per_minute,
            allowed_specialists=allowed_specialists,
            tags=tags,
        )

    def get_tool(self, name: str) -> Optional[WrappedRegisteredTool]:
        """Retrieve a registered tool by its unique name."""
        return self._tools.get(name)

    def get_metadata(self, name: str) -> Optional[ToolMetadata]:
        """Retrieve metadata schema for a registered tool."""
        return self._metadata.get(name)

    def list_tools(
        self,
        specialist: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> List[ToolMetadata]:
        """List metadata for registered tools, optionally filtered by specialist or tag."""
        results: List[ToolMetadata] = []
        for meta in self._metadata.values():
            if specialist:
                norm_spec = specialist.lower().strip()
                if meta.allowed_specialists and norm_spec not in [s.lower() for s in meta.allowed_specialists]:
                    continue
            if tag and tag not in meta.tags:
                continue
            results.append(meta)
        return results

    def get_tools_for_specialist(self, specialist: str) -> List[BaseTool]:
        """Get executable LangChain tool instances available to a specific specialist."""
        norm_spec = specialist.lower().strip()
        matched: List[BaseTool] = []
        for name, tool in self._tools.items():
            meta = self._metadata[name]
            # If no restrictions specified, or if specialist is explicitly allowed
            if not meta.allowed_specialists or any(norm_spec == s.lower() for s in meta.allowed_specialists):
                matched.append(tool)
        return matched

    def record_log(self, log_entry: ToolCallLog) -> None:
        """Record an execution audit log entry (thread-safe)."""
        with self._lock:
            self._logs.append(log_entry)

    def get_call_logs(
        self,
        tool_name: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[ToolCallLog]:
        """Retrieve execution logs with optional filtering and limit."""
        with self._lock:
            filtered = self._logs
            if tool_name:
                filtered = [log for log in filtered if log.tool_name == tool_name]
            if status:
                filtered = [log for log in filtered if log.status == status]
            return list(filtered[-limit:])

    def get_metrics(self, tool_name: Optional[str] = None) -> Dict[str, Any]:
        """Compute execution telemetry: total calls, success rate, average latency."""
        with self._lock:
            logs = self._logs
            if tool_name:
                logs = [l for l in logs if l.tool_name == tool_name]

            if not logs:
                return {
                    "total_calls": 0,
                    "success_count": 0,
                    "failure_count": 0,
                    "success_rate": 1.0,
                    "avg_latency_ms": 0.0,
                }

            total = len(logs)
            successes = sum(1 for l in logs if l.status == "success")
            failures = total - successes
            avg_lat = round(sum(l.latency_ms for l in logs) / total, 3)

            return {
                "tool_name": tool_name or "all",
                "total_calls": total,
                "success_count": successes,
                "failure_count": failures,
                "success_rate": round(successes / total, 4),
                "avg_latency_ms": avg_lat,
            }

    def clear_logs(self) -> None:
        """Reset execution audit logs."""
        with self._lock:
            self._logs.clear()


# Global Singleton ToolRegistry
default_tool_registry = ToolRegistry()
