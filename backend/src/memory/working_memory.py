"""Task-scoped Short-Term Working Memory stored in Redis.

During task execution, all agents share this working memory store:
- Current execution plan
- Outputs from completed subtasks
- Intermediate results (scratchpad)
- Error logs

Scoped strictly to a single task and cleared upon task completion.
"""

from datetime import datetime, timezone
import json
import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.src.agents.state import ExecutionPlan, SubTask
from backend.src.memory.redis_client import get_redis_client

logger = logging.getLogger(__name__)


class WorkingMemorySnapshot(BaseModel):
    """Pydantic model representing the working memory state of an active task."""

    task_id: str
    execution_plan: Optional[ExecutionPlan] = None
    completed_subtask_outputs: Dict[str, Any] = Field(default_factory=dict)
    intermediate_results: Dict[str, Any] = Field(default_factory=dict)
    error_logs: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class RedisWorkingMemory:
    """Short-term task-scoped working memory backed by Redis.

    Shares execution context, subtask outputs, intermediate results, and error logs
    across all agents working on a single task.
    """

    KEY_PREFIX = "working_memory"

    def __init__(
        self,
        task_id: str,
        redis_client: Optional[Any] = None,
        default_ttl_seconds: int = 3600,
        clear_on_exit: bool = False,
    ):
        if not task_id or not task_id.strip():
            raise ValueError("task_id must be a non-empty string to scope working memory.")

        self.task_id = task_id.strip()
        self.client = redis_client if redis_client is not None else get_redis_client()
        self.default_ttl = default_ttl_seconds
        self.clear_on_exit = clear_on_exit

        # Task-scoped Redis keys
        self.k_plan = f"{self.KEY_PREFIX}:{self.task_id}:plan"
        self.k_outputs = f"{self.KEY_PREFIX}:{self.task_id}:outputs"
        self.k_intermediate = f"{self.KEY_PREFIX}:{self.task_id}:intermediate"
        self.k_errors = f"{self.KEY_PREFIX}:{self.task_id}:errors"
        self.k_meta = f"{self.KEY_PREFIX}:{self.task_id}:meta"

    def __enter__(self) -> "RedisWorkingMemory":
        self.initialize()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.clear_on_exit:
            self.clear()

    # ========================================================================
    # Lifecycle Management
    # ========================================================================

    def initialize(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Initialize task-scoped working memory with timestamp and metadata."""
        now = datetime.now(timezone.utc).isoformat()
        meta = {
            "task_id": self.task_id,
            "created_at": now,
            "updated_at": now,
        }
        if metadata:
            for k, v in metadata.items():
                meta[str(k)] = json.dumps(v) if not isinstance(v, (str, int, float, bool)) else str(v)

        self.client.hset(self.k_meta, mapping=meta)
        self._touch_ttl(self.k_meta)

    def _touch_ttl(self, key: str) -> None:
        """Refresh TTL on key to avoid stale abandoned memory."""
        try:
            self.client.expire(key, self.default_ttl)
        except Exception:
            pass

    def _touch_updated_at(self) -> None:
        try:
            now = datetime.now(timezone.utc).isoformat()
            self.client.hset(self.k_meta, key="updated_at", value=now)
            self._touch_ttl(self.k_meta)
        except Exception:
            pass

    def clear(self) -> int:
        """Clear all working memory keys scoped to this task.

        Called when task execution completes.
        """
        keys_to_delete = [
            self.k_plan,
            self.k_outputs,
            self.k_intermediate,
            self.k_errors,
            self.k_meta,
        ]
        # Also find any other dynamic subkeys
        try:
            extra_keys = self.client.keys(f"{self.KEY_PREFIX}:{self.task_id}:*")
            if extra_keys:
                keys_to_delete = list(set(keys_to_delete + extra_keys))
        except Exception:
            pass

        count = self.client.delete(*keys_to_delete)
        logger.info(f"Cleared working memory for task '{self.task_id}' ({count} keys removed).")
        return count

    def is_cleared(self) -> bool:
        """Check whether working memory for this task is empty/cleared."""
        return self.client.exists(self.k_meta, self.k_plan, self.k_outputs) == 0

    # ========================================================================
    # 1. Execution Plan Management
    # ========================================================================

    def set_execution_plan(self, plan: ExecutionPlan) -> None:
        """Store the current execution plan in Redis."""
        data = plan.model_dump_json()
        self.client.set(self.k_plan, data, ex=self.default_ttl)
        self._touch_updated_at()

    def get_execution_plan(self) -> Optional[ExecutionPlan]:
        """Retrieve the current execution plan from Redis."""
        raw = self.client.get(self.k_plan)
        if not raw:
            return None
        try:
            parsed = json.loads(raw)
            return ExecutionPlan.model_validate(parsed)
        except Exception as exc:
            logger.error(f"Failed to deserialize execution plan from Redis: {exc}")
            return None

    # ========================================================================
    # 2. Completed Subtask Outputs
    # ========================================================================

    def set_subtask_output(self, subtask_id: str, output: Any) -> None:
        """Save a completed subtask deliverable to the shared hash."""
        serialized = json.dumps(output)
        self.client.hset(self.k_outputs, key=subtask_id, value=serialized)
        self._touch_ttl(self.k_outputs)
        self._touch_updated_at()

    def get_subtask_output(self, subtask_id: str) -> Optional[Any]:
        """Retrieve output of a completed subtask."""
        raw = self.client.hget(self.k_outputs, subtask_id)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return raw

    def get_all_subtask_outputs(self) -> Dict[str, Any]:
        """Retrieve all completed subtask deliverables for this task."""
        raw_hash = self.client.hgetall(self.k_outputs)
        outputs: Dict[str, Any] = {}
        for k, v in raw_hash.items():
            try:
                outputs[k] = json.loads(v)
            except Exception:
                outputs[k] = v
        return outputs

    # ========================================================================
    # 3. Intermediate Results (Scratchpad)
    # ========================================================================

    def set_intermediate_result(self, key: str, value: Any) -> None:
        """Store an intermediate or scratchpad calculation/finding for other agents to read."""
        serialized = json.dumps(value)
        self.client.hset(self.k_intermediate, key=key, value=serialized)
        self._touch_ttl(self.k_intermediate)
        self._touch_updated_at()

    def get_intermediate_result(self, key: str) -> Optional[Any]:
        """Read an intermediate result stored by another agent."""
        raw = self.client.hget(self.k_intermediate, key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return raw

    def get_all_intermediate_results(self) -> Dict[str, Any]:
        """Retrieve all intermediate scratchpad items."""
        raw_hash = self.client.hgetall(self.k_intermediate)
        results: Dict[str, Any] = {}
        for k, v in raw_hash.items():
            try:
                results[k] = json.loads(v)
            except Exception:
                results[k] = v
        return results

    # ========================================================================
    # 4. Error Logs & Audit
    # ========================================================================

    def add_error_log(self, error_message: str) -> None:
        """Append an error or retry log entry to the task error list in Redis."""
        entry = f"[{datetime.now(timezone.utc).isoformat()}] {error_message}"
        self.client.rpush(self.k_errors, entry)
        self._touch_ttl(self.k_errors)
        self._touch_updated_at()

    def get_error_logs(self) -> List[str]:
        """Retrieve the ordered list of error logs for this task."""
        return self.client.lrange(self.k_errors, 0, -1)

    # ========================================================================
    # 5. Snapshot Representation
    # ========================================================================

    def get_snapshot(self) -> WorkingMemorySnapshot:
        """Export a complete structured snapshot of the task's working memory."""
        meta = self.client.hgetall(self.k_meta)
        created_at = meta.get("created_at", datetime.now(timezone.utc).isoformat())
        updated_at = meta.get("updated_at", datetime.now(timezone.utc).isoformat())

        return WorkingMemorySnapshot(
            task_id=self.task_id,
            execution_plan=self.get_execution_plan(),
            completed_subtask_outputs=self.get_all_subtask_outputs(),
            intermediate_results=self.get_all_intermediate_results(),
            error_logs=self.get_error_logs(),
            created_at=created_at,
            updated_at=updated_at,
        )
