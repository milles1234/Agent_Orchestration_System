"""Task-scoped working memory package backed by Redis."""

from typing import Optional
from backend.src.memory.redis_client import get_redis_client, InMemoryRedisFallback
from backend.src.memory.working_memory import RedisWorkingMemory, WorkingMemorySnapshot


_active_memories: dict[str, RedisWorkingMemory] = {}


def get_working_memory_for_task(task_id: str, redis_client: Optional[object] = None) -> RedisWorkingMemory:
    """Retrieve or create the RedisWorkingMemory instance scoped to task_id."""
    clean_id = task_id.strip()
    if clean_id not in _active_memories:
        _active_memories[clean_id] = RedisWorkingMemory(task_id=clean_id, redis_client=redis_client)
    return _active_memories[clean_id]


def clear_task_working_memory(task_id: str) -> int:
    """Clear all Redis keys and drop active memory instance for a completed task."""
    clean_id = task_id.strip()
    mem = _active_memories.pop(clean_id, None)
    if mem is not None:
        return mem.clear()
    # If not in cache, instantiate temporarily to clear Redis keys
    temp_mem = RedisWorkingMemory(task_id=clean_id)
    return temp_mem.clear()


__all__ = [
    "RedisWorkingMemory",
    "WorkingMemorySnapshot",
    "get_redis_client",
    "InMemoryRedisFallback",
    "get_working_memory_for_task",
    "clear_task_working_memory",
]
