# Project Guidelines: Agent Orchestration System

Always-on project instructions, technical constraints, coding standards, folder conventions, and test commands for all AI agents and developers working in this repository.

---

## 1. Tech Stack Constraints

- **Language & Runtime**: Python 3.11+ (tested on Python 3.14/3.11).
- **Core Orchestration Framework**:
  - `langgraph` (>= 0.1.0): Graph-based multi-agent coordination with state machines and conditional routing.
  - `langchain` / `langchain-core` (>= 0.1.12): Prompt templates, tool bindings, and chat model interfaces.
  - `pydantic` (>= 2.6.4): Pydantic v2 for data validation, structured outputs, and schema definitions.
- **Backend & API**:
  - `fastapi` (>= 0.110.0), `uvicorn[standard]` (>= 0.28.0).
- **Data & Memory Infrastructure**:
  - `chromadb` (>= 0.4.24): Vector memory and document retrieval.
  - `sqlalchemy` (>= 2.0.28), `alembic` (>= 1.13.1), `psycopg2-binary` (>= 2.9.9).
  - `redis` (>= 5.0.2), `celery` (>= 5.3.6).
- **Testing & Quality Tooling**:
  - `pytest` (>= 8.1.1), `black` (>= 24.3.0), `flake8` (>= 7.0.0).
- **Package & Environment Management**:
  - Managed via `pyproject.toml` and `uv` / standard virtualenv (`.venv`).

---

## 2. Type-Safety & Code Quality Rules

1. **Strict Type Annotations**:
   - All function signatures, methods, and class attributes must include complete type annotations (`typing` and Python 3.10+ native types).
   - Use `typing.Annotated`, `typing.Optional`, `typing.List`, `typing.Dict`, and `typing.Literal` wherever applicable.
2. **Standard Library Imports Only for Typing & Operators**:
   - **Never** import typing classes or operators from `ast` (e.g., do not write `from ast import Dict, operator`). Always import standard library `typing` and `operator` (`import operator`, `from typing import Dict, Any, List`).
3. **Pydantic v2 Models for All Node Boundaries**:
   - Every LangGraph node must accept and produce structured Pydantic v2 models or dictionaries validated against defined schemas.
   - Use `Field(description="...")` to provide clear semantic metadata for LLM structured output binding.
   - Synchronize aliases via `model_post_init` (e.g., `estimated_complexity` and `expected_complexity`).
4. **Resilient Structured Output & Fallbacks**:
   - When calling LLMs for structured planning, prefer native `llm.with_structured_output(Schema)`.
   - Always implement secondary JSON extraction (`PydanticOutputParser` or regex JSON fences) and a deterministic heuristic fallback to ensure the system never hangs or fails on mock or offline models.
5. **No Unhandled Tool Exceptions**:
   - All specialist tool invocations must catch runtime exceptions, log descriptive errors, and return structured responses instead of crashing the graph execution.

---

## 3. Architecture & Multi-Agent Layering

The system enforces a strict **3-Layer Architecture**:

```
Layer 1: Supervisor Agent (Planner, Router, Decision Maker, Synthesizer)
              │
              ▼
Layer 2: Specialist Agents (Researcher, Data Analyst, Coder, Writer)
              │
              ▼
Layer 3: Reviewer Agent (Validation, Confidence Scoring, Rejection Feedback)
              │
              ▼
Layer 1: Supervisor Decision Node (Advances, Retries with Feedback, or Escalates)
```

- **Layer 1: Supervisor Agent** (`backend/src/agents/supervisor/planner.py`):
  - Ingests complex user tasks.
  - Decomposes them into an ordered `ExecutionPlan` containing `SubTask` records.
  - Routes execution dynamically to designated specialists.
  - Receives reviewed deliverables back from the Reviewer Agent.
  - Decides whether to advance, retry with reviewer feedback, or escalate.
  - Synthesizes all reviewed deliverables into the final user-facing output.
- **Layer 2: Specialist Agents** (`backend/src/agents/specialist/`):
  - Each specialist owns a domain: `researcher`, `data_analyst` (or `analyst`), `coder`, and `writer`.
  - Must inherit from `BaseSpecialistAgent` and bind domain-specific tools.
  - Must return `SpecialistOutput` schema instances.
- **Layer 3: Reviewer Agent** (`backend/src/agents/reviewer/evaluator.py`):
  - Validates specialist outputs against subtask requirements, formatting, and quality thresholds before returning control to the supervisor.
  - Produces structured `ReviewerOutput` with status (`approved`, `rejected`, `escalate`), confidence score ($0.0 - 1.0$), and actionable feedback.

---

## 4. Folder & File Conventions

All agent-related code resides under `backend/src/agents/`:

```
agent-orchestration/
├── backend/
│   └── src/
│       └── agents/
│           ├── state.py                 # Global AgentState, ExecutionPlan, SubTask, and typed I/O schemas
│           ├── graph.py                 # LangGraph StateGraph definition, node definitions, and routing
│           ├── supervisor/              # Layer 1: Supervisor Agent
│           │   ├── __init__.py
│           │   └── planner.py           # TaskDecompositionEngine (decomposition, planning, synthesis)
│           ├── specialist/              # Layer 2: Specialist Agents
│           │   ├── __init__.py
│           │   ├── base.py              # BaseSpecialistAgent abstract base class
│           │   ├── researcher.py        # ResearchSpecialist
│           │   ├── data_analyst.py      # DataAnalystSpecialist
│           │   ├── coder.py             # CoderSpecialist
│           │   └── writer.py            # WriterSpecialist
│           ├── reviewer/                # Layer 3: Reviewer Agent
│           │   ├── __init__.py
│           │   └── evaluator.py         # ReviewerEvaluator
│           └── tools/                   # Domain-specific tools
│               ├── __init__.py          # Tool registry and get_default_tools_for_specialist()
│               ├── core_tools.py        # Core 5 tools: web_search, file_read/write, code_exec, db_query, api_call
│               ├── registry.py          # Central ToolRegistry, rate limiting, and execution audit logging
│               ├── research_tools.py    # web_search, fetch_document, cite_source
│               ├── data_tools.py        # calculate_statistics, query_dataset, aggregate_data
│               ├── writing_tools.py     # format_markdown_report, proofread_text, summarize_text
│               └── coding_tools.py      # execute_python_code, validate_syntax
│       └── memory/                      # Short-term working memory backed by Redis
│           ├── __init__.py              # get_working_memory_for_task, clear_task_working_memory
│           ├── working_memory.py        # RedisWorkingMemory, WorkingMemorySnapshot
│           └── redis_client.py          # Redis connection & InMemoryRedisFallback
├── tests/
│   ├── conftest.py                      # Root path configuration for pytest
│   ├── test_three_layers.py             # Unit and integration test suite
│   ├── test_tool_registry.py            # Tool registry, schemas, rate limit, and log tests
│   └── test_working_memory.py           # Short-term Redis working memory test suite
└── pyproject.toml                       # Dependencies and pytest configuration
```

---

## 5. Development & Test Commands

Always verify changes by running the test suite and code linters from the `agent-orchestration` directory.

### Running Tests
```powershell
# Run the complete test suite
.\.venv\Scripts\python.exe -m pytest tests/ -v

# Run a specific test module
.\.venv\Scripts\python.exe -m pytest tests/test_three_layers.py -v

# Run a specific test function
.\.venv\Scripts\python.exe -m pytest tests/test_three_layers.py -k "test_supervisor" -v
```

### Code Formatting & Linting
```powershell
# Format code with Black
.\.venv\Scripts\python.exe -m black backend/ tests/

# Check code style with Flake8
.\.venv\Scripts\python.exe -m flake8 backend/ tests/
```

### Running LangGraph Verification Directly
```powershell
# Verify graph compiles and imports cleanly
.\.venv\Scripts\python.exe -c "from backend.src.agents.graph import build_orchestrator_graph; app = build_orchestrator_graph(); print('Graph OK:', type(app))"
```

---

## 6. General Rules for Antigravity & LLM Agents

- **No YAML Frontmatter in AGENTS.md**: Antigravity reads `AGENTS.md` as raw Markdown; do not prepend a YAML `---` frontmatter block.
- **Batch Tool Calls**: When reading or editing multiple independent files, execute tool calls in parallel within the same turn.
- **Deterministic Imports**: Ensure all package directories contain `__init__.py` files to guarantee clean module resolution across testing and runtime environments.
