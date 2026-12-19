# AI brains

AI brains is a self-hostable, model-agnostic long-term memory layer for LLM agents. The LLM stays stateless, and AI brains decides what gets written, where it is stored, how it is retrieved into a token-budgeted context window, and when it is forgotten or reinforced. Storage is pluggable: a local SQLite database by default, or a PostgreSQL database for shared and server deployments. It exposes a Python library, a REST API and a CLI. It adds explainable retrieval traces, multi-agent namespaces, PII redaction and auditability.

## Setup

```
python -m venv .venv
.venv\Scripts\activate   # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
python -m pytest
```

## Quick start

Install the package so the `ai_brains` module is importable from anywhere:

```
pip install -e .
```

Configuration comes from environment variables with the `AI_BRAINS_` prefix, or from a `.env` file. Copy `.env.example` to `.env` to start; it lists every setting. With no configuration at all, AI brains stores memories in `ai_brains.db` in the current folder and runs fully offline.

### REST API

Every request needs an API key. Register one at startup as `key=agent` pairs, then start the server:

```
# PowerShell (bash: export AI_BRAINS_BOOTSTRAP_API_KEYS="my-key=alice")
$env:AI_BRAINS_BOOTSTRAP_API_KEYS = "my-key=alice"
python -m ai_brains.cli serve
```

Send the key in the `X-API-Key` header (or as `Authorization: Bearer <key>`). Interactive API docs are served at `http://127.0.0.1:8000/docs`.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/ingest` | Store a message as one or more memories |
| POST | `/v1/query` | Top-k memories for a query, with score components |
| POST | `/v1/context` | Token-budgeted context block plus retrieval trace |
| POST | `/v1/feedback` | Reinforce or weaken memories used in a turn |
| POST | `/v1/forget` | Delete or archive specific memories |
| POST | `/v1/consolidate` | Report faded memories in a namespace (removes nothing unless asked) |
| POST | `/v1/grants` | Share a namespace with another agent |
| GET | `/v1/namespaces/{namespace}/export` | Export a namespace as JSON |
| DELETE | `/v1/namespaces/{namespace}` | Hard-delete a namespace |
| GET | `/health` | Liveness check (no key needed) |

```
curl -X POST http://127.0.0.1:8000/v1/ingest -H "X-API-Key: my-key" -H "Content-Type: application/json" -d "{\"content\": \"I deploy the API with Docker on port 8080.\"}"
curl -X POST http://127.0.0.1:8000/v1/context -H "X-API-Key: my-key" -H "Content-Type: application/json" -d "{\"query\": \"how is the API deployed?\"}"
```

### Command line

```
python -m ai_brains.cli --help
python -m ai_brains.cli ingest "I deploy the API with Docker on port 8080."
python -m ai_brains.cli context "how is the API deployed?"
```

### PostgreSQL

`docker compose up -d postgres` starts a local database. Set `AI_BRAINS_STORAGE_BACKEND=postgres` and `AI_BRAINS_POSTGRES_URL`. Set `AI_BRAINS_TEST_POSTGRES_URL` as well to run the PostgreSQL tests, which are skipped otherwise.

## Requirements

| ID | Type | Requirement | Basis |
| --- | --- | --- | --- |
| FR1 | functional | Ingest an interaction (user or agent message plus metadata) and extract one or more memory items (episodic, semantic or procedural), each with content, kind, importance score, timestamps and source reference. | F2 |
| FR2 | functional | Persist memory items and their embeddings outside the LLM context, so memory survives process restarts. Use a local SQLite database by default, or a PostgreSQL database when one is configured. | F1, F2, user |
| FR3 | functional | Retrieve the top-k memories for a query using a hybrid score that combines vector similarity, recency and importance, with optional kind and tag filters. | F2, F3 |
| FR4 | functional | Build a per-turn context block that fits a configurable token budget by selecting and ordering retrieved memories, because the context window is volatile and rebuilt on every request. | F3 |
| FR5 | functional | Track memory strength, which decays over time. A consolidation run reports items below a threshold as faded. Knowledge never stops growing: by default nothing is archived or deleted automatically, and archiving or deleting faded items must be enabled explicitly. Deliberate deletion of specific memories or namespaces is always possible and audited. | F1, user |
| FR6 | functional | Accept outcome feedback (positive or negative) on memories used in a turn and update their importance incrementally, without any model retraining. | F2, F6 |
| FR7 | functional | Support multiple agents through namespaces. Each agent has a private namespace and can read from explicitly shared namespaces. | F4 |
| FR8 | functional | Return a retrieval trace for every context build. The trace lists, for each memory, its similarity, recency and importance components and the reason it was included or excluded. | F7 |
| FR9 | functional | Expose ingest, query, context, feedback, forget and export operations through both a REST API and a command-line interface. | user |
| FR10 | functional | Select the storage backend through configuration. A SQLite path or a PostgreSQL connection URL chooses the store. Memory items, access grants and the audit log all live in the selected database, and the same behaviour holds on both backends. | user |
| NFR1 | non-functional | Keep the design model-agnostic. LLM calls (used for optional summarisation and extraction) go through a pluggable adapter, and the core works with a deterministic offline adapter and no network access. | F1, F4 |
| NFR2 | non-functional | Retrieval over 10,000 memories in one namespace completes in under 200 ms on a typical laptop. | F3 |
| NFR3 | non-functional | Persist the embedder name and dimension with each vector so the embedding backend can be swapped without corrupting existing data. | general |
| SEC1 | security | Redact common PII patterns (emails, phone numbers, card-like numbers) from content before it is stored or embedded. Redaction is on by default. | F10 |
| SEC2 | security | Require an API key on every REST call. Each key maps to an agent and may only access namespaces that agent owns or has been granted. | F10 |
| SEC3 | security | Record every write, delete and access-grant in an append-only audit log, and support full export and hard deletion of a namespace. | F10 |

### Traceability (requirement → tests)

| Requirement | Tests |
| --- | --- |
| FR1 | tests/test_writer.py |
| FR2 | tests/test_store.py, tests/test_postgres_store.py |
| FR3 | tests/test_retrieval.py |
| FR4 | tests/test_context.py |
| FR5 | tests/test_lifecycle.py |
| FR6 | tests/test_lifecycle.py |
| FR7 | tests/test_namespaces.py |
| FR8 | tests/test_context.py |
| FR9 | tests/test_api.py, tests/test_cli.py |
| FR10 | tests/test_postgres_store.py |
| NFR1 | tests/test_llm_adapter.py |
| NFR2 | tests/test_performance.py |
| NFR3 | tests/test_store.py, tests/test_postgres_store.py |
| SEC1 | tests/test_writer.py, tests/test_redaction.py |
| SEC2 | tests/test_namespaces.py, tests/test_api.py |
| SEC3 | tests/test_audit.py |

## Architecture

Style: hexagonal (ports and adapters). The core memory logic (write, retrieve, context building, forgetting, feedback) is independent of storage, embedding and LLM vendors, as F1 and F2 describe. Ports let one developer start with SQLite, a hashing embedder and an offline LLM, then switch to PostgreSQL or other backends through configuration. This keeps the system design separate from any single database (F2) and allows comparison with reference systems such as Mem0 or Letta (F4).

```mermaid
flowchart LR
  domain["domain"]
  ports["ports"]
  writer["writer"]
  retrieval["retrieval"]
  context_builder["context_builder"]
  lifecycle["lifecycle"]
  redaction["redaction"]
  security["security"]
  service["service"]
  adapters["adapters"]
  api["api"]
  cli["cli"]
  config["config"]
  ports --> domain
  writer --> domain
  writer --> ports
  writer --> redaction
  retrieval --> domain
  retrieval --> ports
  context_builder --> retrieval
  context_builder --> domain
  lifecycle --> domain
  lifecycle --> ports
  security --> domain
  security --> ports
  service --> writer
  service --> retrieval
  service --> context_builder
  service --> lifecycle
  service --> security
  service --> config
  adapters --> ports
  adapters --> domain
  api --> service
  api --> security
  cli --> service
```

## Class design

```mermaid
classDiagram
  class MemoryKind {
    +EPISODIC: str
    +SEMANTIC: str
    +PROCEDURAL: str
  }
  class MemoryItem {
    +id: str
    +namespace: str
    +kind: MemoryKind
    +content: str
    +tags: list~str~
    +importance: float
    +strength: float
    +created_at: datetime
    +last_accessed_at: datetime
    +access_count: int
    +source_ref: str | None
    +embedding: list~float~ | None
    +embedder_id: str
    +archived: bool
    +touch(now: datetime): None
    +reinforce(delta: float): None
  }
  class ScoredMemory {
    +item: MemoryItem
    +similarity: float
    +recency: float
    +importance: float
    +score: float
    +included: bool
    +reason: str
  }
  class RetrievalTrace {
    +query: str
    +namespaces: list~str~
    +candidates: list~ScoredMemory~
    +token_budget: int
    +tokens_used: int
    +to_dict(): dict
  }
  class MemoryStore {
    <<interface>>
    +add(item: MemoryItem): None
    +get(id: str): MemoryItem | None
    +update(item: MemoryItem): None
    +delete(id: str): None
    +list(namespace: str, include_archived: bool): list~MemoryItem~
    +vectors(namespaces: list~str~): tuple~list~str~, ndarray~
    +delete_namespace(namespace: str): int
  }
  class SQLiteMemoryStore {
    +path: str
    +conn: sqlite3.Connection
    +migrate(): None
  }
  class PostgresMemoryStore {
    +dsn: str
    +conn: psycopg.Connection
    +migrate(): None
  }
  class Embedder {
    <<interface>>
    +id: str
    +dim: int
    +embed(texts: list~str~): ndarray
  }
  class HashingEmbedder {
    +dim: int
    +embed(texts: list~str~): ndarray
  }
  class LLMAdapter {
    <<interface>>
    +complete(prompt: str): str
  }
  class EchoLLM {
    +complete(prompt: str): str
  }
  class OpenAICompatibleLLM {
    +base_url: str
    +model: str
    +api_key: str
    +complete(prompt: str): str
  }
  class Redactor {
    +patterns: dict~str, re.Pattern~
    +redact(text: str): tuple~str, list~str~~
  }
  class MemoryWriter {
    +store: MemoryStore
    +embedder: Embedder
    +redactor: Redactor
    +llm: LLMAdapter | None
    +ingest(namespace: str, role: str, text: str, tags: list~str~): list~MemoryItem~
    +estimate_importance(text: str): float
  }
  class Retriever {
    +store: MemoryStore
    +embedder: Embedder
    +w_sim: float
    +w_rec: float
    +w_imp: float
    +half_life_hours: float
    +search(query: str, namespaces: list~str~, k: int, kinds: list~MemoryKind~ | None): list~ScoredMemory~
  }
  class ContextBuilder {
    +retriever: Retriever
    +token_budget: int
    +build(query: str, namespaces: list~str~): tuple~str, RetrievalTrace~
    +count_tokens(text: str): int
  }
  class ForgettingPolicy {
    +decay_per_day: float
    +archive_threshold: float
    +delete_threshold: float
    +decayed_strength(item: MemoryItem, now: datetime): float
    +consolidate(store: MemoryStore, namespace: str, now: datetime): dict
  }
  class FeedbackService {
    +store: MemoryStore
    +learning_rate: float
    +apply(memory_ids: list~str~, outcome: float): list~MemoryItem~
  }
  class AccessPolicy {
    +conn: sqlite3.Connection | psycopg.Connection
    +agent_for_key(api_key: str): str | None
    +readable_namespaces(agent: str): list~str~
    +can_write(agent: str, namespace: str): bool
    +grant(owner: str, namespace: str, grantee: str): None
  }
  class AuditLog {
    +conn: sqlite3.Connection | psycopg.Connection
    +record(actor: str, action: str, target: str, detail: dict): None
    +entries(namespace: str): list~dict~
  }
  class MemoryService {
    +writer: MemoryWriter
    +context_builder: ContextBuilder
    +forgetting: ForgettingPolicy
    +feedback: FeedbackService
    +access: AccessPolicy
    +audit: AuditLog
    +store: MemoryStore
    +ingest(agent: str, namespace: str, role: str, text: str, tags: list~str~): list~MemoryItem~
    +query(agent: str, query: str, k: int): list~ScoredMemory~
    +context(agent: str, query: str, budget: int | None): tuple~str, RetrievalTrace~
    +feedback(agent: str, ids: list~str~, outcome: float): None
    +consolidate(agent: str, namespace: str): dict
    +export(agent: str, namespace: str): list~dict~
    +delete_namespace(agent: str, namespace: str): int
  }
  MemoryItem --> MemoryKind
  ScoredMemory --> MemoryItem
  RetrievalTrace --> ScoredMemory
  MemoryStore ..> MemoryItem
  MemoryStore <|.. SQLiteMemoryStore
  MemoryStore <|.. PostgresMemoryStore
  Embedder <|.. HashingEmbedder
  LLMAdapter <|.. EchoLLM
  LLMAdapter <|.. OpenAICompatibleLLM
  MemoryWriter ..> MemoryStore
  MemoryWriter ..> Embedder
  MemoryWriter ..> Redactor
  MemoryWriter ..> LLMAdapter
  Retriever ..> MemoryStore
  Retriever ..> Embedder
  Retriever ..> ScoredMemory
  ContextBuilder --> Retriever
  ContextBuilder ..> RetrievalTrace
  ForgettingPolicy ..> MemoryStore
  FeedbackService ..> MemoryStore
  MemoryService --> MemoryWriter
  MemoryService --> ContextBuilder
  MemoryService --> ForgettingPolicy
  MemoryService --> FeedbackService
  MemoryService --> AccessPolicy
  MemoryService --> AuditLog
```

## Stack

Python 3.12, FastAPI. This matches the user's Python preference. Python has the strongest LLM and agent ecosystem, and FastAPI plus Pydantic give typed, validated APIs with little code. The default store uses the stdlib sqlite3 module. An optional PostgreSQL store uses psycopg 3 for shared or multi-process deployments. Embeddings are stored as binary arrays on both backends, and vector math uses NumPy brute-force cosine similarity. That meets NFR2 at 10k items with no pgvector extension or external vector database, which keeps the project buildable and runnable by one developer.

| Package | Version | Purpose | Checks |
| --- | --- | --- | --- |
| [fastapi](https://pypi.org/project/fastapi/) | 0.168.1 | REST API | ok |
| [uvicorn](https://pypi.org/project/uvicorn/) | 0.58.0 | ASGI server | ok |
| [pydantic](https://pypi.org/project/pydantic/) | 2.14.4 | Domain and request models | ok |
| [pydantic-settings](https://pypi.org/project/pydantic-settings/) | 2.16.4 | Environment-based configuration | ok |
| [numpy](https://pypi.org/project/numpy/) | 2.5.5 | Vector storage and cosine similarity | ok |
| [typer](https://pypi.org/project/typer/) | 0.29.3 | Command-line interface | ok |
| [httpx](https://pypi.org/project/httpx/) | 0.29.0 | Optional HTTP LLM adapter and FastAPI TestClient | ok |
| [psycopg](https://pypi.org/project/psycopg/) | 3.3.10 | PostgreSQL driver for PostgresMemoryStore (installed with the binary extra as an optional 'postgres' extra) | ok |
| [pytest](https://pypi.org/project/pytest/) | 9.2.0 | Test runner | ok |
| [ruff](https://pypi.org/project/ruff/) | 0.17.7 | Linting and formatting | ok |
| [mypy](https://pypi.org/project/mypy/) | 2.4.1 | Static type checking | ok |

## Risks and mitigations

- **The hashing embedder gives weak semantic recall compared with neural embeddings.** — Keep Embedder as a port, store the embedder id and dimension per vector, and provide a re-embed CLI command for when a better backend is plugged in. (F2, F4)
- **The wrong memories get loaded into a limited context window, degrading agent answers.** — Use tunable hybrid weights, a token budget, and retrieval traces that let developers inspect and tune selection. (F3)
- **Users cannot understand why the agent 'remembered' something.** — Return a per-memory score breakdown and an inclusion reason in every context response (FR8). The LLM itself stays a black box, so explanations are limited to the memory layer. (F7)
- **Stored conversational memory enables surveillance or manipulation, or leaks PII.** — Redact by default, require API keys with namespace scoping, keep an append-only audit log, and provide export and hard-delete. Document the intended-use policy. (F10)
- **Unbounded memory growth, or forgetting important facts too aggressively.** — Use configurable decay with separate archive and delete thresholds, feedback reinforcement, and a dry-run mode for consolidation. (F1, F6)
- **Feedback loops over-reinforce frequently retrieved but wrong memories.** — Clamp importance, apply a small learning rate, let negative feedback decay items, and record feedback in the audit log for review. (F2, F6)
- **Brute-force vector search stops scaling beyond tens of thousands of items.** — Benchmark in tests (NFR2). The MemoryStore port allows a later swap to a dedicated vector store or to pgvector on the PostgreSQL backend. (general)
- **Concurrent SQLite writes from the API and CLI cause lock errors.** — Enable WAL mode, use short transactions, and set a busy timeout. Recommend the PostgreSQL backend for multi-process or multi-host deployments. (general)
- **SQLite and PostgreSQL behaviour diverges (SQL dialect, types, timestamps), so features work on one backend and break on the other.** — Run one shared store contract test suite against both backends. Store timestamps as UTC and embeddings as binary arrays on both. Keep the PostgreSQL tests runnable locally via docker-compose. (user)
- **PostgreSQL credentials leak through configuration or logs.** — Read the connection URL from the environment only, keep it out of .env.example values and audit details, and mask it in logs and error messages. (F10)

## Sources

- **F1** In an AI agent memory architecture the model itself stays stateless; the surrounding architecture decides what gets written, where it is stored, how it is retrieved, and when it is forgotten. — https://www.cognee.ai/ai-agent-memory-architecture
- **F2** An agent memory architecture is a system design rather than a single database, and it must answer five questions: what stays in the context window, what persists outside it, how interactions become stored memory, how memory returns to the prompt, and how outcomes change what is stored. — https://www.cognee.ai/ai-agent-memory-architecture, https://www.cognee.ai/ai-agent-memory-architecture
- **F3** The context window acts as volatile working memory that is rebuilt on every request. Because it cannot hold long histories, a memory layer has to choose which slice of persistent memory to load for each turn. — https://www.cognee.ai/ai-agent-memory-architecture, https://www.cognee.ai/ai-agent-memory-architecture
- **F4** Existing agent memory frameworks such as Mem0, Graphiti, Letta and cognee can serve as reference implementations that map onto a common memory architecture, including multi-agent sharing. — https://www.cognee.ai/ai-agent-memory-architecture
- **F5** Transformer-based LLMs use attention and feedforward layers to understand context within a given sequence, such as a chat history or a prompt. — https://www.startuphub.ai/ai-news/ai-research/2026/ai-brains-vs-human-minds
- **F6** Unlike transformers, human brains adapt through rapid, continuous updates without full retraining. This points to a design gap: support for incremental or continual learning. — https://www.startuphub.ai/ai-news/ai-research/2026/ai-brains-vs-human-minds
- **F7** Deep neural networks are effectively black boxes, so the exact reasoning behind their outputs cannot be fully reconstructed. This limits explainability. — https://www.psychologytoday.com/us/blog/the-future-brain/202412/how-ai-and-human-brains-are-converging
- **F8** Research attributes the convergence between LLMs and human brains to the hierarchical structure of language, where small units such as phonemes and syllables build up to words and sentences. — https://www.psychologytoday.com/us/blog/the-future-brain/202412/how-ai-and-human-brains-are-converging
- **F9** OpenAI's Whisper model's layered representations were found to align closely with how the brain processes speech, from raw sound to meaning, based on more than 100 hours of brain recordings. — https://www.ibm.com/think/news/ai-cracks-real-world-conversations, https://www.ibm.com/think/news/ai-cracks-real-world-conversations
- **F10** Brain-like AI voice and language systems carry risks of surveillance, behavioral manipulation and unintended consequences, and these should be planned for. — https://www.ibm.com/think/news/ai-cracks-real-world-conversations
- **F11** Digital brains are purely artificial systems running on silicon hardware and software. Organoid Intelligence instead uses lab-grown biological neural networks made from living brain cells. — https://www.linkedin.com/pulse/digital-brains-fast-evolving-technology-ai-future-bianca-scheffler-fmire, https://www.linkedin.com/pulse/digital-brains-fast-evolving-technology-ai-future-bianca-scheffler-fmire

_Generated by NEST from design r2._
