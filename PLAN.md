# Personal AI Digital Twin — Phased Build Plan

## Context
You want to build the "Personal AI Digital Twin" project from your resume. Every claim in that description should be backed by working code: persistent memory (facts + history + semantic retrieval), tool calling, multi-step orchestration, delegated tasks, human-in-the-loop (HITL) approvals, permission boundaries, and memory that improves from feedback. The stack is Python, LangChain, LLM APIs, PostgreSQL and vector search.
`c:\Aditya\ai-agent-udemy\digital-twin` is empty, so this is a new project. Each phase ends with something you can run and demo. Phases go from simple to complex, and each one adds to the last without a rewrite.

## Tech choices (defaults)
- **Python 3.12 + `uv`** for dependencies.
- **LangChain v1** (`init_chat_model`, `create_agent`, middleware) and **LangGraph** for the more complex orchestration later. LangGraph is part of the LangChain ecosystem, so the resume line still holds.
- **The LLM provider is a config setting** (`init_chat_model("openai:gpt-...")` or `"google_genai:gemini-..."`). This matches your multi-provider routing experience.
- **PostgreSQL 16 + pgvector** in Docker Compose. One database holds relational data and vectors, so there is no second store to keep in sync.
- **SQLAlchemy 2 + Alembic** for the schema, and **Pydantic** for structured LLM output.
- **FastAPI + SSE** for the API from Phase 6. Streamlit (fast) or React (more polish) for the UI.
- **pytest** throughout. **LangSmith** for tracing (optional, from Phase 1).

## Target structure
```
digital-twin/
  docker-compose.yml   .env.example   pyproject.toml   alembic/
  src/twin/
    config.py            # settings (pydantic-settings)
    llm.py               # model factory (provider-agnostic)
    db/                  # engine, models, repositories
    memory/              # history.py, facts.py, semantic.py, refine.py
    tools/               # registry + individual tools
    agent/               # agent.py, graph.py, prompts.py
    policy/              # permissions.yaml, guard.py, audit.py
    tasks/               # delegated task worker
    api/                 # FastAPI app, routes, SSE
    cli.py
  ui/   tests/   evals/
```

---

## Phase 0 — Setup (½ day)
- `uv init` and add the dependencies. Create `docker-compose.yml` with the `pgvector/pgvector:pg16` image, plus `.env` for API keys and DB URL. The first migration runs `CREATE EXTENSION vector`.
- `config.py` (pydantic-settings) and `llm.py` with a `get_chat_model()` / `get_embeddings()` factory.
- **Done when:** `python -c "from twin.llm import get_chat_model; print(get_chat_model().invoke('hi'))"` works.

## Phase 1 — Basic chat agent with a persona (1 day)
- A CLI chat loop (`cli.py`) that streams tokens.
- A system prompt in `agent/prompts.py` that describes "you", the person the twin represents (seeded from a `profile.md`).
- In-memory message list only.
- **Learn:** prompt templates, streaming, message types.
- **Done when:** a multi-turn chat in the terminal answers in your persona.

## Phase 2 — Persistent conversation history (1–2 days)
- Tables: `users`, `sessions`, `messages(id, session_id, role, content, tokens, created_at)`. First Alembic migration.
- `memory/history.py`: load the last N messages and save each turn.
- Keep context within a token budget: use a sliding window, plus a **running summary** of older turns stored in `sessions.summary`.
- **Done when:** after you restart the CLI with `--session <id>`, the conversation continues where it stopped.

## Phase 3 — Structured user facts (2 days)
- Table: `user_facts(id, user_id, category, key, value, confidence, source_message_id, status, created_at, updated_at)`. Example categories: preference, bio, work, relationship, goal.
- After each turn, an **extraction chain** with Pydantic structured output proposes facts as ADD / UPDATE / DELETE operations.
- `memory/facts.py` upserts by `(category, key)`, so duplicates and contradictions are resolved.
- Insert the active facts into the system prompt as a "What I know about you" block.
- **Done when:** you say "I moved to Pune", restart, and the twin knows it; "I moved to Bangalore" later updates the fact instead of adding a duplicate.

## Phase 4 — Semantic memory and RAG (2–3 days)
- Table: `memory_chunks(id, user_id, source_type[message|document|note], source_id, content, embedding vector(1536), content_tsv tsvector, metadata jsonb, created_at)`. It has an **HNSW index** on `embedding`, a GIN index on `content_tsv`, and a btree index on `user_id`.
- Embed past messages in the background after each turn.
- An ingestion command (`twin ingest ./docs`) loads documents (your resume, notes, markdown), chunks them, embeds them and stores them.
- `memory/semantic.py`: **hybrid search** in a single SQL query. It combines a pgvector cosine search (`<=>`) with Postgres full-text search (`ts_rank`) using **reciprocal rank fusion**. Every query is always filtered by `user_id` so users' data stays separate.
- Build the context from three memory types: facts, recent history, and the top-k retrieved chunks.
- **Done when:** you ask "what did I say about Kafka last week?" or "what's on my resume about Veo?" and the answer cites the retrieved content.

## Phase 5 — Tool calling (2 days)
- Switch to `langchain.agents.create_agent` with a **tool registry** (`tools/`):
  - Memory tools: `search_memory`, `remember_fact`, `forget_fact`. The agent now decides when to use memory.
  - Utility tools: `get_current_time`, `calculator`, `web_search` (Tavily), `notes` (CRUD in Postgres).
- Each tool carries metadata: `risk_level` (read / write / external) and a description. This prepares for Phase 7.
- **Done when:** for "remember I prefer window seats and find flights to Goa", the agent calls `remember_fact` and then `web_search`, in multiple steps.

## Phase 6 — API and UI (2–3 days)
- FastAPI endpoints: `POST /chat` (SSE stream of tokens and tool events), `GET /sessions`, `GET/DELETE /facts`, `POST /ingest`.
- Simple auth with an API key or JWT, so data is separated per user.
- UI (Streamlit or React): chat pane, tool-call trace, and a **memory panel** that shows facts with edit and delete.
- **Done when:** the full chat works in a browser with streaming and tool events shown.

## Phase 7 — HITL approvals and permission boundaries (2–3 days)
- `policy/permissions.yaml` sets a rule per tool or risk level: `allow`, `require_approval`, or `deny`. It also sets scopes such as "no external writes after 10pm" and spend or rate limits.
- Use the **`HumanInTheLoopMiddleware`** (or a LangGraph `interrupt()`) with the **Postgres checkpointer** (`langgraph-checkpoint-postgres`), so a paused run survives restarts.
- API: `GET /approvals/pending` and `POST /approvals/{id}` with approve / edit args / reject. The UI shows an approval card.
- Table: `audit_log(id, user_id, tool, args, decision, decided_by, result, created_at)`.
- Add new tools with real side effects to make this meaningful, for example `send_email` (Gmail API or SMTP to yourself) and `create_calendar_event`.
- **Done when:** "Email my manager that I'm on leave Friday" pauses for approval, you edit the draft in the UI and approve it, it sends, and the audit row exists.

## Phase 8 — Multi-step orchestration and delegated tasks (3–4 days)
- Use a LangGraph `StateGraph` in `agent/graph.py` with these nodes: **router** (chat vs. task), **planner** (breaks the goal into steps), **executor** (the tool-calling agent from Phase 5), **reflector** (checks results and re-plans or finishes).
- **Delegated tasks:** a `tasks` table (goal, plan, status, steps, result, schedule) and a worker (`tasks/worker.py`, using APScheduler or a simple polling loop) that runs long or scheduled tasks in the background. Use specialised sub-agents (research agent, writing agent) for parts of the work. Approvals from Phase 7 still apply inside tasks.
- API and UI: create a task, view its progress and steps, cancel it.
- **Done when:** "Research the top 3 vector DBs, compare them, and save a summary to my notes every Monday" creates a scheduled task, runs plan → research → write → save, and shows its progress.

## Phase 9 — Memory that improves from feedback (2–3 days)
- **Explicit feedback:** 👍/👎 on responses, plus corrections in chat ("No, I don't drink coffee"). A correction lowers the confidence of the matching fact or replaces it, and logs `memory_events` (fact history and provenance).
- **Implicit signals:** a fact gains confidence each time it is retrieved and used without a correction. Unused, low-confidence facts lose confidence over time.
- **Consolidation job** (nightly): merge duplicate facts, find contradictions with the LLM, summarise old episodic chunks into higher-level memories, and archive stale ones.
- **Memory review queue** in the UI: low-confidence or contradictory facts wait for you to confirm.
- **Done when:** a correction updates memory right away, and the nightly job merges near-duplicates and shows a diff.

## Phase 10 — Evaluation, observability, deployment (2–3 days)
- `evals/`: a dataset of about 30–50 scripted conversations that tests fact recall, update correctness, retrieval precision, and tool-choice accuracy. Run them with pytest plus an LLM-as-judge, and report numbers you can put on the resume (for example "92% fact-recall accuracy").
- LangSmith tracing, structured logging, and token and cost tracking per user.
- Dockerfile for the API and worker, then deploy to GCP Cloud Run or AWS ECS. Use managed Postgres (Cloud SQL or RDS, which both support pgvector).
- README with an architecture diagram, a demo GIF, and design decisions.

---

## Milestones you can show early
| After phase | You can honestly claim |
|---|---|
| 4 | Persistent memory: structured facts, conversation history, semantic retrieval (RAG, hybrid search in pgvector) |
| 5–6 | Tool-calling agent with streaming API |
| 7 | HITL approvals, permission boundaries, audit logging |
| 8 | Multi-step reasoning and delegated task management |
| 9–10 | Memory that improves from feedback, with evaluation metrics |

## Verification per phase
- Unit tests: `pytest` for repositories, the fact upsert logic, the hybrid-search ranking, and the policy guard.
- Integration: run `docker compose up`, then a scripted CLI or API conversation that checks the "Done when" criteria above.
- Start building the eval suite in Phase 3 and add a few cases each phase, so regressions show up early.

