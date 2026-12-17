import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import Row, String, cast, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, aliased

from twin.config import settings
from twin.db.engine import SessionLocal
from twin.db.models import ChatSession, MemoryChunk, Message
from twin.llm import get_embeddings

log = logging.getLogger(__name__)


# ---- searching -------------------------------------------------------------

# Two ranked lists, merged by reciprocal rank fusion: score = sum of 1 / (60 + rank).
# Ranks are comparable between the lists; cosine distance and ts_rank are not.
HYBRID_SQL = text("""
WITH q AS (
    -- plainto_tsquery joins words with AND; OR lets a partial match count.
    SELECT CAST(:embedding AS vector) AS vec,
           CAST(replace(CAST(plainto_tsquery('english', :query) AS text), '&', '|')
                AS tsquery) AS tsq
),
visible AS (
    SELECT c.* FROM memory_chunks c
    WHERE c.user_id = :user_id
      -- Skip turns of this session that the prompt already shows word for word.
      AND NOT EXISTS (
          SELECT 1 FROM sessions s
          WHERE c.source_type = 'message'
            AND s.id = :session_id
            AND s.id = CAST(c.metadata->>'session_id' AS int)
            AND CAST(c.source_id AS int) > s.summary_through_id
      )
),
by_meaning AS (
    SELECT id, row_number() OVER (ORDER BY distance) AS rank
    FROM (SELECT id, embedding <=> (SELECT vec FROM q) AS distance
          FROM visible ORDER BY distance LIMIT :pool) t
),
by_words AS (
    SELECT id, row_number() OVER (ORDER BY score DESC) AS rank
    FROM (SELECT id, ts_rank(content_tsv, (SELECT tsq FROM q)) AS score
          FROM visible WHERE content_tsv @@ (SELECT tsq FROM q)
          ORDER BY score DESC LIMIT :pool) t
)
SELECT c.source_type, c.content, c.metadata AS meta, c.created_at, r.score
FROM (
    SELECT id, sum(1.0 / (60 + rank)) AS score
    FROM (SELECT * FROM by_meaning UNION ALL SELECT * FROM by_words) ranked
    GROUP BY id
) r
JOIN memory_chunks c ON c.id = r.id
ORDER BY r.score DESC, c.id DESC
LIMIT :k
""")


def hybrid_search(
    db: Session,
    user_id: int,
    query: str,
    embedding: Sequence[float],
    k: int,
    session_id: int | None = None,
) -> Sequence[Row]:
    return db.execute(HYBRID_SQL, {
        "user_id": user_id,
        "query": query,
        "embedding": str(list(embedding)),
        "session_id": session_id or 0,  # 0 matches no session
        "pool": k * 4,
        "k": k,
    }).all()


def retrieve(user_id: int, query: str, session_id: int | None = None) -> Sequence[Row]:
    """Never raises: without memories the chat still works."""
    try:
        embedding = get_embeddings().embed_query(query)
        with SessionLocal() as db:
            return hybrid_search(
                db, user_id, query, embedding, settings.retrieval_k, session_id
            )
    except Exception:
        log.warning("Memory retrieval failed", exc_info=True)
        return []


def format_memories(rows: Sequence[Row]) -> str:
    def source(r: Row) -> str:
        if r.source_type == "message":
            return f"chat, {r.created_at:%Y-%m-%d}"
        return r.meta["title"]

    return "\n\n".join(f"({source(r)})\n{r.content}" for r in rows) or "(none)"


# ---- indexing chat turns ---------------------------------------------------

def index_messages(user_id: int, batch: int = 50) -> int:
    """Embed every turn that has no chunk yet, so a failed run is retried next time."""
    reply = aliased(Message)
    reply_text = (
        select(reply.content)
        .where(
            reply.session_id == Message.session_id,
            reply.role == "ai",
            reply.id > Message.id,
        )
        .order_by(reply.id)
        .limit(1)
        .scalar_subquery()
    )
    already_indexed = (
        select(MemoryChunk.id)
        .where(
            MemoryChunk.user_id == user_id,
            MemoryChunk.source_type == "message",
            MemoryChunk.source_id == cast(Message.id, String),
        )
        .exists()
    )
    stmt = (
        select(
            Message.id, Message.session_id, Message.content, Message.created_at,
            func.coalesce(reply_text, "").label("reply"),
        )
        .join(ChatSession, ChatSession.id == Message.session_id)
        .where(ChatSession.user_id == user_id, Message.role == "human", ~already_indexed)
        .order_by(Message.id)
        .limit(batch)
    )

    total = 0
    while True:
        with SessionLocal() as db:
            turns = db.execute(stmt).all()
            if not turns:
                return total
            # One chunk per turn: "Yes, I do" means nothing without the other half.
            contents = [f"User: {t.content}\nTwin: {t.reply[:1000]}" for t in turns]
            vectors = get_embeddings().embed_documents(contents)
            db.execute(
                insert(MemoryChunk).on_conflict_do_nothing(),  # another process got there first
                [
                    {
                        "user_id": user_id,
                        "source_type": "message",
                        "source_id": str(t.id),
                        "content": content,
                        "embedding": vector,
                        "meta": {"session_id": t.session_id},
                        "created_at": t.created_at,  # when it was said, not when indexed
                    }
                    for t, content, vector in zip(turns, contents, vectors, strict=True)
                ],
            )
            db.commit()
            total += len(turns)


# One worker, so runs never overlap. Python waits for it before exiting.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory")


def _index_safely(user_id: int) -> None:
    try:
        index_messages(user_id)
    except Exception:
        log.warning("Message indexing failed; will retry after the next turn", exc_info=True)


def index_in_background(user_id: int) -> None:
    _worker.submit(_index_safely, user_id)
