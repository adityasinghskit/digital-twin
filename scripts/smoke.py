from sqlalchemy import text
from twin.config import settings
from twin.llm import get_chat_model, get_embeddings
from twin.db.engine import engine

print("LLM: ", get_chat_model().invoke("Say hi in 5 words").content)

vec = get_embeddings().embed_query("hello")
print("Embedding dim: ", len(vec), "(expected", settings.embedding_dim, ")")
assert len(vec) == settings.embedding_dim

with engine.begin() as conn:
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    print("Postgres: ", conn.execute(text("SELECT version()")).scalar())
    print("pgvector:", conn.execute(text("SELECT extversion FROM pg_extension WHERE extname='vector'")).scalar())

print("Phase 0 OK")