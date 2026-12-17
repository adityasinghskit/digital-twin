import pytest
from sqlalchemy.orm import Session

from twin.config import settings
from twin.db.engine import engine
from twin.db.models import ChatSession, MemoryChunk, User
from twin.memory.semantic import hybrid_search


@pytest.fixture
def db():
    """Real Postgres, but everything is rolled back, so your data is untouched."""
    with engine.connect() as conn:
        tx = conn.begin()
        with Session(bind=conn) as session:
            yield session
        tx.rollback()


@pytest.fixture
def users(db):
    pair = [User(name="test-semantic-a"), User(name="test-semantic-b")]
    db.add_all(pair)
    db.flush()
    return [u.id for u in pair]


def vec(axis: int) -> list[float]:
    """A unit vector along one axis: same axis = same meaning, others = unrelated."""
    return [1.0 if i == axis else 0.0 for i in range(settings.embedding_dim)]


def add(db, user_id, content, axis, source_type="document", source_id=None, **meta):
    db.add(MemoryChunk(
        user_id=user_id, source_type=source_type, source_id=source_id or content,
        content=content, embedding=vec(axis), meta=meta,
    ))
    db.flush()


def search(db, user_id, query, axis, k=5, session_id=None):
    return [r.content for r in hybrid_search(db, user_id, query, vec(axis), k, session_id)]


def test_match_on_both_beats_match_on_one(db, users):
    add(db, users[0], "events flow through a broker", 1)    # meaning only
    add(db, users[0], "kafka is also an author", 2)         # word only
    add(db, users[0], "kafka: a kafka key keeps order", 1)  # both
    assert search(db, users[0], "kafka", 1)[0] == "kafka: a kafka key keeps order"


def test_one_matching_word_is_enough(db, users):
    for i in range(5):
        add(db, users[0], f"filler {i}", 1)
    add(db, users[0], "built video ads with Veo", 2)
    assert "built video ads with Veo" in search(
        db, users[0], "what does my resume say about Veo?", 1, k=3
    )


def test_never_returns_another_users_chunks(db, users):
    add(db, users[0], "kafka secret", 1)
    assert search(db, users[1], "kafka secret", 1) == []


def test_skips_turns_still_visible_in_the_session(db, users):
    chat = ChatSession(user_id=users[0], summary_through_id=10)
    db.add(chat)
    db.flush()
    add(db, users[0], "old turn", 1, "message", "9", session_id=chat.id)
    add(db, users[0], "visible turn", 1, "message", "11", session_id=chat.id)
    assert search(db, users[0], "turn", 1, session_id=chat.id) == ["old turn"]
    assert len(search(db, users[0], "turn", 1)) == 2  # other sessions see both
