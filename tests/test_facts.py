import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from twin.db.models import Base, ChatSession, Message, User, UserFact
from twin.memory.facts import FactOp, apply_ops


@pytest.fixture
def db():
    engine = create_engine("sqlite://")  # in memory, so your real DB is never touched
    # SQLite has no vector type, so leave memory_chunks out.
    tables = [m.__table__ for m in (User, ChatSession, Message, UserFact)]
    Base.metadata.create_all(engine, tables=tables)
    with Session(engine) as session:
        session.add_all([User(id=1, name="a"), User(id=2, name="b")])
        session.flush()
        yield session


def op(kind, value="", key="home_city", confidence=0.9):
    return FactOp(op=kind, category="bio", key=key, value=value, confidence=confidence)


def rows(db):
    return db.scalars(select(UserFact).order_by(UserFact.id)).all()


def test_second_value_updates_instead_of_duplicating(db):
    apply_ops(db, 1, [op("ADD", "Pune")])
    apply_ops(db, 1, [op("ADD", "Bangalore", key="Home City")])  # wrong op, messy key
    assert [f.value for f in rows(db)] == ["Bangalore"]


def test_same_key_twice_in_one_batch(db):
    apply_ops(db, 1, [op("ADD", "Pune"), op("UPDATE", "Bangalore")])
    assert [f.value for f in rows(db)] == ["Bangalore"]


def test_delete_then_add_reactivates(db):
    apply_ops(db, 1, [op("ADD", "Pune")])
    apply_ops(db, 1, [op("DELETE")])
    assert rows(db)[0].status == "deleted"
    apply_ops(db, 1, [op("ADD", "Goa")])
    assert [(f.value, f.status) for f in rows(db)] == [("Goa", "active")]


def test_ignores_low_confidence_and_unknown_delete(db):
    assert apply_ops(db, 1, [op("ADD", "Pune", confidence=0.2), op("DELETE")]) == 0
    assert rows(db) == []


def test_users_are_separate(db):
    apply_ops(db, 1, [op("ADD", "Pune")])
    apply_ops(db, 2, [op("ADD", "Delhi")])
    apply_ops(db, 2, [op("DELETE")])
    assert [(f.user_id, f.status) for f in rows(db)] == [(1, "active"), (2, "deleted")]
