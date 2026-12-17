import logging
import re
from collections.abc import Sequence
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, get_buffer_string
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from twin.config import settings
from twin.db.engine import SessionLocal
from twin.db.models import UserFact

log = logging.getLogger(__name__)

Category = Literal["preference", "bio", "work", "relationship", "goal"]


# ---- what the LLM returns --------------------------------------------------

class FactOp(BaseModel):
    op: Literal["ADD", "UPDATE", "DELETE"]
    category: Category
    key: str = Field(description="Short snake_case name for the fact, e.g. home_city")
    value: str = Field(description="The fact itself, short. Empty string for DELETE.")
    confidence: float = Field(description="0 to 1: how clearly the user stated this")


class FactOps(BaseModel):
    ops: list[FactOp] = Field(description="Empty if there is nothing worth remembering")


extract_prompt = ChatPromptTemplate.from_messages([
    ("system", """\
You maintain long-term memory about the user. Read the user's NEW message and \
return the changes to make to the known facts.

- ADD: a new lasting fact about the user.
- UPDATE: a known fact changed. Copy its category and key exactly.
- DELETE: the user says a known fact is no longer true, or asks to forget it, \
and gives no replacement. Copy its category and key exactly.

Rules:
- Use only what the user states in the NEW message. The earlier messages are \
there only to explain references such as "yes" or "there".
- Never create a second key for something a known fact already covers.
- Skip questions, hypotheticals, passing moods, one-off tasks and facts about \
other people that say nothing about the user.
- Most messages contain no lasting facts. Then return an empty list."""),
    ("human", """\
Known facts:
{facts}

Earlier messages:
{context}

NEW message:
{message}"""),
])


# ---- reading ---------------------------------------------------------------

def _active(db: Session, user_id: int) -> Sequence[UserFact]:
    return db.scalars(
        select(UserFact)
        .where(UserFact.user_id == user_id, UserFact.status == "active")
        .order_by(UserFact.category, UserFact.key)
    ).all()


def list_facts(user_id: int) -> Sequence[UserFact]:
    with SessionLocal() as db:
        return _active(db, user_id)


def format_facts(facts: Sequence[UserFact]) -> str:
    return "\n".join(f"- {f.category}.{f.key}: {f.value}" for f in facts) or "(none yet)"


# ---- writing ---------------------------------------------------------------

def normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")[:100]


def apply_ops(
    db: Session, user_id: int, ops: Sequence[FactOp], source_message_id: int | None = None
) -> int:
    """Apply the proposed changes and return how many were applied. Caller commits."""
    applied = 0
    for op in ops:
        key = normalize_key(op.key)
        value = op.value.strip()
        if not key or op.confidence < settings.fact_min_confidence:
            continue

        fact = db.scalar(select(UserFact).where(
            UserFact.user_id == user_id,
            UserFact.category == op.category,
            UserFact.key == key,
        ))

        if op.op == "DELETE":
            if fact is None or fact.status == "deleted":
                continue
            fact.status = "deleted"
        else:  # ADD and UPDATE are both an upsert: the row decides, not the LLM
            if not value:
                continue
            if fact is None:
                fact = UserFact(user_id=user_id, category=op.category, key=key)
                db.add(fact)
            fact.value = value
            fact.confidence = min(op.confidence, 1.0)
            fact.status = "active"

        fact.source_message_id = source_message_id
        fact.updated_at = func.now()
        db.flush()  # so a later op in the same batch sees this row
        applied += 1
    return applied


# ---- extraction ------------------------------------------------------------

def extract_ops(
    model: BaseChatModel,
    facts: Sequence[UserFact],
    context: Sequence[BaseMessage],
    message: str,
) -> list[FactOp]:
    chain = extract_prompt | model.with_structured_output(FactOps)
    result = chain.invoke({
        "facts": format_facts(facts),
        "context": get_buffer_string(
            list(context), human_prefix="User", ai_prefix="Twin"
        ) or "(none)",
        "message": message,
    })
    return result.ops if result else []


def learn_from_turn(
    user_id: int,
    message_id: int,
    message: str,
    context: Sequence[BaseMessage],
    model: BaseChatModel,
) -> int:
    """Extract and store facts. Never raises: a memory failure must not break chat."""
    try:
        ops = extract_ops(model, list_facts(user_id), context, message)
        with SessionLocal() as db:
            applied = apply_ops(db, user_id, ops, message_id)
            db.commit()
            return applied
    except Exception:
        log.warning("Fact extraction failed", exc_info=True)
        return 0
