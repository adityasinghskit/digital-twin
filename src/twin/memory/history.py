from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    get_buffer_string,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from twin.config import settings
from twin.db.engine import SessionLocal
from twin.db.models import ChatSession, Message, User

_TYPES = {"human": HumanMessage, "ai": AIMessage}

summary_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You maintain a running summary of a conversation between a person (the user) "
        "and their digital twin. Merge the new messages into the current summary. Keep "
        "facts the user shared, decisions, open questions and the current topic. Drop "
        "small talk. Third person, under 200 words. Return only the summary."
    )),
    ("human", "Current summary:\n{summary}\n\nNew messages:\n{transcript}"),
])


def to_lc(m: Message) -> BaseMessage:
    return _TYPES[m.role](m.content)


# ---- users & sessions ------------------------------------------------------

def get_or_create_user(name: str) -> int:
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.name == name))
        if user is None:
            user = User(name=name)
            db.add(user)
            db.commit()
        return user.id


def create_session(user_id: int) -> int:
    with SessionLocal() as db:
        chat = ChatSession(user_id=user_id)
        db.add(chat)
        db.commit()
        return chat.id


def get_session(session_id: int) -> ChatSession | None:
    with SessionLocal() as db:
        return db.get(ChatSession, session_id)


def list_sessions(user_id: int):
    n_messages = (
        select(func.count(Message.id))
        .where(Message.session_id == ChatSession.id)
        .scalar_subquery()
    )
    first_question = (
        select(Message.content)
        .where(Message.session_id == ChatSession.id, Message.role == "human")
        .order_by(Message.id)
        .limit(1)
        .scalar_subquery()
    )
    stmt = (
        select(ChatSession.id, ChatSession.updated_at,
               n_messages.label("n"), first_question.label("preview"))
        .where(ChatSession.user_id == user_id)
        .order_by(ChatSession.updated_at.desc())
    )
    with SessionLocal() as db:
        return db.execute(stmt).all()


# ---- the window ------------------------------------------------------------

def _unsummarized(db: Session, chat: ChatSession) -> Sequence[Message]:
    return db.scalars(
        select(Message)
        .where(Message.session_id == chat.id, Message.id > chat.summary_through_id)
        .order_by(Message.id)
    ).all()


def load_window(session_id: int) -> tuple[str, list[BaseMessage]]:
    """The running summary plus every message not yet folded into it."""
    with SessionLocal() as db:
        chat = db.get(ChatSession, session_id)
        rows = _unsummarized(db, chat)
        return chat.summary, [to_lc(r) for r in rows]


def save_turn(session_id: int, human: str, ai: str) -> int:
    """Both messages in one commit: a turn is saved whole or not at all.

    Returns the id of the human message.
    """
    with SessionLocal() as db:
        saved = []
        for role, text in (("human", human), ("ai", ai)):
            tokens = count_tokens_approximately([_TYPES[role](text)])
            saved.append(Message(session_id=session_id, role=role, content=text, tokens=tokens))
        db.add_all(saved)
        db.get(ChatSession, session_id).updated_at = func.now()
        db.commit()
        return saved[0].id


def split_for_summary(rows: Sequence[Message], max_tokens: int, keep_tokens: int) -> int:
    """How many of the oldest rows to fold into the summary (0 = none).

    Folds only when the window is over max_tokens, keeps roughly the newest
    keep_tokens, cuts only after an AI message so a turn is never split, and
    never folds the latest turn.
    """
    remaining = sum(r.tokens for r in rows)
    if remaining <= max_tokens:
        return 0
    cut = 0
    for i, r in enumerate(rows[:-2]):
        remaining -= r.tokens
        if r.role == "ai":
            cut = i + 1
            if remaining <= keep_tokens:
                break
    return cut


def maybe_summarize(session_id: int, model: BaseChatModel) -> bool:
    with SessionLocal() as db:
        chat = db.get(ChatSession, session_id)
        rows = _unsummarized(db, chat)
        cut = split_for_summary(rows, settings.history_max_tokens, settings.history_keep_tokens)
        if cut == 0:
            return False

        folded = rows[:cut]
        transcript = get_buffer_string(
            [to_lc(r) for r in folded], human_prefix="User", ai_prefix="Twin"
        )
        result = (summary_prompt | model).invoke(
            {"summary": chat.summary or "(none yet)", "transcript": transcript}
        )
        chat.summary = result.text.strip()
        chat.summary_through_id = folded[-1].id
        db.commit()
        return True
