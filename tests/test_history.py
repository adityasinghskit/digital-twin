from twin.db.models import Message
from twin.memory.history import split_for_summary


def turn(h: int, a: int) -> list[Message]:
    return [Message(role="human", tokens=h), Message(role="ai", tokens=a)]


def test_under_budget_folds_nothing():
    assert split_for_summary(turn(100, 100) * 3, max_tokens=2000, keep_tokens=800) == 0


def test_folds_oldest_whole_turns_down_to_keep():
    rows = turn(300, 300) + turn(300, 300) + turn(300, 300) + turn(300, 300)  # 2400 tokens
    assert split_for_summary(rows, max_tokens=2000, keep_tokens=800) == 6


def test_never_folds_latest_turn():
    rows = turn(100, 100) + turn(5000, 5000)
    assert split_for_summary(rows, max_tokens=2000, keep_tokens=800) == 2
