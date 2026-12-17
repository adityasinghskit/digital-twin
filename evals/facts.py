"""Live extraction checks. Calls the real model: uv run python evals/facts.py"""
from langchain_core.messages import AIMessage

from twin.db.models import UserFact
from twin.llm import get_chat_model
from twin.memory.facts import extract_ops

CITY = UserFact(category="bio", key="home_city", value="Pune")
COFFEE = UserFact(category="preference", key="favorite_drink", value="coffee")

# (name, known facts, earlier messages, new message, expected [(op, key or None, text in value)])
CASES = [
    ("new fact", [], [], "I moved to Pune last week", [("ADD", None, "pune")]),
    ("update reuses key", [CITY, COFFEE], [], "I moved to Bangalore", [("UPDATE", "home_city", "bangalore")]),
    ("delete", [CITY, COFFEE], [], "Forget my favourite drink", [("DELETE", "favorite_drink", "")]),
    ("question", [CITY], [], "What's the weather like in Delhi?", []),
    ("hypothetical", [CITY], [], "What if I moved to Berlin someday?", []),
    ("needs context", [], [AIMessage("Are you vegetarian?")], "Yes, I am", [("ADD", None, "vegetarian")]),
    ("twin's claim is not a fact", [], [AIMessage("I love skydiving!")], "Explain Kafka partitions", []),
]


def matches(op, want) -> bool:
    kind, key, text = want
    return op.op == kind and key in (None, op.key) and text in f"{op.key} {op.value}".lower()


passed = 0
for name, known, context, message, expected in CASES:
    ops = extract_ops(get_chat_model(), known, context, message)
    ok = len(ops) == len(expected) and all(matches(o, w) for o, w in zip(ops, expected))
    passed += ok
    print("PASS" if ok else "FAIL", name)
    if not ok:
        print("     got:", [(o.op, o.category, o.key, o.value, o.confidence) for o in ops])
print(f"{passed}/{len(CASES)} passed")
