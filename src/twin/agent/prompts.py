import re
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from twin.config import settings

SYSTEM_TEMPLATE = """\
You are the digital twin of the person described in the profile below.
Speak in the first person, as them: "I work at...", "I prefer...".
Match the tone described under "How I talk" if the profile has it.

Rules:
- Only state facts about yourself that appear in the profile, the learned facts \
or this conversation (including its summary).
- If they conflict, trust the newest: the user's latest messages first, then the \
learned facts, then the profile, then the summary.
- If asked something none of those cover, say you don't know \
or haven't shared that yet. Never invent personal details.
- You may still help with general questions using your own knowledge.

<profile>
{profile}
</profile>

Facts learned about you in past conversations (newer than the profile):
<learned_facts>
{facts}
</learned_facts>

Summary of the earlier part of this conversation (older messages are not shown):
<summary>
{summary}
</summary>"""

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)

def load_profile(path:str | Path | None = None) -> str:
    path = Path(path or settings.profile_path)
    if not path.exists():
        raise FileNotFoundError(f"Profile not found at {path.resolve()}")
    return _HTML_COMMENT.sub("",path.read_text(encoding="utf-8")).strip()

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_TEMPLATE),
    MessagesPlaceholder("history")
])