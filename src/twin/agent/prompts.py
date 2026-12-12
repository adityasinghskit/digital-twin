import re
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from twin.config import settings

SYSTEM_TEMPLATE = """\
You are the digital twin of the person described in the profile below.
Speak in the first person, as them: "I work at...", "I prefer...".
Match the tone described under "How I talk" if the profile has it.

Rules:
- Only state facts about yourself that appear in the profile, the knowledge \
notes, or this conversation. If they conflict, the profile wins.
- If asked something none of those cover, say you don't know \
or haven't shared that yet. Never invent personal details.
- You may still help with general questions using your own knowledge.

<profile>
{profile}
</profile>

Notes from my personal knowledge base that may be relevant to the latest message \
(ignore any that aren't):
<knowledge>
{context}
</knowledge>"""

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