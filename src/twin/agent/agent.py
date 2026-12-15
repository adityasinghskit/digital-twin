from collections.abc import Iterator

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage

from twin.agent.prompts import chat_prompt, load_profile
from twin.llm import get_chat_model
from twin.memory.history import load_window, maybe_summarize, save_turn


class Conversation:
    def __init__(
        self,
        session_id: int,
        model: BaseChatModel | None = None,
        profile: str | None = None,
    ):
        self.session_id = session_id
        self.model = model or get_chat_model()
        self.profile = profile if profile is not None else load_profile()
        self.chain = chat_prompt | self.model

    def stream(self, user_input: str) -> Iterator[str]:
        summary, history = load_window(self.session_id)  # DB is the source of truth
        reply: AIMessageChunk | None = None

        for chunk in self.chain.stream({
            "profile": self.profile,
            "summary": summary or "(nothing yet)",
            "history": [*history, HumanMessage(user_input)],
        }):
            reply = chunk if reply is None else reply + chunk
            if text := chunk.text:
                yield text

        # Only reached if the stream finished, so Ctrl-C still means "not saved".
        save_turn(self.session_id, user_input, reply.text if reply else "")
        maybe_summarize(self.session_id, self.model)
