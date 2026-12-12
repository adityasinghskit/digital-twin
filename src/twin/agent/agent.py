from collections.abc import Callable, Iterator

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage

from twin.agent.prompts import chat_prompt, load_profile
from twin.knowledge.retriever import Hit, format_hits, search
from twin.llm import get_chat_model


class Conversation:
    def __init__(
        self,
        model: BaseChatModel | None = None,
        profile: str | None = None,
        retriever: Callable[[str], list[Hit]] | None = None,
    ):
        self.model = model or get_chat_model()
        self.profile = profile if profile is not None else load_profile()
        self.retriever = retriever or search
        self.messages: list[BaseMessage] = []
        self.last_hits: list[Hit] = []
        self.chain = chat_prompt | self.model

    def stream(self, user_input: str) -> Iterator[str]:
        user_msg = HumanMessage(user_input)
        # Retrieved notes are per-turn context only; they are not stored in history.
        self.last_hits = self.retriever(user_input)
        reply: AIMessageChunk | None = None

        for chunk in self.chain.stream({
            "profile": self.profile,
            "context": format_hits(self.last_hits),
            "history": [*self.messages, user_msg],
        }):
            reply = chunk if reply is None else reply + chunk
            if text := chunk.text:
                yield text

        self.messages += [user_msg, AIMessage(reply.text if reply else "")]

    def reset(self) -> None:
        self.messages.clear()
        self.last_hits = []
