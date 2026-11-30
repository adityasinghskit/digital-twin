from collections.abc import Iterator

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage

from twin.agent.prompts import chat_prompt, load_profile
from twin.llm import get_chat_model


class Conversation:
    def __init__(self, model: BaseChatModel | None = None, profile: str | None = None):
        self.model = model or get_chat_model()
        self.profile = profile if profile is not None else load_profile()
        self.messages: list[BaseMessage] = []
        self.chain = chat_prompt | self.model

    def stream(self, user_input: str) -> Iterator[str]:
        user_msg = HumanMessage(user_input)
        reply: AIMessageChunk | None = None

        for chunk in self.chain.stream(
            {"profile": self.profile, "history": [*self.messages, user_msg]}
        ):
            reply = chunk if reply is None else reply + chunk
            if text := chunk.text:
                yield text

        self.messages += [user_msg, AIMessage(reply.text if reply else "")]

    def reset(self) -> None:
        self.messages.clear()