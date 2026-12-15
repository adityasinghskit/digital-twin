from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings

from twin.config import settings

_DIM_KWARG = {
    "google_genai": "output_dimensionality",
    "google_vertexai": "output_dimensionality",
    "openai": "dimensions"
}

@lru_cache
def get_chat_model(model: str | None = None):
    return init_chat_model(model or settings.chat_model, temperature=settings.temperature)

@lru_cache
def get_embeddings():
    provider = settings.embedding_model.split(":", 1)[0]
    kwargs = {}
    if dim_kwargs := _DIM_KWARG.get(provider):
        kwargs[dim_kwargs] = settings.embedding_dim
    return init_embeddings(settings.embedding_model, **kwargs)