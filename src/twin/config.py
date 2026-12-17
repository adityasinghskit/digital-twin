from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

class Settings(BaseSettings):
    model_config=SettingsConfigDict(env_file=".env", extra="ignore")
    database_url:str = "postgresql+psycopg://twin:twin@localhost:5432/twin"
    chat_model:str = "openai:gpt-5.4-mini"
    embedding_model:str = "google_genai:gemini-embedding-2"
    embedding_dim:int = 1536
    temperature:float = 0.3
    profile_path:str = "profile.md"
    user_name: str = "me"
    history_max_tokens: int = 2000   # unsummarized history allowed before folding
    history_keep_tokens: int = 800   # newest history kept word for word after folding
    fact_min_confidence: float = 0.6  # extracted facts below this are ignored
    retrieval_k: int = 5  # memories added to the prompt each turn

settings=Settings()