from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

class Settings(BaseSettings):
    model_config=SettingsConfigDict(env_file=".env", extra="ignore")
    database_url:str = "postgresql+psycopg://twin:twin@localhost:5433/twin"
    chat_model:str = "openai:gpt-5.4-mini"
    embedding_model:str = "google_genai:gemini-embedding-2"
    embedding_dim:int = 1536
    temperature:float = 0.3
    profile_path:str = "profile.md"
    knowledge_dir:str = "knowledge"
    retrieval_k:int = 4
    retrieval_min_score:float = 0.0

settings=Settings()