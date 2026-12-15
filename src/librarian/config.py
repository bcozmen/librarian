import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV = os.getenv("APP_ENV", "dev")

load_dotenv(PROJECT_ROOT / f".env.{ENV}")


class Config:
    LLM_URL = os.getenv("LLM_URL")
    EMBEDDING_URL = os.getenv("EMBEDDING_URL")
    RERANKER_URL = os.getenv("RERANKER_URL")

    NEO4J_URI = os.getenv("NEO4J_URI")
    NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
    NEO4J_DATABASE = os.getenv("NEO4J_DATABASE")
    
    QUERY_DIRECTORY = os.getenv("QUERY_DIRECTORY")
