import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV = os.getenv("APP_ENV", "dev")

load_dotenv(PROJECT_ROOT / f".env.{ENV}")


class Config:
    EMBEDDING_URL: str = os.getenv("EMBEDDING_URL")
    EMBEDDING_API_KEY: str = os.getenv("EMBEDDING_API_KEY")

    RERANKER_URL: str = os.getenv("RERANKER_URL")
    RERANKER_API_KEY: str = os.getenv("RERANKER_API_KEY")
