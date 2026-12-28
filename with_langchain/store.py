"""The LangChain vector store, shared by the ingest and ask steps."""

from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from sqlalchemy import URL

import config

# Separate from the `chunks` table, so both pipelines can be compared side by side.
TABLE = "langchain_chunks"

embeddings = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)

# PGVectorStore is asynchronous inside, even when it is called synchronously.
# asyncpg is used because async psycopg does not run on the default Windows event loop.
engine = PGEngine.from_connection_string(
    URL.create(
        "postgresql+asyncpg",
        username=config.DATABASE["user"],
        password=config.DATABASE["password"],
        host=config.DATABASE["host"],
        port=int(config.DATABASE["port"]),
        database=config.DATABASE["dbname"],
    )
)


def open_store() -> PGVectorStore:
    """Connect to the existing table. Cosine distance is the default measure."""
    return PGVectorStore.create_sync(engine, embeddings, TABLE)
