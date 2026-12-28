"""Step 1 of the pipeline: read the documents, chunk them, embed them, store them.

Run it once, and again whenever a document in data/ changes:

    uv run --extra langchain python -m with_langchain.ingest
"""

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from with_langchain.store import TABLE, embeddings, engine, open_store

# The splitter normally merges small pieces until they reach chunk_size. A size of 1
# prevents that, so each paragraph stays one chunk, exactly as in from_scratch.
# With the default settings, the whole handbook becomes a single chunk.
splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n"], keep_separator=False, chunk_size=1, chunk_overlap=0
)


def load_chunks(data_dir: Path) -> list[Document]:
    """Return one Document per paragraph, with its file name as metadata."""
    paths = sorted(data_dir.glob("*.md"))
    return splitter.create_documents(
        texts=[path.read_text(encoding="utf-8").strip() for path in paths],
        metadatas=[{"source": path.name} for path in paths],
    )


def ingest() -> int:
    """Rebuild the table from the documents. Returns the number of chunks."""
    documents = load_chunks(config.DATA_DIR)
    if not documents:
        raise SystemExit(f"No Markdown text found in {config.DATA_DIR}")

    # The table needs the vector size. Asking the model for it also confirms that the
    # model responds before the old table is dropped.
    vector_size = len(embeddings.embed_query("vector size"))

    # Unlike from_scratch, these two calls are not one transaction: if the second one
    # fails, the table is left empty and the ingest has to be run again.
    engine.init_vectorstore_table(TABLE, vector_size, overwrite_existing=True)
    open_store().add_documents(documents)
    return len(documents)


if __name__ == "__main__":
    print(f"Stored {ingest()} chunks")
