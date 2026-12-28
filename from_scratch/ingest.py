"""Step 1 of the pipeline: read the documents, chunk them, embed them, store them.

Run it once, and again whenever a document in data/ changes:

    uv run python -m from_scratch.ingest
"""

import re
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

import config
from from_scratch.ollama_client import embed


def split_into_chunks(text: str) -> list[str]:
    """Split on blank lines, so each paragraph becomes one chunk."""
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if p.strip()]


def load_chunks(data_dir: Path) -> list[tuple[str, str]]:
    """Return (file name, chunk) for every Markdown file in the folder."""
    return [
        (path.name, chunk)
        for path in sorted(data_dir.glob("*.md"))
        for chunk in split_into_chunks(path.read_text(encoding="utf-8"))
    ]


def ingest() -> int:
    """Rebuild the chunks table from the documents. Returns the number of chunks."""
    rows = load_chunks(config.DATA_DIR)
    if not rows:
        raise SystemExit(f"No Markdown text found in {config.DATA_DIR}")

    # Embed before touching the table, so a model error leaves the old data in place.
    vectors = embed([chunk for _, chunk in rows])
    dimensions = vectors.shape[1]

    # One transaction: readers see the old table until the new one is complete.
    with psycopg.connect(**config.DATABASE) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        # Rebuilding avoids duplicates and stale chunks, and allows a model with
        # a different vector size.
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute(
            f"""
            CREATE TABLE chunks (
                id        integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                source    text NOT NULL,
                content   text NOT NULL,
                embedding vector({dimensions}) NOT NULL
            )
            """
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (source, content, embedding) VALUES (%s, %s, %s)",
                [(source, chunk, vector) for (source, chunk), vector in zip(rows, vectors, strict=True)],
            )
    return len(rows)


if __name__ == "__main__":
    print(f"Stored {ingest()} chunks")
