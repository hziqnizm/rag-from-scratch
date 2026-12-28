"""Step 2 of the pipeline: retrieve, augment, generate.

Run the ingest step first, then ask questions in the terminal:

    uv run python -m from_scratch.ask
"""

from typing import NamedTuple

import psycopg
from pgvector.psycopg import register_vector

import config
from from_scratch.ollama_client import ask_llm, embed


class Match(NamedTuple):
    content: str
    distance: float


def retrieve(question: str, k: int = config.TOP_K) -> list[Match]:
    """Return the k chunks closest in meaning to the question, best first."""
    question_vector = embed([question])[0]
    with psycopg.connect(**config.DATABASE) as conn:
        register_vector(conn)
        # <=> is cosine distance: 0 means same direction, larger means less similar.
        rows = conn.execute(
            """
            SELECT content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
            """,
            (question_vector, k),
        ).fetchall()
    return [Match(*row) for row in rows]


def build_prompt(question: str, matches: list[Match]) -> str:
    """Augment the question with the retrieved chunks."""
    context = "\n\n".join(match.content for match in matches)
    return config.PROMPT_TEMPLATE.format(context=context, question=question)


def answer(question: str) -> tuple[str, list[Match]]:
    """Run the full pipeline. Returns the reply and the chunks it was based on."""
    matches = retrieve(question)
    return ask_llm(build_prompt(question, matches)), matches


def main() -> None:
    print("Ask about Malam Cafe. Press Enter on an empty line to quit.\n")
    while question := input("Ask: ").strip():
        try:
            reply, matches = answer(question)
        except psycopg.errors.UndefinedTable:
            raise SystemExit("No chunks found. Run: uv run python -m from_scratch.ingest")
        print("\nRetrieved chunks (cosine distance, lower is closer):")
        for match in matches:
            print(f"  {match.distance:.3f}  {match.content[:80]}...")
        print(f"\nAnswer: {reply}\n")


if __name__ == "__main__":
    main()
