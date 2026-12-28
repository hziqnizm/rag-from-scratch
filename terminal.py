"""The question loop in the terminal, shared by both pipelines."""

from collections.abc import Callable
from typing import NamedTuple


class Match(NamedTuple):
    """A retrieved chunk and its cosine distance to the question."""

    content: str
    distance: float


def run(answer: Callable[[str], tuple[str, list[Match]]]) -> None:
    """Read questions until an empty line, and show the chunks behind each answer."""
    print("Ask about Malam Cafe. Press Enter on an empty line to quit.\n")
    while question := input("Ask: ").strip():
        reply, matches = answer(question)
        print("\nRetrieved chunks (cosine distance, lower is closer):")
        for match in matches:
            print(f"  {match.distance:.3f}  {match.content[:80]}...")
        print(f"\nAnswer: {reply}\n")
