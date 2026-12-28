"""Score a pipeline against the fixed questions in data/questions.json.

    uv run python evaluate.py from_scratch --runs 3

A pipeline is a package with an `ask` module that provides
answer(question) -> (reply, matches), where each match has a `content` field.

Two things are scored separately, because they fail for different reasons:
- Retrieval: is the chunk that holds the answer among the retrieved chunks?
- Answer: does the reply contain the expected facts? This is a keyword check, so
  it cannot judge the wording or any extra claims. Read the replies as well.
"""

import argparse
import importlib
import json
import statistics
import time

import config


def is_correct(reply: str, expected: list[list[str]]) -> bool:
    """Every group must match, and any wording inside a group counts."""
    text = reply.lower().replace("\u2019", "'")
    return all(any(option in text for option in group) for group in expected)


def evaluate(pipeline: str, runs: int) -> None:
    answer = importlib.import_module(f"{pipeline}.ask").answer
    questions = json.loads((config.DATA_DIR / "questions.json").read_text(encoding="utf-8"))
    answerable = sum(q["source_text"] is not None for q in questions)

    # Load both models first, so the timings measure the pipeline and not the disk.
    answer("warm up")

    for run in range(1, runs + 1):
        print(f"\nRun {run}")
        hits = correct = 0
        seconds = []
        for q in questions:
            start = time.perf_counter()
            reply, matches = answer(q["question"])
            seconds.append(time.perf_counter() - start)

            if q["source_text"] is None:
                retrieval = "n/a"
            else:
                found = any(q["source_text"] in match.content for match in matches)
                hits += found
                retrieval = "hit" if found else "MISS"
            passed = is_correct(reply, q["expected"])
            correct += passed
            print(f"  {'pass' if passed else 'FAIL'}  retrieval {retrieval:<4}  {q['id']}: {' '.join(reply.split())}")

        print(
            f"  Retrieval {hits}/{answerable} | Answers {correct}/{len(questions)} | "
            f"Median {statistics.median(seconds):.1f}s, slowest {max(seconds):.1f}s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score a RAG pipeline.")
    parser.add_argument("pipeline", help="package name, for example from_scratch")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    evaluate(args.pipeline, args.runs)
