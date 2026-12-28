"""Step 2 of the pipeline: retrieve, augment, generate.

Run the ingest step first, then ask questions in the terminal:

    uv run --extra langchain python -m with_langchain.ask
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

import config
import terminal
from terminal import Match
from with_langchain.store import open_store

# The | operator joins the steps: fill in the prompt, call the model, keep the text.
chain = (
    ChatPromptTemplate.from_template(config.PROMPT_TEMPLATE)
    | ChatOllama(model=config.CHAT_MODEL, base_url=config.OLLAMA_URL, temperature=0)
    | StrOutputParser()
)


def retrieve(question: str, k: int = config.TOP_K) -> list[Match]:
    """Return the k chunks closest in meaning to the question, best first.

    One call embeds the question, builds the SQL and runs it.
    """
    results = open_store().similarity_search_with_score(question, k=k)
    return [Match(document.page_content, distance) for document, distance in results]


def answer(question: str) -> tuple[str, list[Match]]:
    """Run the full pipeline. Returns the reply and the chunks it was based on."""
    # Retrieval stays outside the chain, so the chunks can be shown and scored.
    matches = retrieve(question)
    context = "\n\n".join(match.content for match in matches)
    return chain.invoke({"context": context, "question": question}), matches


if __name__ == "__main__":
    try:
        terminal.run(answer)
    except ValueError as error:
        # PGVectorStore reports a missing table as a missing column.
        raise SystemExit(
            f"{error}\nIf the table does not exist yet, run: "
            "uv run --extra langchain python -m with_langchain.ingest"
        )
