"""Calls to the local Ollama server."""

import numpy as np
import requests

import config

# Loading a model from disk can take a while on the first request.
TIMEOUT_SECONDS = 180


def embed(texts: list[str]) -> np.ndarray:
    """Turn each text into a vector. Returns one row per text."""
    response = requests.post(
        f"{config.OLLAMA_URL}/api/embed",
        json={"model": config.EMBED_MODEL, "input": texts},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return np.array(response.json()["embeddings"])


def ask_llm(prompt: str) -> str:
    """Send one prompt to the chat model and return its full reply."""
    response = requests.post(
        f"{config.OLLAMA_URL}/api/chat",
        json={
            "model": config.CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # Temperature 0 keeps answers as repeatable as possible for evaluation.
            "options": {"temperature": 0},
        },
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]
