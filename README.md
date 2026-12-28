<h1 align="center">
  <img src="docs/images/banner.png" alt="RAG from scratch: the 13 handbook chunks ranked by cosine distance to one question">
</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/PostgreSQL_16-pgvector-4169E1?logo=postgresql&logoColor=white" alt="PostgreSQL 16 with pgvector">
  <img src="https://img.shields.io/badge/Ollama-local_models-333333?logo=ollama&logoColor=white" alt="Ollama, local models">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="MIT license"></a>
</p>

Ask a language model about a private document and it either refuses or guesses. Retrieval-augmented generation (RAG) fixes that: find the relevant passages first, then let the model answer from them.

This repository builds the same pipeline twice: once with plain Python, SQL and HTTP calls, so every step is visible, and once with LangChain, to see what a framework changes. Both run on your own machine, with no API key and no cost per question. The example document is an employee handbook for Malam Cafe, a fictional late-night coffee shop in Malaysia.

![Three questions answered in the terminal, with the retrieved chunks shown before each answer](docs/images/demo.gif)

<p align="center"><sub>Output and response times from a real session. The last question is not covered by the handbook, so the model says so.</sub></p>

## How it works

![The handbook is split into 13 chunks, each chunk becomes 768 numbers, the question becomes numbers too, the three closest chunks are found and the model answers from them](docs/images/how-it-works.gif)

<p align="center"><sub>The text, distances and vector values come from this pipeline. <a href="docs/images/how-it-works.mp4">Watch it in 1080p</a>.</sub></p>

The links go to the from-scratch version.

| Step | What happens | Code |
|---|---|---|
| Chunk | Split the document on blank lines, one topic per chunk | [`ingest.py`](from_scratch/ingest.py) |
| Embed | Turn each chunk into 768 numbers that represent its meaning | [`ollama_client.py`](from_scratch/ollama_client.py) |
| Store | Save the text and its vector in one PostgreSQL table | [`ingest.py`](from_scratch/ingest.py) |
| Retrieve | Order the chunks by cosine distance to the question, in SQL | [`ask.py`](from_scratch/ask.py) |
| Generate | Give the model the top chunks and tell it to use nothing else | [`ask.py`](from_scratch/ask.py) |

For the reasoning behind each step, including cosine similarity worked out by hand, read [How it works](docs/how-it-works.md).

## Quick start

You need [Docker](https://docs.docker.com/get-started/get-docker/), [Ollama](https://ollama.com/download) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The two models take about 2.8 GB of disk space.

**1. Get the code and the models**

```bash
git clone https://github.com/hziqnizm/rag-from-scratch.git
cd rag-from-scratch
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

**2. Create your settings file, then set your own password in `.env`**

```bash
cp .env.example .env
```

**3. Start the database and store the handbook**

```bash
docker compose up -d --wait
uv run python -m from_scratch.ingest
```

**4. Ask questions**

```bash
uv run python -m from_scratch.ask
```

To use your own documents, put Markdown files in `data/` and run the ingest step again.

**Optional: run the LangChain version**

Its packages are a separate extra, and it stores its chunks in its own table.

```bash
uv run --extra langchain python -m with_langchain.ingest
uv run --extra langchain python -m with_langchain.ask
```

## Results

`evaluate.py` asks 12 fixed questions. Ten have an answer in the handbook and two do not. Most are worded differently from the handbook, for example "vacation days" instead of "annual leave", so matching keywords is not enough.

| Measure | From scratch | LangChain |
|---|---|---|
| Right chunk in the top 3 | 10 / 10 | 10 / 10 |
| Correct answers | 11 / 12 | 11 / 12 |
| Unanswerable questions declined | 2 / 2 | 2 / 2 |
| Median time per question | 1.1 to 1.4 s | 1.0 to 1.2 s |
| Program start-up | 0.8 s | 4.5 s |
| Lines of code | 99 | 69 |
| Installed packages | 12 | 47 |

**The framework saves code, not mistakes.** Both versions gave identical replies to all 12 questions, because the models, prompt and chunks are the same. LangChain needs about 30% less code, but it installs four times as many packages and starts more slowly. [From scratch or LangChain?](docs/from-scratch-vs-langchain.md) compares the code step by step.

The scores were the same in all three runs, with no tuning after the first result. Tested on a laptop with a Ryzen 7 5800H, an RTX 3050 (4 GB) and 8 GB of RAM. The first question takes longer, about 20 seconds here, because the models have to load.

**The one failure is worth studying.** "How late can I get a coffee on a Saturday night?" gets "I don't know", although the opening hours were retrieved. They ranked third, behind the live music chunk and the cafe introduction. Given the opening hours alone, the same model answers 2am correctly. Retrieval found the answer, but the other chunks distracted a small model, which is the problem reranking is meant to solve.

Run it yourself:

```bash
uv run python evaluate.py from_scratch --runs 3
uv run --extra langchain python evaluate.py with_langchain --runs 3
```

## Limitations

- **Small test set.** Twelve questions on one short document show that the pipeline works. They do not predict accuracy on other data.
- **Keyword scoring.** The evaluation checks for expected facts, not the quality of the explanation.
- **Simple chunking.** Splitting on blank lines suits this handbook. Long paragraphs, tables and PDFs need a different strategy.
- **Full rebuild.** Each ingest embeds every document again. A larger collection should update only what changed.

## Roadmap

- [x] From-scratch pipeline on pgvector
- [x] The same pipeline in LangChain, scored with the same questions
- [ ] Hybrid search (keyword and vector) and reranking

## Project structure

```
├── config.py             Settings, prompt and top-k, shared by both pipelines
├── data/
│   ├── handbook.md       The example document
│   └── questions.json    Test questions with expected facts
├── from_scratch/
│   ├── ollama_client.py  Embedding and chat calls
│   ├── ingest.py         Chunk, embed, store
│   └── ask.py            Retrieve, build the prompt, answer
├── with_langchain/
│   ├── store.py          Embeddings and vector store
│   ├── ingest.py         Chunk, embed, store
│   └── ask.py            Retrieve, then run the chain
├── terminal.py           The question loop, shared by both pipelines
├── evaluate.py           Scores a pipeline on the test questions
├── docs/                 The concepts, and the comparison
└── docker-compose.yml    PostgreSQL with pgvector
```

## Credits

The from-scratch pipeline follows [How to Build RAG From Scratch in 50 Lines of Python](https://www.youtube.com/watch?v=f9uAG3AQGWM) by Tech With Tim. This version replaces the in-memory search with pgvector, separates ingestion from questions, and adds an evaluation.

## License

[MIT](LICENSE)
