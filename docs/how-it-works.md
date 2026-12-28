# How it works

This page explains the ideas behind each step of the from-scratch pipeline. The [README](../README.md) covers setup and results, and [From scratch or LangChain?](from-scratch-vs-langchain.md) compares it with the framework version.

![Ingest: read the document, split it into chunks, embed each chunk and store them in pgvector. Ask: embed the question, find the three closest chunks by cosine distance, build the prompt and answer.](images/pipeline.png)

- [Why RAG](#why-rag)
- [1. Chunking](#1-chunking)
- [2. Embedding](#2-embedding)
- [3. Storing](#3-storing)
- [4. Retrieval](#4-retrieval)
- [5. Augmentation and generation](#5-augmentation-and-generation)
- [6. Evaluation](#6-evaluation)
- [What production systems add](#what-production-systems-add)

## Why RAG

A language model knows only what was in its training data. It has never seen your handbook, so it cannot know your alarm code.

RAG does not teach the model anything new. It hands the model the right notes just before it answers:

1. **Retrieve** the passages related to the question.
2. **Augment** the prompt with those passages.
3. **Generate** an answer from the prompt.

Sending the whole document would also work for a short handbook. It stops working when the collection is larger than the model's context window, and it makes every question slower.

## 1. Chunking

A chunk is a small piece of a document. If the whole handbook were a single vector, it would be a blurred average of every topic, and every question would match it a little. With one topic per chunk, a question about pets can match the pets paragraph and nothing else.

The handbook has one topic per paragraph, so the rule is to split on blank lines:

```python
paragraphs = re.split(r"\n\s*\n", text)
```

This gives 13 chunks: 12 paragraphs and the title. The title carries no facts, yet it reached the top 3 for 4 of the 12 test questions and used up a slot each time. None of those four answers was wrong, but it shows how chunking affects retrieval.

## 2. Embedding

An embedding model turns text into a list of numbers, called a vector. `nomic-embed-text` returns 768 numbers for any input. No single number has a readable meaning. What matters is that texts with similar meaning get similar vectors.

That is why "How many vacation days does a full-time employee get?" finds a paragraph that only mentions "annual leave".

Questions and chunks must use the same embedding model, because vectors from different models cannot be compared.

## 3. Storing

Each row holds the text and its vector, side by side:

```sql
CREATE TABLE chunks (
    id        integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source    text NOT NULL,
    content   text NOT NULL,
    embedding vector(768) NOT NULL
);
```

Storing the vectors means the handbook is embedded once, not every time the program starts. pgvector adds the `vector` type and the distance operators to an ordinary PostgreSQL database.

## 4. Retrieval

### Cosine similarity by hand

Think of each vector as an arrow. Cosine similarity measures how closely two arrows point in the same direction and ignores their length:

```
similarity = (a · b) / (|a| × |b|)
```

With two small vectors, a = (3, 4) and b = (4, 3):

```
a · b = 3×4 + 4×3 = 24
|a| = √(9 + 16) = 5
|b| = √(16 + 9) = 5
similarity = 24 / (5 × 5) = 0.96
```

A value of 1 means the same direction, and 0 means unrelated.

### The same search in NumPy

Without a database, the whole search is a few lines:

```python
similarity = vectors @ question / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(question))
top_3 = np.argsort(similarity)[::-1][:3]
```

### The same search in SQL

pgvector's `<=>` operator returns cosine **distance**, which is `1 - similarity`. Lower is closer, so the best match comes first:

```sql
SELECT content, embedding <=> %s AS distance
FROM chunks
ORDER BY distance
LIMIT 3;
```

pgvector has other distance operators as well:

| Operator | Measure | Note |
|---|---|---|
| `<=>` | Cosine distance | Direction only. Used here |
| `<#>` | Negative inner product | Direction and length |
| `<->` | Euclidean (L2) distance | Straight-line distance between the points |

Ollama returns vectors of length 1. For such vectors, all three operators rank the chunks in the same order.

### Exact and approximate search

This query compares the question with every row. That is exact, and instant for 13 rows. With a very large table it becomes slow, and an index such as HNSW is used instead. HNSW checks only part of the data, so it is much faster but can occasionally miss a close match.

## 5. Augmentation and generation

The retrieved chunks and the question go into one prompt:

```
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
```

The second line matters most. Vector search always returns the three closest chunks, even when none of them is relevant. Without permission to say "I don't know", a model is more likely to invent an answer.

Temperature is set to 0, so the same question gives nearly the same answer each time. That makes test results comparable.

## 6. Evaluation

A RAG answer can fail in two different places, and each needs a different fix:

| Failure | Meaning | Where to look |
|---|---|---|
| Retrieval miss | The right chunk was not found | Chunking, embedding model, top-k |
| Wrong answer after a hit | The chunk was found but used badly | Prompt, chat model, ranking |

`evaluate.py` scores them separately. In the current results every retrieval succeeds and one answer fails, so changing the embedding model would not help. The [README](../README.md#results) explains that failure.

## What production systems add

This project leaves out several things on purpose, to keep the core visible:

- **Hybrid search** combines vector search with keyword search, which is better at exact codes and names.
- **Reranking** uses a second model to reorder the results before they reach the prompt.
- **Smarter chunking** handles long sections, overlap between chunks, tables and PDFs.
- **Task prefixes.** `nomic-embed-text` was trained with prefixes such as `search_query:` and `search_document:`. This project does not use them, because retrieval already finds the right chunk for every test question.
- **Incremental ingestion** embeds only the documents that changed.
- **Access control** stops users from retrieving documents they are not allowed to read.
