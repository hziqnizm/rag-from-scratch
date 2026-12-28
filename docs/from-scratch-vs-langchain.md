# From scratch or LangChain?

Both pipelines in this repository do the same job with the same handbook, models, prompt, chunks and database. Only the code differs, so any difference below comes from the code and not from the setup.

- [The short answer](#the-short-answer)
- [Measurements](#measurements)
- [Step by step](#step-by-step)
- [What the framework hides](#what-the-framework-hides)
- [When to use which](#when-to-use-which)

## The short answer

LangChain made the code about 30% shorter. It did not make the answers better: all 12 replies were identical, including the one failure. The price is four times as many packages, a slower start and behavior you have to look up.

## Measurements

| Measure | From scratch | LangChain |
|---|---|---|
| Right chunk in the top 3 | 10 / 10 | 10 / 10 |
| Correct answers, same in 3 runs | 11 / 12 | 11 / 12 |
| Median time per question | 1.1 to 1.4 s | 1.0 to 1.2 s |
| Median time for retrieval alone | 60 ms | 38 ms |
| Program start-up | 0.8 s | 4.5 s |
| Lines of code | 99 | 69 |
| Installed packages | 12 | 47 |

Lines of code leave out comments, docstrings and blank lines. The hardware is listed in the [README](../README.md#results).

**Why is LangChain's retrieval faster?** It keeps its connections open. The from-scratch version opens a new database connection (about 20 ms) and a new HTTP connection (about 13 ms) for every question, because that keeps the code short and easy to follow. The SQL query itself takes less than 1 ms. A connection pool would remove most of the gap, and neither matters much next to the second the model needs to answer.

## Step by step

### Chunk

From scratch, the rule is visible:

```python
paragraphs = re.split(r"\n\s*\n", text)
return [p.strip() for p in paragraphs if p.strip()]
```

LangChain needs four settings to do the same:

```python
splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n"], keep_separator=False, chunk_size=1, chunk_overlap=0
)
```

### Embed and store

From scratch, the pipeline calls the embedding model, creates the table and inserts the rows itself:

```python
vectors = embed([chunk for _, chunk in rows])
...
cur.executemany(
    "INSERT INTO chunks (source, content, embedding) VALUES (%s, %s, %s)",
    [(source, chunk, vector) for (source, chunk), vector in zip(rows, vectors, strict=True)],
)
```

With LangChain, one call embeds the chunks and inserts them:

```python
engine.init_vectorstore_table(TABLE, vector_size, overwrite_existing=True)
open_store().add_documents(documents)
```

### Retrieve

From scratch, the search is an SQL query you can read:

```python
question_vector = embed([question])[0]
...
SELECT content, embedding <=> %s AS distance
FROM chunks
ORDER BY distance
LIMIT %s
```

With LangChain, one call embeds the question, builds the SQL and runs it:

```python
results = open_store().similarity_search_with_score(question, k=k)
```

### Generate

From scratch, the prompt is a formatted string sent over HTTP:

```python
return ask_llm(build_prompt(question, matches)), matches
```

LangChain joins the prompt, the model and the output into a chain:

```python
chain = (
    ChatPromptTemplate.from_template(config.PROMPT_TEMPLATE)
    | ChatOllama(model=config.CHAT_MODEL, base_url=config.OLLAMA_URL, temperature=0)
    | StrOutputParser()
)
```

## What the framework hides

Three things came up while building the second pipeline. None of them is a bug, but each one costs time if you do not know about it.

**The default splitter keeps this handbook in one piece.** `RecursiveCharacterTextSplitter` merges small paragraphs until a chunk is large enough. The whole handbook fits in a single default chunk, so every search would return everything and retrieval would do nothing. Always check how many chunks you get.

**The database driver matters on Windows.** `PGVectorStore` is asynchronous inside, even when it is called synchronously. With the `psycopg` driver it fails on Windows, because async psycopg cannot use the default event loop there. The `asyncpg` driver works.

**Rebuilding the table is not one transaction.** The from-scratch version replaces the table in a single transaction, so a failure leaves the old data in place. With LangChain, dropping the table and adding the documents are separate steps. If the second one fails, the table stays empty until the next ingest.

## When to use which

| Situation | Better fit | Why |
|---|---|---|
| Learning how RAG works | From scratch | Nothing is hidden |
| A small, stable pipeline | From scratch | Few packages to update, easy to debug |
| Trying several models or vector databases | LangChain | They share one interface, so swapping needs less code |
| Hybrid search | LangChain | `PGVectorStore` already supports it |

This comparison covers one small pipeline. A larger application with many integrations could lean further towards a framework.
