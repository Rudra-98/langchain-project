# RAG (Retrieval-Augmented Generation) — Architecture & Data Flow

This document explains every stage of the RAG pipeline implemented in this project,
covering both the **offline indexing** path (`reindex.py`) and the **online chat** path
(`rag_chat.py`).

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    OFFLINE  INDEXING                        │
│                    (reindex.py)                             │
│                                                             │
│  data/*.txt  ──►  Load  ──►  Chunk  ──►  Embed  ──►  Store │
│                                                  chroma_db/ │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                    ONLINE  CHAT                             │
│                    (rag_chat.py)                            │
│                                                             │
│  User Question                                              │
│       │                                                     │
│       ▼                                                     │
│  [Embed Question]──►[Vector Search in ChromaDB]             │
│                              │                              │
│                              ▼                              │
│                      Top-k Relevant Chunks                  │
│                              │                              │
│                              ▼                              │
│       ┌─────────────────────────────────┐                   │
│       │  QA Prompt  =  system prompt    │                   │
│       │             +  chat history     │                   │
│       │             +  context chunks   │                   │
│       │             +  user question    │                   │
│       └──────────────────┬──────────────┘                   │
│                          ▼                                  │
│                  Local LLM (Ollama)                         │
│                          │                                  │
│                          ▼                                  │
│                  Grounded Answer + Sources                  │
└─────────────────────────────────────────────────────────────┘
```

---

## Offline Indexing Pipeline (`reindex.py`)

Run once before the first chat session, and again any time documents are added or changed.

### Step 1 — Clear Existing Index

```
shutil.rmtree(chroma_db/)
```

Deletes the entire persisted vector store so there are no stale or duplicate vectors
from previous runs.  Skipped if the folder does not yet exist.

---

### Step 2 — Document Loading

```
DirectoryLoader(data/, glob="**/*.txt") → list[Document]
```

| Detail | Value |
|--------|-------|
| Loader class | `DirectoryLoader` + `TextLoader` |
| Scope | All `.txt` files recursively under `data/` |
| Output | List of `Document(page_content=..., metadata={"source": "..."})` |

Each `Document` carries the full text of one file and the file path as metadata.

---

### Step 3 — Chunking

```
RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    .split_documents(documents) → list[Document]
```

| Parameter | Value | Reason |
|-----------|-------|--------|
| `chunk_size` | 500 chars | Fits within embedding model context; small enough for precise retrieval |
| `chunk_overlap` | 50 chars | Prevents loss of context at chunk boundaries |
| Split strategy | Paragraph → sentence → word | Preserves natural sentence structure |

Overlapping chunks look like this:

```
Chunk 1: [------------ 500 chars ------------]
Chunk 2:                          [---- 50 shared ----][--- 450 new ---]
```

---

### Step 4 — Embedding

```
HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2")
    .embed_documents(chunks) → list[float[384]]
```

| Detail | Value |
|--------|-------|
| Model | `all-MiniLM-L6-v2` |
| Output dimensions | 384-dimensional float vector |
| Device | CPU (configurable to CUDA) |
| Similarity metric | Cosine similarity |

Semantically similar chunks get vectors that point in the same direction in 384-D space.

---

### Step 5 — Vector Storage

```
Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db/")
```

ChromaDB stores three things per chunk on disk:

| Column | Content |
|--------|---------|
| `id` | Auto-generated UUID |
| `embedding` | 384-dim float vector (FAISS index) |
| `document` | Original chunk text |
| `metadata` | Source file path, chunk index |

Persistence format: SQLite (`chroma.sqlite3`) + flat FAISS binary files.

---

## Online Chat Pipeline (`rag_chat.py`)

Runs interactively, one turn at a time.

### Step 1 — Startup: Load or Build Vector Store

```python
if chroma_db/ exists and non-empty:
    load_vectorstore()        # Fast path — attach to existing index
else:
    load_documents()
    split_documents()
    create_vectorstore()      # Slow path — full index build
```

---

### Step 2 — LLM + Chain Initialisation

```python
llm = ChatOllama(model="llama3.2", temperature=0.7)
retriever = vectorstore.as_retriever(search_type="similarity", k=3)
```

| Component | Role |
|-----------|------|
| `ChatOllama` | Calls the local Ollama server for text generation |
| `retriever` | Embeds query → cosine search → returns top-3 chunks |

---

### Step 3 — Question Contextualization (multi-turn support)

```
contextualize_q_prompt | llm  →  standalone_question
```

For follow-up questions that refer to earlier turns (e.g. *"Tell me more about that"*),
this sub-chain rewrites the question into a self-contained form before retrieval.

**Example:**

| Turn | Input | After Contextualization |
|------|-------|-------------------------|
| 1 | "What is supervised learning?" | (unchanged) |
| 2 | "What are some examples?" | "What are examples of supervised learning?" |

---

### Step 4 — Retrieval

```python
docs = retriever.invoke(user_question)
# Returns top-3 Document objects with highest cosine similarity to the question
```

The user question is embedded with the same `all-MiniLM-L6-v2` model, and ChromaDB
returns the `k=3` stored chunks whose vectors are closest in cosine distance.

---

### Step 5 — Augmented Generation

The RAG chain assembles the final prompt and calls the LLM:

```
input dict
  { question, chat_history }
       │
       ▼
RunnablePassthrough.assign(context=retriever(question))
       │
       ▼  { question, chat_history, context }
       │
       ▼
qa_prompt renders:
  ┌────────────────────────────────────────────┐
  │ system: "Answer using the context below.  │
  │          If unknown, say you don't know." │
  │ chat_history: [turn1, turn2, ...]          │
  │ human: "{question}"                        │
  │                                            │
  │ [context injected via system prompt]       │
  └────────────────────────────────────────────┘
       │
       ▼
ChatOllama  →  AIMessage.content  (the final answer)
```

---

### Step 6 — Update Chat History

```python
chat_history.add_user_message(user_input)
chat_history.add_ai_message(answer)
```

`ChatMessageHistory` holds an in-memory list of `HumanMessage` / `AIMessage` objects.
The full list is passed back into the chain on every subsequent turn so the LLM can
reference prior context.

---

## Data Flow Summary

```
data/*.txt
    │
    │  [reindex.py or first run of rag_chat.py]
    ▼
TextLoader → Document(page_content, metadata)
    │
    ▼
RecursiveCharacterTextSplitter → chunk Documents (500 chars, 50 overlap)
    │
    ▼
HuggingFaceEmbeddings (all-MiniLM-L6-v2) → 384-dim float vectors
    │
    ▼
ChromaDB (chroma_db/) ← persisted on disk
    │
    │  [every chat turn in rag_chat.py]
    ▼
User Question → embed → cosine search → top-3 chunks (context)
    │
    ▼
QA Prompt (system + chat_history + context + question)
    │
    ▼
ChatOllama (llama3.2) → grounded text answer
    │
    ▼
Print answer + source previews → append to ChatMessageHistory
```

---

## Key Configuration Values

| Variable | File | Default | Purpose |
|----------|------|---------|---------|
| `OLLAMA_MODEL` | `rag_chat.py` | `llama3.2` | Local LLM for generation |
| `EMBEDDING_MODEL` | both files | `all-MiniLM-L6-v2` | Sentence embedding model |
| `chunk_size` | both files | `500` | Max characters per chunk |
| `chunk_overlap` | both files | `50` | Shared chars between chunks |
| `k` (retriever) | `rag_chat.py` | `3` | Chunks returned per query |
| `temperature` | `rag_chat.py` | `0.7` | LLM creativity (0 = deterministic) |

---

## Running the Project

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Pull the LLM (one-time)
ollama pull llama3.2

# 3a. First run — auto-builds index and starts chat
python src/rag_chat.py

# 3b. After adding new documents — rebuild the index
python src/reindex.py

# 3c. Start chat with the updated index
python src/rag_chat.py
```
