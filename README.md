# Research Paper RAG Chatbot

A conversational chatbot that lets you query a collection of research PDFs using
**Retrieval-Augmented Generation (RAG)** — built with **LangGraph**, **ChromaDB**,
**HuggingFace embeddings**, and **OpenAI GPT-4o** — served through a **FastAPI** backend
and a clean dark-themed chat UI.

---

## Project Structure

```
papers/
├── pdf/                        ← research PDFs (input)
├── chroma_db/                  ← persistent vector store (auto-created)
├── .env                        ← API keys (never commit)
├── requirements.txt            ← Python dependencies
│
├── ingest.py                   ← entry point: index PDFs into vector store
├── chatbot.py                  ← entry point: CLI multi-turn chat
├── api.py                      ← entry point: FastAPI backend + UI server
│
├── rag/                        ← modular pipeline package
│   ├── config.py               ← all paths, model names, and constants
│   ├── chunking.py             ← load PDFs and split into text chunks
│   ├── embedding.py            ← HuggingFace sentence-transformer model
│   ├── vectorstore.py          ← build and load the ChromaDB vector store
│   ├── retriever.py            ← similarity search over the vector store
│   ├── generator.py            ← OpenAI GPT-4o API call with context injection
│   └── graph.py                ← LangGraph state, nodes, and compiled pipeline
│
└── ui/                         ← web chat interface
    ├── index.html              ← chat UI (served by FastAPI)
    └── static/
        ├── style.css           ← dark theme styles
        └── app.js              ← chat logic (history, sources, typing indicator)
```

---

## How It Works

```
 PDF files
    │
    ▼
┌─────────────┐    ┌──────────────┐    ┌──────────────────┐
│ chunking.py │───►│ embedding.py │───►│ vectorstore.py   │
│ (load + split)   │ (MiniLM-L6)  │    │ (ChromaDB index) │
└─────────────┘    └──────────────┘    └──────────────────┘
                                                │
                          ┌─────────────────────┘
                          ▼
              ┌───────────────────────┐
User query ──►│      graph.py         │──► Answer + Sources
              │  [retrieve]─►[generate]│
              │  retriever.py  generator.py │
              └───────────────────────┘
                      │           ▲
                      ▼           │
               ChromaDB       GPT-4o API
              similarity      + retrieved
                search          context
```

### Pipeline steps

| Step | File | What it does |
|------|------|--------------|
| **1. Chunking** | `rag/chunking.py` | Loads every PDF page-by-page using `PyPDFLoader` and splits into 1 000-character overlapping chunks |
| **2. Embedding** | `rag/embedding.py` | Encodes each chunk with `all-MiniLM-L6-v2` (local, no API key needed); model is cached after first load |
| **3. Vector store** | `rag/vectorstore.py` | Stores embeddings in a local ChromaDB collection that persists to `chroma_db/` |
| **4. Retrieval** | `rag/retriever.py` | At query time, fetches the top-6 most similar chunks via cosine similarity and formats them with source + page metadata |
| **5. Generation** | `rag/generator.py` | Injects retrieved chunks into a system prompt and calls GPT-4o; requires citations in the reply |
| **6. Graph** | `rag/graph.py` | LangGraph wires retrieval and generation into a stateful pipeline that preserves multi-turn conversation history |

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add API keys to `.env`

```env
OPENAI_API_KEY=sk-...
HUGGINGFACEHUB_API_TOKEN=hf_...
```

### 3. Create the `pdf/` folder and add your PDFs

The `pdf/` directory is **not created automatically** — you must create it manually before running the ingestion step:

```bash
mkdir pdf
```

Then place your PDF files inside it:

```
papers/pdf/
├── 2503.21666v1.pdf
├── 2504.02811v1.pdf
└── ...
```

### 4. Index the PDFs (run once)

```bash
python ingest.py
```

To force a full rebuild:

```bash
python ingest.py --force
```

---

## Running the Web UI

```bash
uvicorn api:app --reload --port 8000
```

Then open **http://localhost:8000** in your browser.

The UI provides:
- **Live status card** — shows whether the vector store is ready and how many chunks are indexed
- **Chat bubbles** — dark-themed, with a typing indicator while waiting for a response
- **Sources panel** — after each answer, lists every PDF and page number that was retrieved
- **New conversation** button — clears history and starts fresh

---

## Running the CLI Chatbot

```bash
# Interactive multi-turn chat
python chatbot.py

# Single question, then exit
python chatbot.py "What ML methods are used for heat pump control?"
```

### CLI commands

| Input | Action |
|-------|--------|
| Any text | Ask a question about the papers |
| `sources` | Print the sources retrieved in the last turn |
| `quit` / `exit` | Exit the chatbot |

---

## Configuration

All tunable settings live in `rag/config.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace sentence-transformer |
| `EMBEDDING_DEVICE` | `cpu` | Device for embedding inference |
| `TOP_K` | `6` | Chunks retrieved per query |
| `LLM_MODEL` | `gpt-4o` | OpenAI model used for generation |
| `MAX_TOKENS` | `2048` | Maximum tokens in the LLM response |

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serves the chat UI |
| `GET` | `/api/health` | Liveness check |
| `GET` | `/api/status` | Vector-store stats (ready, chunk count) |
| `POST` | `/api/chat` | Send a message, receive reply + sources |

### `POST /api/chat` — request / response

```json
// Request
{
  "message": "What is the main contribution of paper X?",
  "history": [
    {"role": "user",      "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}

// Response
{
  "reply": "The main contribution is ...",
  "sources": ["2503.21666v1.pdf (p.3)", "2504.02811v1.pdf (p.7)"]
}
```

---

## Requirements

- Python 3.10+
- `openai` — GPT-4o generation
- `langchain`, `langchain-community`, `langchain-chroma`, `langchain-huggingface` — document loading, splitting, vector store integration
- `langgraph` — stateful RAG pipeline
- `chromadb` — local persistent vector store
- `sentence-transformers` — local embedding model
- `pypdf` — PDF parsing
- `fastapi`, `uvicorn` — web server
- `python-dotenv` — environment variable loading
