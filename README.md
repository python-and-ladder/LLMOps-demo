# LLMOps-demo

A simple, fully local RAG (Retrieval-Augmented Generation) project using:

- **Ollama** — local LLM runtime
- **Gemma 3n (E2B)** — generation model (`gemma3n:e2b`)
- **nomic-embed-text** — embedding model
- **LangChain** — RAG pipeline
- **FAISS** — vector store
- **Streamlit** — UI
- **uv** — Python project & local virtualenv (`.venv`)

> Note: the prompt asked for `Gemma4:E2B`, which doesn't exist yet. The closest
> real Ollama model with the **E2B** variant is `gemma3n:e2b`. Update
> `LLM_MODEL` in [rag.py](rag.py) if you want a different model.

---

## 1. Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Ollama](https://ollama.com/download) running locally on port `11434`

Pull the models once:

```bash
ollama pull gemma3n:e2b
ollama pull nomic-embed-text
```

## 2. Setup (uv, local virtualenv)

`uv` creates a project-local `.venv/` by default. From the project root:

```bash
uv sync
```

This reads [pyproject.toml](pyproject.toml), resolves the lockfile, and
installs everything into `./.venv`.

## 3. Run

Make sure Ollama is running, then:

```bash
uv run streamlit run app.py
```

Open the URL Streamlit prints (usually <http://localhost:8501>).

1. Upload one or more PDF / TXT / MD files in the sidebar (try
   [data/sample.md](data/sample.md)).
2. Click **Build index**.
3. Ask a question.

## 4. Project layout

```
.
├── app.py            # Streamlit UI
├── rag.py            # LangChain + Ollama + FAISS RAG pipeline
├── data/             # Sample documents
├── pyproject.toml    # uv project config
├── .python-version   # pinned Python version
└── README.md
```

## 5. Configuration

Defaults live at the top of [rag.py](rag.py):

```python
LLM_MODEL = "gemma3n:e2b"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434"
```

Edit those constants to point at a different model or remote Ollama instance.
