## Simple RAG (Streamlit + Chroma + LangChain)

A minimal Retrieval-Augmented Generation (RAG) app:

- Upload **PDF / TXT / DOCX**
- Chunks are embedded and stored in a **local Chroma** database (`data/chroma_db`)
- Ask questions in a Streamlit chat UI and get answers grounded in your documents

---

## Requirements

- **Python**: 3.11+
- **Hugging Face**: an access token with permission to call Inference Endpoints / hosted models (used for both embeddings and chat in this project)

---

## Setup

### 1) Create and activate a virtual environment (Windows PowerShell)

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2) Install dependencies

This repo uses `pyproject.toml`, so a normal pip install works:

```bash
pip install .
```

---

## Configuration (.env)

Create a `.env` file in the repo root with:

```env
HUGGINGFACEHUB_ACCESS_TOKEN="YOUR_TOKEN"
HUGGINGFACE_EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
HUGGINGFACE_CHAT_MODEL="Qwen/Qwen2.5-7B-Instruct"
```

- **`HUGGINGFACEHUB_ACCESS_TOKEN`**: required (used by embeddings + chat)
- **`HUGGINGFACE_EMBEDDING_MODEL`**: optional (defaults to `sentence-transformers/all-MiniLM-L6-v2`)
- **`HUGGINGFACE_CHAT_MODEL`**: optional (defaults to `Qwen/Qwen2.5-7B-Instruct`)

Security note: don’t commit real tokens. If your `.env` already has a token, rotate it if it was ever pushed.

---

## Run the app

```bash
streamlit run streamlit_app.py
```

Then:

- Upload documents in the **sidebar**
- Click **Build / Update index**
  - **append**: keep existing Chroma DB and add new chunks
  - **replace**: delete the local DB and rebuild from uploaded files
- Ask questions in the chat input
- Expand **Sources** to see which chunks were retrieved

---

## Data directories

- **Vector store**: `data/chroma_db` (Chroma persistence directory)
- **Uploaded files**: `data/uploads`

If you want a clean slate, choose **Ingest mode → replace** in the UI (it deletes `data/chroma_db`).

---

## How it works (repo map)

- **Entry point**: `streamlit_app.py` → `app/ui/ui.py`
- **Document loading**: `app/documents/document_loader.py`
  - supports `.pdf`, `.txt`, `.docx`
  - adds metadata like `file_name`, `page`, `source`
- **Chunking**: `app/processors/chunking.py` (recursive character splitter)
- **Embeddings**: `app/embeddings/embedder.py` (Hugging Face endpoint embeddings)
- **Vector store**: `app/vectorstore/store.py` (Chroma, persisted to disk)
- **Retrieval**: `app/rag/retriever.py` (similarity search, configurable top‑k)
- **Prompt + LLM**:
  - `app/rag/prompt.py` (answers only from context; otherwise “I don’t know…”)
  - `app/rag/chain.py` (Hugging Face chat model)

---

## Troubleshooting

- **“No index found yet”**: upload docs and build the index in the sidebar first.
- **Auth/model errors**: verify `HUGGINGFACEHUB_ACCESS_TOKEN` and that your selected models are available to your account.
- **Slow or failing embedding/chat**: try smaller models, reduce chunk size, or reduce top‑k in the sidebar.
