# RAG Project

This repository contains a simple Retrieval-Augmented Generation (RAG) demo. It builds a vector index from local data and allows querying that index to retrieve relevant context for downstream LLM usage.

**Project Flow**
- **Data ingestion:** place source documents (PDFs, text) into the `data/` directory.
- **Index building:** run `python index_builder.py` to convert documents into embeddings and persist a FAISS index to `storage/vector.index`.
- **Querying:** run `python query_runner.py` to load the index and perform queries against it.
- **Utilities & config:** `rag_utils.py` contains helper functions for parsing and embedding; `config.py` holds configuration values.

**Key files**
- `config.py` — configuration values (paths, model settings).
- `index_builder.py` — build and persist the FAISS index from documents in `data/`.
- `query_runner.py` — load the index and run interactive or scripted queries.
- `rag_utils.py` — helper functions used by both builder and runner.

**Setup**
Prerequisites:
- Python 3.10 or newer

Recommended quick start:

```bash
# create virtual environment
python -m venv venv
source venv/bin/activate

# upgrade pip and install runtime dependencies
pip install --upgrade pip
pip install requests numpy faiss-cpu PyPDF2

# (optional) pin installed packages
pip freeze > requirements.txt
```

Build the index:

```bash
python index_builder.py
# this creates/updates storage/vector.index
```

Run the query runner:

```bash
python query_runner.py
```

Notes:
- If you have GPU-enabled FAISS support, substitute `faiss-cpu` with your GPU build.
- If your project requires additional packages, add them to `requirements.txt` and install with `pip install -r requirements.txt`.

