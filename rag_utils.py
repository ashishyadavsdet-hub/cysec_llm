# rag_utils.py

import requests
import numpy as np
import pickle
import faiss
from PyPDF2 import PdfReader
from config import *

# =====================
# PDF LOADER
# =====================

def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


# =====================
# CHUNKING
# =====================

def chunk_document(text, chunk_size=CHUNK_SIZE):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks


# =====================
# OLLAMA CALLS
# =====================

def get_embedding(text):
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": text
        }
    )
    return response.json()["embedding"]


def call_llm(prompt):
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 120
            }
        }
    )
    return response.json()["response"]


# =====================
# VECTOR STORE
# =====================

def build_vector_store(chunks):
    embeddings = [get_embedding(chunk) for chunk in chunks]
    dimension = len(embeddings[0])

    index = faiss.IndexFlatL2(dimension)
    vectors = np.array(embeddings).astype("float32")
    index.add(vectors)

    return index


def save_index(index, chunks):
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNK_PATH, "wb") as f:
        pickle.dump(chunks, f)


def load_index():
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNK_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


# =====================
# RETRIEVAL
# =====================

def retrieve(question, index, chunks):
    question_embedding = get_embedding(question)
    D, I = index.search(
        np.array([question_embedding]).astype("float32"),
        TOP_K
    )
    return [chunks[i] for i in I[0]]
