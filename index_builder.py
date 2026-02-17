# index_builder.py

import os
from rag_utils import *

PDF_PATH = "data/Ashish_Kumar_Yadav.pdf"

if not os.path.exists(PDF_PATH):
    print("PDF not found.")
    exit()

print("Loading PDF...")
text = load_pdf(PDF_PATH)

print("Chunking document...")
chunks = chunk_document(text)

print(f"Total chunks: {len(chunks)}")

print("Building vector store (embedding all chunks)...")
index = build_vector_store(chunks)

print("Saving index...")
save_index(index, chunks)

print("Index built successfully.")
