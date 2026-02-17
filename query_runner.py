# query_runner.py

import time
from rag_utils import *

print("Loading vector index...")
index, chunks = load_index()

while True:

    question = input("\nAsk a question (or type exit): ")

    if question.lower() == "exit":
        break

    start = time.time()

    print("\nRetrieving relevant context...")
    retrieved_chunks = retrieve(question, index, chunks)

    context = "\n".join(retrieved_chunks)

    print("\nGenerating answer...")
    answer = call_llm(f"""
Use ONLY the context below to answer the question.

Context:
{context}

Question:
{question}
""")

    latency = round((time.time() - start) * 1000, 2)

    print("\nAnswer:\n")
    print(answer)

    print(f"\nLatency: {latency} ms")
