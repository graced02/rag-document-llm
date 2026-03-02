import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import requests

def load_resources():
    # Load FAISS index
    index = faiss.read_index("faiss_index.bin")

    # Load chunks metadata
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    # Load embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    return index, chunks, model

def retrieve(query, index, chunks, model, k=5):
    # Embed query
    query_embedding = model.encode([query], convert_to_numpy=True)
    query_embedding = np.array(query_embedding).astype("float32")

    # Optional: normalize if you want cosine similarity
    faiss.normalize_L2(query_embedding)

    # Search index
    D, I = index.search(query_embedding, k)

    # Gather top-k chunks
    retrieved_chunks = [chunks[i] for i in I[0]]

    # Compute a simple confidence score (mean similarity)
    confidence = float(np.mean(D[0]))

    return retrieved_chunks, confidence


def generate_answer(query, retrieved_chunks):
    context = "\n\n".join([c["text"] for c in retrieved_chunks])

    prompt = f"""
You are an expert assistant answering questions based ONLY on the provided documentation.
If the answer is not contained in the context, say "I do not know."

Context:
{context}

Question:
{query}
"""

    # Call Ollama local API
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]

if __name__ == "__main__":
    print("Loading resources...")
    index, chunks, model = load_resources()
    print("Resources loaded. shoot your questions.\n")

    while True:
        query = input("Ask a question (or type 'exit'): ").strip()

        if query.lower() in ["exit", "quit"]:
            print("Exiting.")
            break

        # Retrieve top chunks + confidence
        retrieved, confidence = retrieve(query, index, chunks, model)

        print(f"\nRetrieval confidence: {confidence:.4f}")

        CONFIDENCE_THRESHOLD = 0.4
        # Confidence threshold check
        if confidence < CONFIDENCE_THRESHOLD:
            print("Low confidence. Insufficient documentation evidence, I'd rather not answer.\n")
            continue

        # Generate grounded answer
        answer = generate_answer(query, retrieved)

        print("\nAnswer:\n")
        print(answer)
        print("\n" + "-"*60 + "\n")