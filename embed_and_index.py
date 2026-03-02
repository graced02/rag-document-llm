from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from chunk_docs import chunk_documents

model = SentenceTransformer("all-MiniLM-L6-v2")
chunks = chunk_documents()

embeddings  = model.encode(chunks, convert_to_numpy = True, show_progress_bar = True)

dimension =  embeddings.shape[1]


def build_index(chunks,model_name = "all-MiniLM-L6-v2"):
    print("loading embedding model..")
    model =  SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]

    print("Generating embeddings...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    embeddings = embeddings.astype("float32")

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner Product for cosine

    index.add(embeddings)

    return index


def save_index(index, chunks):
    print("Saving FAISS index...")
    faiss.write_index(index, "faiss_index.bin")

    print("Saving chunk metadata...")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print("Index and metadata saved.")

if __name__ == "__main__":
    print("Chunking documents...")
    chunks = chunk_documents()
    print(f"Created {len(chunks)} chunks")

    index = build_index(chunks)

    print("FAISS index contains", index.ntotal, "vectors")

    save_index(index, chunks)