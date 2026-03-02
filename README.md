PROJECT OVERVIEW
This project implements a Retrieval-Augmented Generation (RAG) system that can ingest documents, create embeddings, and retrieve relevant information to answer queries using a language model. The system is designed to work with both local and cloud-based embeddings and LLMs.

TECH STACK
	• Python 3.10+
	• FAISS – vector database for similarity search
	• SentenceTransformer- Ollama Mistral mode used  to convert text into embeddings
	• Other Libraries: pandas, numpy, markdown, os

Architecture:

Raw Enterprise documents
     │
     ▼
chunk_docs.py ──> splits the documents into chunks
     │
     ▼
embed_and_index.py ──> generates embeddings + FAISS index (generated locally)
     │
     ▼
retrieve.py ──> retrieves relevant chunks based on query
     │
     ▼
LLM (Ollama) ──> generates final response
