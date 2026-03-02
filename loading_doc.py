from pathlib import Path

def load_api_docs():
    data_dir = Path("/Users/gracedidla/Documents/RAG/ingestion/data/raw_docs")
    docs = []
    for file_path in Path(data_dir).glob("*.md"):
        if file_path.is_file():
            text = file_path.read_text(encoding="utf-8" , errors = "ignore")
            docs.append({
                "text": text,
                "source": file_path.name
            })
    return docs

if __name__ == "__main__":
    docs = load_api_docs()
    print(f"Loaded {len(docs)} documents")