
#chunking is to have the data sperated into chunks of eihter a certain number of tokens or by the identificaiton of a delimiter. 
#after loading the document into a list we now divide the data of API documentation into chunks with a overlap for adapting with unequal division
from loading_doc import load_api_docs
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


def chunk_text (text, chunk_size = 500, overlap = 50):
    #taking token chunksize as 500 and overlap as 50 so that context can be preserved and it has enough room on either of the seperated sentences
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        #join operator
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)

    return chunks


def chunk_documents():
    docs = load_api_docs()
    all_chunks = []

    for doc in docs:
        chunks = chunk_text(doc["text"])
        for chunk in chunks:
            all_chunks.append({"text": chunk, "source": doc["source"]})
        
    return all_chunks


