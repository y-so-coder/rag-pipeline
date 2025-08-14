import faiss
import numpy as np
import os
import json
from pathlib import Path
import requests

VECTOR_DIM = 4096  # for llama3 (adjust to model output)
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"

class FAISSVectorStore:
    def __init__(self, index_path: str):
        self.index_path = index_path
        self.index = faiss.IndexFlatL2(VECTOR_DIM)
        self.doc_ids = []
        self.chunk_metadata = []

        if os.path.exists(index_path):
            self.load()

    def load(self):
        self.index = faiss.read_index(self.index_path)
        meta_path = self.index_path.replace(".index", ".meta.json")
        with open(meta_path, "r") as f:
            metadata = json.load(f)
            self.doc_ids = metadata["doc_ids"]
            self.chunk_metadata = metadata["chunk_metadata"]

    def save(self):
        faiss.write_index(self.index, self.index_path)
        meta_path = self.index_path.replace(".index", ".meta.json")
        with open(meta_path, "w") as f:
            json.dump({"doc_ids": self.doc_ids, "chunk_metadata": self.chunk_metadata}, f)

    def embed_text(self, texts):
        embeddings = []
        for text in texts:
            payload = {"model": "llama3", "prompt": text}
            response = requests.post(OLLAMA_EMBED_URL, json=payload)
            data = response.json()
            embedding = data.get("embedding")
            if embedding:
                embeddings.append(np.array(embedding, dtype=np.float32))
            else:
                embeddings.append(np.zeros((VECTOR_DIM,), dtype=np.float32))
        return np.vstack(embeddings)

    def add_chunks(self, chunks: list, doc_id: str):
        texts = [chunk["content"] for chunk in chunks]
        embs = self.embed_text(texts)
        self.index.add(embs)
        self.doc_ids.extend([doc_id] * len(chunks))
        self.chunk_metadata.extend(chunks)
        self.save()

    def search(self, query: str, top_k: int = 5):
        query_emb = self.embed_text([query])
        scores, indices = self.index.search(query_emb, top_k)
        results = []
        for idx in indices[0]:
            if idx < len(self.chunk_metadata):
                results.append(self.chunk_metadata[idx])
        return results
