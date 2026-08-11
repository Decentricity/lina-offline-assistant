"""Chroma-based embedded vector store for long-term memory."""

import os
import time
from pathlib import Path

import chromadb

from .embedder import OllamaEmbedder


class MemoryStore:
    def __init__(self, db_path: str = "~/.local/share/companion-ai/chroma",
                 embedding_model: str = "nomic-embed-text",
                 ollama_url: str = "http://localhost:11434",
                 collection_name: str = "companion_memory"):
        self.db_path = os.path.expanduser(db_path)
        self.embedder = OllamaEmbedder(model=embedding_model, base_url=ollama_url)
        self.collection_name = collection_name
        self._client = None
        self._collection = None

    def _ensure_open(self):
        if self._client is None:
            Path(self.db_path).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=self.db_path)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def store(self, text: str, metadata: dict | None = None):
        """Store a memory snippet with its embedding."""
        self._ensure_open()
        embedding = self.embedder.embed(text)
        doc_id = f"mem_{int(time.time() * 1000)}"
        meta = metadata or {}
        meta["timestamp"] = time.time()
        self._collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[meta],
        )

    def query(self, text: str, top_k: int = 5) -> list[dict]:
        """Retrieve top-K relevant memories."""
        self._ensure_open()
        embedding = self.embedder.embed(text)
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        memories = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                memories.append({
                    "text": doc,
                    "metadata": meta,
                    "distance": dist,
                })
        return memories

    def count(self) -> int:
        self._ensure_open()
        return self._collection.count()
