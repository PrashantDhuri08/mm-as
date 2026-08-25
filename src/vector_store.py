"""
ChromaDB Vector Database Module for Hindi Document RAG.

Handles persistent vector collection creation, document insertion with Devanagari metadata,
dimension check resilience, and Cosine Similarity retrieval.
"""

import os
from typing import List, Dict, Any, Optional

class ChromaVectorStore:
    def __init__(self, collection_name: str = "hindi_doc_rag", persist_dir: str = "vector_db/chroma"):
        import chromadb
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
        ids: Optional[List[str]] = None
    ):
        if ids is None:
            ids = [f"id_{i}" for i in range(len(texts))]

        # Flatten metadata values to primitive types for Chroma storage compatibility
        clean_metadatas = []
        for meta in metadatas:
            clean_meta = {}
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    clean_meta[k] = v
                else:
                    clean_meta[k] = str(v)
            clean_metadatas.append(clean_meta)

        try:
            self.collection.add(
                documents=texts,
                embeddings=embeddings,
                metadatas=clean_metadatas,
                ids=ids
            )
        except Exception as e:
            if "dimension" in str(e).lower() or "invalidargumenterror" in str(e).lower():
                # Re-create collection if embedding dimension changed
                self.client.delete_collection(self.collection_name)
                self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                self.collection.add(
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=clean_metadatas,
                    ids=ids
                )
            else:
                raise e

    def search(self, query_embedding: List[float], top_k: int = 3) -> List[Dict[str, Any]]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        formatted_results = []
        if results and results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            distances = results["distances"][0]

            for doc, meta, dist in zip(docs, metas, distances):
                # Cosine distance to similarity score conversion
                similarity_score = round(max(0.0, 1.0 - dist), 4)
                formatted_results.append({
                    "text": doc,
                    "metadata": meta,
                    "score": similarity_score,
                    "distance": dist
                })

        return formatted_results

    def count(self) -> int:
        return self.collection.count()


def get_vector_store(store_type: str = "chroma", collection_name: str = "hindi_doc_rag"):
    return ChromaVectorStore(collection_name=collection_name)
