
import re
from typing import List, Dict, Any, Optional
from src.text_splitter import DevanagariTextSplitter
from src.embeddings import MultilingualEmbedder
from src.vector_store import get_vector_store
from src.llm import RAGGenerator

class HindiRAGPipeline:
    def __init__(
        self,
        vector_store_type: str = "chroma",
        collection_name: str = "hindi_doc_rag",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ):
        self.splitter = DevanagariTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = MultilingualEmbedder(model_name=embedding_model)
        self.vector_store_type = vector_store_type
        self.collection_name = collection_name
        self.vector_store = get_vector_store(store_type=vector_store_type, collection_name=collection_name)
        self.generator = RAGGenerator()

    def ingest_document(self, file_path: str, doc_name: Optional[str] = None) -> Dict[str, Any]:
        
        if not doc_name:
            doc_name = file_path.split("/")[-1].split("\\")[-1]

        # Generate clean collection name unique to document
        clean_col = "doc_" + re.sub(r'[^a-zA-Z0-9_]', '_', doc_name)
        self.collection_name = clean_col
        self.vector_store = get_vector_store(store_type=self.vector_store_type, collection_name=clean_col)

        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        documents = [{
            "text": raw_text,
            "metadata": {"source": doc_name}
        }]

        # 1. Chunk document
        chunks = self.splitter.split_documents(documents)
        chunk_texts = [c["text"] for c in chunks]
        chunk_metadatas = [c["metadata"] for c in chunks]

        # 2. Generate Embeddings
        embeddings = self.embedder.embed_documents(chunk_texts)

        # 3. Add to Vector DB
        chunk_ids = [c["metadata"]["chunk_id"] for c in chunks]
        self.vector_store.add_documents(
            texts=chunk_texts,
            embeddings=embeddings,
            metadatas=chunk_metadatas,
            ids=chunk_ids
        )

        return {
            "document": doc_name,
            "collection": clean_col,
            "total_raw_chars": len(raw_text),
            "total_chunks": len(chunks),
            "vector_store": self.vector_store_type
        }

    def query(self, query_text: str, top_k: int = 3) -> Dict[str, Any]:
        
        # 1. Embed query
        query_vec = self.embedder.embed_query(query_text)

        # 2. Retrieve top-k chunks
        retrieved_chunks = self.vector_store.search(query_vec, top_k=top_k)

        # 3. Generate answer via LLM
        answer = self.generator.generate_answer(query_text, retrieved_chunks)

        return {
            "query": query_text,
            "retrieved_chunks": retrieved_chunks,
            "answer": answer,
            "top_k": top_k
        }
