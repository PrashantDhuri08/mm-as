"""
Unit tests for Hindi RAG system using ChromaDB.
"""

import os
import pytest
from src.text_splitter import DevanagariTextSplitter
from src.embeddings import MultilingualEmbedder
from src.vector_store import ChromaVectorStore
from src.rag_pipeline import HindiRAGPipeline

SAMPLE_HINDI_TEXT = """
चंद्रयान-3 मिशन भारत का एक ऐतिहासिक अंतरिक्ष मिशन है।
इसने 23 अगस्त 2023 को चंद्रमा के दक्षिणी ध्रुव पर सफल सॉफ्ट लैंडिंग की।
विक्रम लैंडर में ChaSTE और ILSA पेलोड थे। प्रज्ञान रोवर ने चंद्रमा पर सल्फर की खोज की।
"""

def test_devanagari_splitter_purna_viram():
    splitter = DevanagariTextSplitter(chunk_size=100, chunk_overlap=20)
    chunks = splitter.split_text(SAMPLE_HINDI_TEXT)
    assert len(chunks) > 0
    for c in chunks:
        assert len(c.strip()) > 0
    norm = splitter.normalize_devanagari("क़ ख़ ग़")
    assert norm == "क़ ख़ ग़"

def test_embedder():
    os.environ["HF_HOME"] = "P:\\.cache\\huggingface"
    embedder = MultilingualEmbedder()
    vec = embedder.embed_query("चंद्रयान-3")
    assert isinstance(vec, list)
    assert len(vec) == 384  # paraphrase-multilingual-MiniLM-L12-v2 dim is 384

def test_chroma_vector_store(tmp_path):
    os.environ["HF_HOME"] = "P:\\.cache\\huggingface"
    store_dir = str(tmp_path / "chroma_test")
    store = ChromaVectorStore(collection_name="test_coll", persist_dir=store_dir)
    
    texts = [
        "चंद्रयान-3 का विक्रम लैंडर चंद्र सतह पर उतरा।",
        "प्रज्ञान रोवर ने सल्फर की खोज की।"
    ]
    metas = [{"id": 1}, {"id": 2}]
    embedder = MultilingualEmbedder()
    embeddings = embedder.embed_documents(texts)
    
    store.add_documents(texts=texts, embeddings=embeddings, metadatas=metas)
    assert store.count() == 2
    
    q_vec = embedder.embed_query("रोवर ने क्या खोज की?")
    results = store.search(q_vec, top_k=1)
    assert len(results) == 1
    assert "सल्फर" in results[0]["text"]

def test_pipeline_ingest(tmp_path):
    os.environ["HF_HOME"] = "P:\\.cache\\huggingface"
    sample_file = tmp_path / "sample_hindi.txt"
    sample_file.write_text(SAMPLE_HINDI_TEXT, encoding="utf-8")
    
    pipeline = HindiRAGPipeline(
        vector_store_type="chroma",
        collection_name="test_pipeline_coll"
    )
    stats = pipeline.ingest_document(str(sample_file))
    assert stats["total_chunks"] > 0
    
    res = pipeline.query("सॉफ्ट लैंडिंग किस तारीख को हुई थी?")
    assert len(res["retrieved_chunks"]) > 0
    assert "answer" in res
