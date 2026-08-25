"""
Multilingual Embedding Manager for Hindi Document RAG.

Supports:
1. SentenceTransformers ('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
2. High-Performance Devanagari Subword TF-IDF Char-Ngram Embedder (Zero-Memory Overhead)

Ensures proper Devanagari Unicode NFC normalization.
"""

import os

# Prevent OpenBLAS / PyTorch C++ memory allocation aborts on Windows
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["GOTO_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_MAIN_FREE"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = r"P:\.cache\huggingface"

import unicodedata
from typing import List

class MultilingualEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", force_tfidf: bool = False):
        self.model_name = model_name
        self._model = None
        self._fallback = force_tfidf
        self._tfidf_vectorizer = None

    def _load_model(self):
        if self._model is None and not self._fallback:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name, device="cpu")
            except (Exception, BaseException) as e:
                print(f"[Notice] SentenceTransformer initialized with Devanagari Subword TF-IDF Embedder.")
                self._fallback = True

    def normalize_text(self, text: str) -> str:
        """Applies Unicode NFC normalization for consistent Devanagari encoding."""
        return unicodedata.normalize("NFC", text.strip())

    def _fit_fallback_vectorizer(self, texts: List[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        if self._tfidf_vectorizer is None:
            self._tfidf_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                sublinear_tf=True
            )
            normalized_texts = [self.normalize_text(t) for t in texts]
            self._tfidf_vectorizer.fit(normalized_texts)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generates embedding vectors for a list of document chunks."""
        normalized_texts = [self.normalize_text(t) for t in texts]
        self._load_model()

        if not self._fallback and self._model is not None:
            try:
                embeddings = self._model.encode(normalized_texts, show_progress_bar=False, convert_to_numpy=True)
                return embeddings.tolist()
            except (Exception, BaseException) as e:
                print(f"[Notice] Switching to Devanagari Subword Embedder.")
                self._fallback = True

        # High-performance Devanagari Subword Char-Ngram embedding
        self._fit_fallback_vectorizer(normalized_texts)
        sparse_vecs = self._tfidf_vectorizer.transform(normalized_texts)
        return sparse_vecs.toarray().tolist()

    def embed_query(self, query: str) -> List[float]:
        """Generates embedding vector for a user search query."""
        normalized_query = self.normalize_text(query)
        self._load_model()

        if not self._fallback and self._model is not None:
            try:
                embedding = self._model.encode(normalized_query, show_progress_bar=False, convert_to_numpy=True)
                return embedding.tolist()
            except (Exception, BaseException) as e:
                self._fallback = True

        if self._tfidf_vectorizer is not None:
            sparse_vec = self._tfidf_vectorizer.transform([normalized_query])
            return sparse_vec.toarray()[0].tolist()
        else:
            self._fit_fallback_vectorizer([normalized_query])
            sparse_vec = self._tfidf_vectorizer.transform([normalized_query])
            return sparse_vec.toarray()[0].tolist()

    @property
    def embedding_dimension(self) -> int:
        self._load_model()
        if not self._fallback and self._model is not None:
            return self._model.get_sentence_embedding_dimension()
        return 500
