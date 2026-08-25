"""
Devanagari-aware Text Splitter Module for Hindi RAG.

Handles Devanagari-specific punctuation like Purna Viram ('।') and Double Purna Viram ('॥'),
along with Unicode NFC normalization to prevent broken matras/conjuncts.
"""

import unicodedata
from typing import List, Dict, Any

class DevanagariTextSplitter:
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: List[str] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Devanagari-specific separator hierarchy:
        # Paragraph -> Line break -> Double Purna Viram -> Purna Viram -> English sentence bounds -> Space -> Character
        self.separators = separators or [
            "\n\n",
            "\n",
            "॥",
            "।",
            ". ",
            "? ",
            "! ",
            " ",
            ""
        ]

    def normalize_devanagari(self, text: str) -> str:
        """
        Normalize Unicode strings to NFC form.
        Fixes potential issues where Devanagari matras or nukta accents (e.g., क़, ख़)
        are decomposed into base characters + combining diacritics.
        """
        return unicodedata.normalize("NFC", text)

    def _split_text_with_separator(self, text: str, separator: str) -> List[str]:
        if not separator:
            return list(text)
        return text.split(separator)

    def split_text(self, text: str) -> List[str]:
        """
        Recursively splits text into chunks of maximum size `chunk_size`
        with overlap `chunk_overlap`.
        """
        normalized_text = self.normalize_devanagari(text)
        return self._recursive_split(normalized_text, self.separators)

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        final_chunks = []

        if not text or len(text) == 0:
            return final_chunks

        if len(text) <= self.chunk_size:
            return [text.strip()]

        # Pick appropriate separator
        separator = separators[-1]
        new_separators = []
        for i, s in enumerate(separators):
            if s == "":
                separator = s
                break
            if s in text:
                separator = s
                new_separators = separators[i + 1:]
                break

        splits = self._split_text_with_separator(text, separator)

        current_doc = []
        total_len = 0

        for s in splits:
            s_len = len(s) + (len(separator) if current_doc else 0)
            if total_len + s_len > self.chunk_size:
                if current_doc:
                    doc_str = (separator if separator else "").join(current_doc).strip()
                    if doc_str:
                        final_chunks.append(doc_str)

                    # Build overlap
                    while current_doc and total_len > self.chunk_overlap:
                        popped = current_doc.pop(0)
                        total_len -= len(popped) + len(separator)

                # If an individual split is still too large, split it further
                if len(s) > self.chunk_size and new_separators:
                    sub_chunks = self._recursive_split(s, new_separators)
                    final_chunks.extend(sub_chunks)
                    current_doc = []
                    total_len = 0
                else:
                    current_doc.append(s)
                    total_len += len(s)
            else:
                current_doc.append(s)
                total_len += s_len

        if current_doc:
            doc_str = (separator if separator else "").join(current_doc).strip()
            if doc_str:
                final_chunks.append(doc_str)

        return final_chunks

    def split_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Takes list of dicts with 'text' and optional 'metadata',
        returns list of chunks with metadata (chunk index, char offsets).
        """
        chunked_docs = []
        for doc_idx, doc in enumerate(documents):
            source_text = doc.get("text", "")
            meta = doc.get("metadata", {}).copy()
            chunks = self.split_text(source_text)

            current_pos = 0
            for chunk_idx, chunk_content in enumerate(chunks):
                char_start = source_text.find(chunk_content, current_pos)
                if char_start == -1:
                    char_start = current_pos
                char_end = char_start + len(chunk_content)
                current_pos = char_start + max(1, len(chunk_content) - self.chunk_overlap)

                chunk_meta = meta.copy()
                chunk_meta.update({
                    "chunk_id": f"doc_{doc_idx}_chunk_{chunk_idx}",
                    "chunk_index": chunk_idx,
                    "char_start": char_start,
                    "char_end": char_end,
                    "char_count": len(chunk_content)
                })

                chunked_docs.append({
                    "text": chunk_content,
                    "metadata": chunk_meta
                })
        return chunked_docs
