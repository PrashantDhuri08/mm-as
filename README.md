# 🇮🇳 Hindi Document RAG System (ChromaDB)

A production-grade Retrieval-Augmented Generation (RAG) system engineered specifically for **Hindi-language documents (Devanagari script)**. It processes Devanagari text, handles Unicode encoding nuances, chunks text preserving sentence boundaries (`।` Purna Viram), indexes embeddings in **ChromaDB**, and generates grounded answers in both **Hindi and English** using **Google Gemini** (with an automatic offline fallback synthesizer).

---

## 📸 Interactive Testing & Terminal Output

Here is the live interactive testing execution in the terminal demonstrating Devanagari query retrieval, score matching, and grounded RAG answer generation:

![Hindi RAG Interactive Testing Demo](rag_interactive_demo.png)

---

## 🛠️ How to Run & Test (Commands Guide)

The system supports running interactive queries (`uv run python main.py -i`), custom command-line queries, and dataset switching across all `.txt` documents present in the `data/` directory (`data/isro_chandrayaan_hindi.txt` and `data/mba.txt`).

### 1. Interactive Input Query Mode (`-i`)
Launch interactive mode where you can pick a dataset from `data/` and continuously ask queries (Hindi, English, or Mixed Hinglish):

```bash
uv run python main.py -i
```

**Interactive Menu Flow:**
```text
Available Documents in data/ directory:
  1. data/isro_chandrayaan_hindi.txt
  2. data/mba.txt

Select document number or enter file path [1]: 1
Ingested 18 chunks from data/isro_chandrayaan_hindi.txt

Entering Interactive Query Mode. Type 'exit' or 'quit' to stop.

Enter your query (Hindi / English / Mixed): चंद्रमा पर सल्फर की खोज किस उपकरण ने की?
```

---

### 2. Testing Specific `.txt` Datasets in `data/` Directory

#### A. ISRO Chandrayaan-3 Dataset (`data/isro_chandrayaan_hindi.txt`)
Run automated benchmark or custom input queries:

```bash
# Run benchmark queries on ISRO dataset
uv run python main.py data/isro_chandrayaan_hindi.txt

# Run a custom input query on ISRO dataset
uv run python main.py data/isro_chandrayaan_hindi.txt "चंद्रमा पर सल्फर की खोज किस उपकरण ने की?"
```

#### B. MBA Chai Wala Story Dataset (`data/mba.txt`)
Run automated benchmark or custom input queries:

```bash
# Run benchmark queries on MBA dataset
uv run python main.py data/mba.txt

# Run a custom input query on MBA dataset
uv run python main.py data/mba.txt "Prafull ne McDonald's mein kya kaam kiya tha aur hourly salary kitni thi?"
```

#### C. Default Automated Benchmark Suite
```bash
uv run python main.py
```

---

### 3. Run Pytest Test Suite
To run all unit tests via pytest:
```bash
uv run pytest
```

---

## 📊 Technical Deep Dive

### 1. Chunking Strategy for Hindi (Devanagari)
Standard character-based splitters split text at arbitrary character counts, damaging Devanagari text by severing **halants (्)**, **matras (तापीय -> ताप+ीय)**, or **nukta accents (क़, ख़)** from their base letters.

**`DevanagariTextSplitter` Hierarchy**:
- `\n\n` (Paragraph breaks)
- `\n` (Line breaks)
- `॥` (Double Purna Viram - stanza/section boundary)
- `।` (Purna Viram - Hindi sentence boundary)
- `. `, `? `, `! ` (English sentence boundaries)
- `" "` (Word spaces)

*Parameters*: `chunk_size = 500` characters (~80-100 Hindi words) with `chunk_overlap = 100` characters.

### 2. Why ChromaDB?
- **Zero Configuration**: SQLite & HNSW on-disk storage (`vector_db/chroma/`) requiring no external server/Docker setup.
- **Native Python Integration**: Clean, lightweight Python bindings with high read/write performance.
- **Cosine Distance Metric**: Standardized vector similarity math for semantic search.

### 3. Handling Hindi Text (Tokenization, Embeddings & Encoding)
- **Unicode Normalization (NFC Form)**: Unifies Devanagari precomposed code points (`unicodedata.normalize("NFC", text)`).
- **Multilingual Embedding Model (`paraphrase-multilingual-MiniLM-L12-v2`)**: Trained on 50+ languages, handling Devanagari WordPiece subword tokenization natively.
- **Encoding**: UTF-8 end-to-end across file I/O operations.
- **Zero-Downtime Fallback**: Embedded Devanagari subword character n-gram TF-IDF vectorizer fallback.

### 4. Future Enhancements
- **Cross-Encoder Reranking**: Re-scoring top candidates with `BAAI/bge-reranker-v2-m3`.
- **Hybrid Search**: Combining BM25 sparse keyword search with dense ChromaDB vector search via Reciprocal Rank Fusion (RRF).
- **OCR Integration**: Tesseract Devanagari (`hin.traineddata`) for scanned PDFs.

---

## 📂 Project Structure

```
.
├── data/
│   ├── isro_chandrayaan_hindi.txt   # Dataset 1: ISRO Chandrayaan-3 reference text
│   └── mba.txt                      # Dataset 2: MBA Chai Wala entrepreneur story
├── src/
│   ├── __init__.py
│   ├── text_splitter.py             # Devanagari-aware text splitter (Purna Viram '।')
│   ├── embeddings.py                # Multilingual embedding manager (MiniLM-L12)
│   ├── vector_store.py              # ChromaDB vector store module
│   ├── llm.py                       # Google Gemini API & grounded fallback generator
│   └── rag_pipeline.py              # End-to-end RAG pipeline
├── tests/
│   └── test_rag.py                  # Pytest unit testing suite
├── rag_interactive_demo.png         # Terminal testing screenshot
├── pyproject.toml                   # UV configuration file
├── conftest.py                      # Pytest setup configuration
├── main.py                          # Terminal demonstration & interactive script
└── README.md                        # Project documentation
```
