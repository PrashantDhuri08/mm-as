"""
Main demonstration & interactive query runner for Hindi Document RAG System using ChromaDB.

Supports:
- Pass custom document file: `uv run main.py data/mba.txt`
- Pass custom document + query: `uv run main.py data/mba.txt "Prafull Billore kaun hai?"`
- Interactive mode: `uv run main.py -i`
- Automated mixed-language benchmark: `uv run main.py`
"""

import os
import sys
import warnings
from glob import glob

# Environment & Cache paths setup for drive space stability
if "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = r"P:\.cache\huggingface"
if "UV_CACHE_DIR" not in os.environ:
    os.environ["UV_CACHE_DIR"] = r"P:\.uv_cache"
if "TMP" not in os.environ:
    os.environ["TMP"] = r"P:\.tmp"
if "TEMP" not in os.environ:
    os.environ["TEMP"] = r"P:\.tmp"

# Threading & environment optimizations
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

warnings.filterwarnings("ignore")

# Force UTF-8 stdout encoding for Windows console (Devanagari / Rich compatibility)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt

from src.rag_pipeline import HindiRAGPipeline

console = Console(force_terminal=True)

DEFAULT_BENCHMARKS = {
    "isro_chandrayaan_hindi.txt": [
        {"lang": "Pure Hindi", "query": "चंद्रयान-3 मिशन के मुख्य उद्देश्य क्या हैं?"},
        {"lang": "Pure Hindi", "query": "विक्रम लैंडर पर कौन-कौन से वैज्ञानिक पेलोड लगाए गए थे?"},
        {"lang": "Pure English", "query": "What was the main discovery made by the LIBS payload on Pragyan rover?"},
        {"lang": "Mixed (Hinglish)", "query": "Chandrayaan-3 ka main objective kya tha aur Vikram lander ne landing kab ki?"}
    ],
    "mba.txt": [
        {"lang": "Pure Hindi", "query": "प्रफुल्ल बिल्लोरे कौन हैं और उन्हें किस नाम से जाना जाता है?"},
        {"lang": "Pure English", "query": "In which city did Prafull start his journey and which MBA exam was he preparing for?"},
        {"lang": "Mixed (Hinglish)", "query": "Prafull ne McDonald's mein kya kaam kiya tha aur hourly salary kitni thi?"},
        {"lang": "Mixed (Hindi + Eng)", "query": "प्रफुल्ल ने चाय का business stall खोलने का decision क्यों लिया?"}
    ]
}

def execute_query(pipeline: HindiRAGPipeline, query_text: str, query_type: str = "Custom Query"):
    console.print(f"\n[bold white on blue] Query [{query_type}] [/bold white on blue] [bold yellow]{query_text}[/bold yellow]")

    res = pipeline.query(query_text, top_k=2)

    # Print Retrieved Chunks Table
    chunks_table = Table(show_header=True, header_style="bold yellow", box=None)
    chunks_table.add_column("Rank", style="dim", width=6)
    chunks_table.add_column("Score", style="bold green", width=8)
    chunks_table.add_column("Retrieved Chunk Preview (Hindi Context)", style="white")

    for rank, chunk in enumerate(res["retrieved_chunks"], 1):
        score_str = f"{chunk['score']:.4f}"
        preview = chunk["text"].replace("\n", " ")
        if len(preview) > 130:
            preview = preview[:130] + "..."
        chunks_table.add_row(f"#{rank}", score_str, preview)

    console.print(chunks_table)

    # Print Generated Answer Panel
    console.print(Panel(
        res["answer"],
        title=f"[bold green]RAG Answer[/bold green]",
        border_style="green"
    ))
    console.print("-" * 80)

def list_available_docs() -> list[str]:
    data_files = glob("data/*.txt") + glob("data/*.md")
    return sorted(data_files)

def run_demo():
    args = sys.argv[1:]
    doc_path = None
    custom_query = None

    # Parse arguments
    if args:
        if args[0] in ["-i", "--interactive"]:
            available_files = list_available_docs()
            console.print("\n[bold cyan]Available Documents in data/ directory:[/bold cyan]")
            for idx, fpath in enumerate(available_files, 1):
                console.print(f"  [bold yellow]{idx}.[/bold yellow] {fpath}")

            choice = Prompt.ask("\n[bold yellow]Select document number or enter file path[/bold yellow]", default="1")
            if choice.isdigit() and 1 <= int(choice) <= len(available_files):
                doc_path = available_files[int(choice) - 1]
            else:
                doc_path = choice if os.path.exists(choice) else available_files[0]

            console.print(Panel.fit(
                f"[bold cyan]Hindi Document RAG System (ChromaDB Vector Database)[/bold cyan]\n"
                f"[green]Vector Database:[/green] [bold yellow]ChromaDB (Persistent Collection)[/bold yellow]\n"
                f"[green]Embedding Model:[/green] sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2\n"
                f"[green]Active Document:[/green] {doc_path}",
                title="[bold green]Hindi RAG Initializing[/bold green]"
            ))

            pipeline = HindiRAGPipeline(vector_store_type="chroma")
            stats = pipeline.ingest_document(doc_path)
            console.print(f"[bold green]Ingested {stats['total_chunks']} chunks from {doc_path}[/bold green]")

            console.print("\n[bold green]Entering Interactive Query Mode. Type 'exit' or 'quit' to stop.[/bold green]\n")
            while True:
                try:
                    user_q = Prompt.ask("\n[bold yellow]Enter your query (Hindi / English / Mixed)[/bold yellow]")
                    if user_q.strip().lower() in ["exit", "quit", "q"]:
                        break
                    if user_q.strip():
                        execute_query(pipeline, user_q.strip(), query_type="Interactive Query")
                except (KeyboardInterrupt, EOFError):
                    console.print("\n[bold green]Exiting Interactive Mode.[/bold green]")
                    break
            return
        else:
            # Check if first arg is a file path
            if os.path.exists(args[0]):
                doc_path = args[0]
                if len(args) > 1:
                    custom_query = " ".join(args[1:])
            else:
                custom_query = " ".join(args)

    if not doc_path:
        doc_path = os.path.join("data", "mba.txt") if os.path.exists(os.path.join("data", "mba.txt")) else os.path.join("data", "isro_chandrayaan_hindi.txt")

    console.print(Panel.fit(
        f"[bold cyan]Hindi Document RAG System (ChromaDB Vector Database)[/bold cyan]\n"
        f"[green]Vector Database:[/green] [bold yellow]ChromaDB (Persistent Collection)[/bold yellow]\n"
        f"[green]Embedding Model:[/green] sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2\n"
        f"[green]Document:[/green] {doc_path}",
        title="[bold green]Hindi RAG System Initializing[/bold green]"
    ))

    # Initialize RAG Pipeline with ChromaDB
    pipeline = HindiRAGPipeline(vector_store_type="chroma")

    # 1. Ingest document
    console.print("\n[bold yellow]Step 1: Ingesting & Chunking Hindi Document...[/bold yellow]")
    stats = pipeline.ingest_document(doc_path)

    table_stats = Table(title="Document Ingestion Summary", show_header=True, header_style="bold magenta")
    table_stats.add_column("Property", style="cyan")
    table_stats.add_column("Value", style="green")
    table_stats.add_row("Document Name", stats["document"])
    table_stats.add_row("Raw Character Count", str(stats["total_raw_chars"]))
    table_stats.add_row("Generated Chunks", str(stats["total_chunks"]))
    table_stats.add_row("Vector DB Backend", "ChromaDB")
    console.print(table_stats)

    # 2. Execute Query
    if custom_query:
        console.print("\n[bold yellow]Step 2: Executing User Custom Query...[/bold yellow]")
        execute_query(pipeline, custom_query, query_type="User Custom Query")
    else:
        doc_fname = os.path.basename(doc_path)
        queries = DEFAULT_BENCHMARKS.get(doc_fname, [
            {"lang": "Pure Hindi", "query": "इस दस्तावेज़ का मुख्य विषय क्या है?"},
            {"lang": "Pure English", "query": "What is the main topic of this document?"}
        ])

        console.print("\n[bold yellow]Step 2: Executing Benchmark Queries for Active Document...[/bold yellow]\n")
        for q_info in queries:
            execute_query(pipeline, q_info["query"], query_type=q_info["lang"])

if __name__ == "__main__":
    run_demo()
