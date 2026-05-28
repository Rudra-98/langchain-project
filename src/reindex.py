"""
Script to re-index documents in the vector store.
Run this when you add new documents to the data folder.

This script is the offline indexing pipeline for the RAG system.
It wipes the existing ChromaDB vector store and rebuilds it from
scratch so that newly added documents are reflected immediately.
"""

import shutil
from pathlib import Path

# DirectoryLoader + TextLoader: walk the data folder and read every .txt file
from langchain_community.document_loaders import DirectoryLoader, TextLoader

# RecursiveCharacterTextSplitter: break long documents into overlapping chunks
from langchain.text_splitter import RecursiveCharacterTextSplitter

# HuggingFaceEmbeddings: convert each text chunk to a numeric vector
from langchain_huggingface import HuggingFaceEmbeddings

# Chroma: local vector database that stores and indexes the embeddings on disk
from langchain_community.vectorstores import Chroma

# ---------------------------------------------------------------------------
# CONFIGURATION  (must match the values used in rag_chat.py)
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent.parent / "data"       # Source .txt documents
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"  # Persisted vector index
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim sentence transformer


def reindex():
    """Clear and rebuild the vector store."""
    # STEP 1 — CLEAR EXISTING INDEX
    # Remove the entire chroma_db folder so we start with a clean slate.
    # This is necessary to avoid stale or duplicate vectors when documents
    # are added, removed, or modified in the data folder.
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
        print(f"Cleared existing vector store at {CHROMA_DIR}")

    # STEP 2 — DOCUMENT LOADING
    # DirectoryLoader recursively finds every .txt file under DATA_DIR.
    # Each file is loaded by TextLoader into a LangChain Document object
    # containing the raw text (page_content) and file metadata (source path).
    loader = DirectoryLoader(
        str(DATA_DIR),
        glob="**/*.txt",         # Match all .txt files at any depth
        loader_cls=TextLoader,   # Plain-text reader
        loader_kwargs={"encoding": "utf-8"}  # Explicit encoding avoids codec errors
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s)")

    if not documents:
        print("No documents found!")
        return

    # STEP 3 — CHUNKING
    # Large documents must be split because embedding models and LLMs both have
    # limited context windows.  RecursiveCharacterTextSplitter tries paragraph
    # breaks first, then sentence boundaries, to keep chunks semantically intact.
    # chunk_overlap=50 ensures that the boundary between two chunks still has
    # shared context so no information is lost at the split point.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,    # Maximum characters per chunk
        chunk_overlap=50,  # Characters shared between adjacent chunks
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunk(s)")

    # STEP 4 — EMBEDDING
    # Each chunk's text is passed through the sentence-transformer model which
    # outputs a 384-dimensional float vector.  Chunks with similar meaning
    # end up with geometrically close vectors (high cosine similarity).
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},  # Switch to "cuda" for GPU acceleration
    )

    # STEP 5 — VECTOR STORAGE
    # Chroma.from_documents() embeds every chunk and stores the vectors alongside
    # the original text in a persistent SQLite + FAISS index at CHROMA_DIR.
    # rag_chat.py will load this index at startup for retrieval.
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),  # Where to write the index on disk
    )

    print(f"Vector store created at {CHROMA_DIR}")
    print("Done! You can now run rag_chat.py")


if __name__ == "__main__":
    reindex()
