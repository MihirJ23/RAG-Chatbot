"""
ingest.py
---------
Loads documents from the /data directory, chunks them, generates embeddings,
and stores them in ChromaDB for later retrieval.

Run this once before starting the app, and re-run whenever you add new documents.

Usage:
    python ingest.py
"""

import os
import logging
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import Settings
import chromadb

from config import (
    OPENAI_API_KEY,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DATA_DIR,
    CHROMA_DIR,
    CHROMA_COLLECTION,
    STORAGE_DIR,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def validate_data_dir():
    """Check that the data directory exists and contains supported files."""
    data_path = Path(DATA_DIR)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory '{DATA_DIR}' not found. Create it and add documents.")

    supported_extensions = {".pdf", ".txt", ".md", ".docx"}
    files = [f for f in data_path.iterdir() if f.suffix.lower() in supported_extensions]

    if not files:
        raise ValueError(
            f"No supported documents found in '{DATA_DIR}'. "
            f"Add PDF, TXT, MD, or DOCX files and try again."
        )

    logger.info(f"Found {len(files)} document(s): {[f.name for f in files]}")
    return files


def configure_llama_index():
    """Set global LlamaIndex settings."""
    Settings.embed_model = OpenAIEmbedding(
        model=EMBED_MODEL,
        api_key=OPENAI_API_KEY,
    )
    # We don't set an LLM here — ingestion doesn't need one
    Settings.llm = None


def load_and_chunk_documents():
    """Load documents from disk and split into chunks."""
    logger.info(f"Loading documents from '{DATA_DIR}'...")
    documents = SimpleDirectoryReader(
        input_dir=DATA_DIR,
        recursive=True,
        # Preserve filename in metadata for source citations
        filename_as_id=True,
    ).load_data()

    logger.info(f"Loaded {len(documents)} document pages/sections.")

    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        paragraph_separator="\n\n",
    )
    nodes = splitter.get_nodes_from_documents(documents, show_progress=True)
    logger.info(f"Created {len(nodes)} chunks (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    return nodes


def build_vector_index(nodes):
    """Embed chunks and store in ChromaDB."""
    logger.info("Connecting to ChromaDB...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Delete existing collection to allow clean re-ingestion
    try:
        chroma_client.delete_collection(CHROMA_COLLECTION)
        logger.info(f"Deleted existing collection '{CHROMA_COLLECTION}' for fresh ingest.")
    except Exception:
        pass

    chroma_collection = chroma_client.get_or_create_collection(CHROMA_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    logger.info("Generating embeddings and building index (this may take a few minutes)...")
    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        show_progress=True,
    )

    # Persist index metadata for fast reloading
    os.makedirs(STORAGE_DIR, exist_ok=True)
    index.storage_context.persist(persist_dir=STORAGE_DIR)
    logger.info(f"Index persisted to '{STORAGE_DIR}'.")

    return index


def main():
    if not OPENAI_API_KEY:
        raise EnvironmentError("OPENAI_API_KEY not set. Check your .env file.")

    validate_data_dir()
    configure_llama_index()
    nodes = load_and_chunk_documents()
    index = build_vector_index(nodes)

    logger.info("=" * 50)
    logger.info("Ingestion complete!")
    logger.info(f"  Documents processed : {len(list(Path(DATA_DIR).iterdir()))}")
    logger.info(f"  Total chunks stored : {len(nodes)}")
    logger.info(f"  Vector store        : {CHROMA_DIR}")
    logger.info("Run 'streamlit run app.py' to start the chatbot.")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
