"""
config.py
---------
Centralized configuration for the U.S. Constitution RAG pipeline.
Edit these values to tune retrieval performance.

Document corpus: U.S. Constitution + all 27 Amendments (public domain, National Archives)
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# --- LLM Settings ---
LLM_MODEL = "gpt-4o"
LLM_TEMPERATURE = 0.1       # Low temperature for factual, grounded answers

# --- Embedding Settings ---
EMBED_MODEL = "text-embedding-3-small"  # Fast and cheap; upgrade to text-embedding-3-large for better quality

# --- Chunking Settings ---
CHUNK_SIZE = 512            # Tokens per chunk. Smaller = more precise retrieval. Larger = more context.
CHUNK_OVERLAP = 50          # Token overlap between chunks to preserve context at boundaries.

# --- Retrieval Settings ---
SIMILARITY_TOP_K = 5        # Number of chunks to retrieve per query
USE_HYBRID_SEARCH = True    # Toggle hybrid (vector + BM25) vs pure vector retrieval
HYBRID_ALPHA = 0.5          # Balance between vector (1.0) and BM25 (0.0) in hybrid mode

# --- Paths ---
DATA_DIR = "./data"
CHROMA_DIR = "./chroma_db"
STORAGE_DIR = "./storage"
CHROMA_COLLECTION = "documents"

# --- Evaluation ---
EVAL_DATASET_PATH = "./eval_dataset.json"   # 20 real Q&A pairs covering the Constitution and all Amendments
