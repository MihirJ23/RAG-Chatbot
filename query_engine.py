"""
query_engine.py
---------------
Builds and returns the query engine used by both app.py and evaluate.py.
Supports hybrid retrieval (vector + BM25) and pure vector retrieval.

Importing this module will load the persisted index from disk.
Make sure you have run ingest.py at least once before importing.
"""

import logging
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
import chromadb

from config import (
    OPENAI_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE,
    EMBED_MODEL,
    SIMILARITY_TOP_K,
    USE_HYBRID_SEARCH,
    CHROMA_DIR,
    CHROMA_COLLECTION,
    STORAGE_DIR,
)

logger = logging.getLogger(__name__)


def _configure_settings():
    """Initialize LlamaIndex global settings."""
    Settings.llm = OpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        api_key=OPENAI_API_KEY,
        system_prompt=(
            "You are a helpful assistant that answers questions based strictly on the "
            "provided document context. If the context does not contain enough information "
            "to answer the question, say so clearly. Always be concise and factual."
        ),
    )
    Settings.embed_model = OpenAIEmbedding(model=EMBED_MODEL, api_key=OPENAI_API_KEY)


def _load_index():
    """Load the persisted vector index from disk."""
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    chroma_collection = chroma_client.get_or_create_collection(CHROMA_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        persist_dir=STORAGE_DIR,
    )
    index = load_index_from_storage(storage_context)
    logger.info("Index loaded successfully.")
    return index


def _build_hybrid_retriever(index):
    """
    Combine dense vector retrieval with BM25 sparse retrieval using
    reciprocal rank fusion. Better than pure vector search for queries
    that include specific keywords, names, or numbers.
    """
    try:
        from llama_index.retrievers.bm25 import BM25Retriever
        from llama_index.core.retrievers import QueryFusionRetriever

        vector_retriever = VectorIndexRetriever(index=index, similarity_top_k=SIMILARITY_TOP_K)
        bm25_retriever = BM25Retriever.from_defaults(
            index=index,
            similarity_top_k=SIMILARITY_TOP_K,
        )
        hybrid_retriever = QueryFusionRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            similarity_top_k=SIMILARITY_TOP_K,
            num_queries=1,          # No query expansion — keeps latency low
            mode="reciprocal_rerank",
            use_async=False,
        )
        logger.info("Using hybrid retriever (vector + BM25).")
        return hybrid_retriever

    except ImportError:
        logger.warning(
            "llama-index-retrievers-bm25 not installed. Falling back to vector-only retrieval. "
            "Install with: pip install llama-index-retrievers-bm25"
        )
        return VectorIndexRetriever(index=index, similarity_top_k=SIMILARITY_TOP_K)


def build_query_engine():
    """
    Build and return the full query engine.
    This is the main function called by app.py and evaluate.py.
    """
    if not OPENAI_API_KEY:
        raise EnvironmentError("OPENAI_API_KEY not set. Check your .env file.")

    _configure_settings()
    index = _load_index()

    # Select retriever
    if USE_HYBRID_SEARCH:
        retriever = _build_hybrid_retriever(index)
    else:
        retriever = VectorIndexRetriever(index=index, similarity_top_k=SIMILARITY_TOP_K)
        logger.info("Using vector-only retriever.")

    # Post-processor: filter out low-similarity chunks to reduce noise
    # Only applied for vector retriever (hybrid handles its own scoring)
    node_postprocessors = []
    if not USE_HYBRID_SEARCH:
        node_postprocessors.append(SimilarityPostprocessor(similarity_cutoff=0.3))

    # Response synthesizer: "compact" mode fits more context into fewer LLM calls
    synthesizer = get_response_synthesizer(
        response_mode="compact",
        verbose=False,
    )

    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=synthesizer,
        node_postprocessors=node_postprocessors,
    )

    return query_engine


# Module-level singleton — loaded once when imported
_engine = None


def get_engine():
    """Return a cached query engine instance."""
    global _engine
    if _engine is None:
        _engine = build_query_engine()
    return _engine
