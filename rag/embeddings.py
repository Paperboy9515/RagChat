"""
╔══════════════════════════════════════════════════════════════╗
║  Embeddings — Convert text to vectors using local model     ║
╠══════════════════════════════════════════════════════════════╣
║  📚 LEARN: Embeddings convert text into numerical vectors   ║
║  (arrays of numbers). Similar meanings → similar vectors.   ║
║  "dog" and "puppy" will have vectors close together,        ║
║  while "dog" and "spacecraft" will be far apart.            ║
║                                                              ║
║  We use all-MiniLM-L6-v2 which runs 100% locally on CPU.   ║
║  No API key needed! It produces 384-dimensional vectors.    ║
╚══════════════════════════════════════════════════════════════╝
"""

import streamlit as st
from sentence_transformers import SentenceTransformer

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 📚 LEARN: @st.cache_resource makes Streamlit load the model
# only ONCE and reuse it across all requests. Without this,
# the ~80MB model would reload on every interaction!
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODEL_NAME = 'all-MiniLM-L6-v2'


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    """
    Load the sentence-transformers model (downloads on first run).
    
    📚 LEARN: all-MiniLM-L6-v2 is a lightweight, fast model that
    produces high-quality 384-dim embeddings. It's the go-to choice
    for semantic search because:
    - Small size (~80MB)
    - Fast inference (even on CPU)
    - Great quality for its size
    """
    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts):
    """
    Convert a list of text strings into embedding vectors.
    
    Args:
        texts: List of strings to embed
    
    Returns:
        numpy.ndarray: Shape (n_texts, 384) — one vector per text
    
    📚 LEARN: The model processes all texts in a batch, which is
    much faster than embedding them one-by-one. This matters when
    you have hundreds of chunks from a large PDF.
    """
    model = load_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings


def embed_query(query):
    """
    Convert a single query string into an embedding vector.
    
    Args:
        query: The user's question
    
    Returns:
        numpy.ndarray: Shape (384,) — the query vector
    """
    model = load_embedding_model()
    return model.encode(query)
