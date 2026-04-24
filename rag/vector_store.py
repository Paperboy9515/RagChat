"""
╔══════════════════════════════════════════════════════════════╗
║  Vector Store — In-memory semantic search engine            ║
╠══════════════════════════════════════════════════════════════╣
║  📚 LEARN: A vector store is like a database, but instead   ║
║  of searching by keywords (SQL WHERE), it searches by       ║
║  meaning using cosine similarity between vectors.           ║
║                                                              ║
║  In production, you'd use Pinecone, Weaviate, or ChromaDB.  ║
║  We build our own with NumPy to understand the fundamentals. ║
╚══════════════════════════════════════════════════════════════╝
"""

import numpy as np

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Relevance threshold — below this, we consider the question
# unrelated to the document content
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RELEVANCE_THRESHOLD = 0.3


class VectorStore:
    """
    In-memory vector store with cosine similarity search.
    
    📚 LEARN: This is the "retrieval" part of RAG.
    When a user asks a question:
    1. We convert the question to a vector
    2. Compare it against all stored chunk vectors
    3. Return the most similar chunks as context
    """

    def __init__(self):
        self.chunks = []        # List of chunk dicts (text, page, chunk_index)
        self.embeddings = None  # NumPy array of shape (n_chunks, 384)

    def add_documents(self, chunks, embeddings):
        """
        Store document chunks and their embeddings.
        
        Args:
            chunks: List of chunk dicts from chunker
            embeddings: NumPy array of embeddings from embed_texts
        """
        self.chunks = chunks
        self.embeddings = embeddings

    def search(self, query_embedding, top_k=3):
        """
        Find the most relevant chunks for a query.
        
        Args:
            query_embedding: The query's embedding vector (shape: 384)
            top_k: Number of top results to return
        
        Returns:
            tuple: (results, is_relevant)
                - results: List of dicts with 'chunk', 'score' keys
                - is_relevant: Boolean — True if best score > threshold
        
        📚 LEARN: Cosine Similarity measures the angle between two vectors.
        
        Formula: cos(θ) = (A · B) / (||A|| × ||B||)
        
        - 1.0 = identical direction (same meaning)
        - 0.0 = perpendicular (unrelated)  
        - -1.0 = opposite (opposite meaning)
        
        For text embeddings, scores typically range from 0.0 to 0.8.
        A score > 0.3 usually indicates meaningful relevance.
        """
        if self.embeddings is None or len(self.chunks) == 0:
            return [], False

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # Compute cosine similarity between query and all chunks
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        
        # Normalize vectors (makes dot product = cosine similarity)
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        embeddings_norm = self.embeddings / np.linalg.norm(
            self.embeddings, axis=1, keepdims=True
        )

        # Dot product of normalized vectors = cosine similarity
        similarities = np.dot(embeddings_norm, query_norm)

        # Get top-k indices (sorted by highest similarity first)
        top_indices = np.argsort(similarities)[::-1][:top_k]

        # Build results with scores
        results = []
        for idx in top_indices:
            results.append({
                'chunk': self.chunks[idx],
                'score': float(similarities[idx])
            })

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # LAYER 1: Relevance threshold check
        # If the BEST match is below threshold, the question
        # is likely unrelated to the document
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        best_score = results[0]['score'] if results else 0.0
        is_relevant = best_score >= RELEVANCE_THRESHOLD

        return results, is_relevant

    def clear(self):
        """Remove all stored documents and embeddings."""
        self.chunks = []
        self.embeddings = None

    @property
    def document_count(self):
        """Number of chunks currently stored."""
        return len(self.chunks)
