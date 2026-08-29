"""
Embeddings Generator Module
Uses local sentence-transformers (all-MiniLM-L6-v2) to generate 384-dimensional dense vector embeddings.
Runs 100% locally on CPU/GPU without external API calls.
"""

from typing import List, Union
import numpy as np


class EmbeddingsManager:
    """Singleton manager for generating text embeddings using local SentenceTransformer."""

    _instance = None
    _model = None
    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION = 384

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EmbeddingsManager, cls).__new__(cls)
        return cls._instance

    def _ensure_model_loaded(self):
        """Lazy loader for SentenceTransformer model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                # Load the local model
                self._model = SentenceTransformer(self.MODEL_NAME)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load embedding model '{self.MODEL_NAME}'. Error: {str(e)}"
                )

    def generate_embeddings(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generates vector embeddings for a list of text chunks.

        Args:
            texts: List of text strings to embed.
            batch_size: Batch size for model inference.

        Returns:
            List of 384-dimensional float vector lists.
        """
        if not texts:
            return []

        self._ensure_model_loaded()

        try:
            # Generate embeddings
            raw_embeddings = self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            # Convert numpy ndarray to standard Python list of floats
            return raw_embeddings.tolist()
        except Exception as e:
            raise RuntimeError(f"Error during embedding generation: {str(e)}")

    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generates a vector embedding for a single search query string.

        Args:
            query: The user question or search string.

        Returns:
            384-dimensional float vector list.
        """
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty.")

        self._ensure_model_loaded()

        try:
            embedding = self._model.encode(
                query.strip(),
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            return embedding.tolist()
        except Exception as e:
            raise RuntimeError(f"Error generating query embedding: {str(e)}")

    @property
    def dimension(self) -> int:
        """Returns the embedding vector dimension (384)."""
        return self.EMBEDDING_DIMENSION


# Global convenient instance
embeddings_manager = EmbeddingsManager()
