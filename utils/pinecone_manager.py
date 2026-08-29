"""
Pinecone Manager Module
Handles connection, index lifecycle, batch upserts with rich metadata, and vector similarity search.
"""

import os
import time
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class PineconeConfigurationError(Exception):
    """Raised when Pinecone API key or index configuration is invalid or missing."""
    pass


class PineconeManager:
    """Manages interactions with Pinecone vector database."""

    def __init__(self, api_key: Optional[str] = None, index_name: Optional[str] = None):
        """
        Initialize Pinecone manager.

        Args:
            api_key: Pinecone API Key (defaults to PINECONE_API_KEY env var)
            index_name: Pinecone Index Name (defaults to PINECONE_INDEX_NAME env var)
        """
        self.api_key = api_key or os.getenv("PINECONE_API_KEY", "")
        self.index_name = index_name or os.getenv("PINECONE_INDEX_NAME", "study-assistant")
        self._pc = None
        self._index = None

    def _validate_credentials(self):
        """Validates that API key and index name are properly configured."""
        if not self.api_key or self.api_key.strip() in ("", "your_pinecone_api_key_here", "YOUR_API_KEY"):
            raise PineconeConfigurationError(
                "Pinecone API Key is missing or not set. "
                "Please configure 'PINECONE_API_KEY' in your .env file."
            )
        if not self.index_name or not self.index_name.strip():
            raise PineconeConfigurationError(
                "Pinecone Index Name is missing. "
                "Please configure 'PINECONE_INDEX_NAME' in your .env file."
            )

    def _get_client(self):
        """Initializes and returns the Pinecone client."""
        self._validate_credentials()
        if self._pc is None:
            try:
                from pinecone import Pinecone
                self._pc = Pinecone(api_key=self.api_key.strip())
            except Exception as e:
                raise PineconeConfigurationError(f"Failed to connect to Pinecone: {str(e)}")
        return self._pc

    def ensure_index_exists(self, dimension: int = 384, metric: str = "cosine") -> bool:
        """
        Ensures that the Pinecone index exists. If not, attempts to create a serverless index.

        Args:
            dimension: Vector dimension (384 for all-MiniLM-L6-v2)
            metric: Distance metric ('cosine', 'dotproduct', or 'euclidean')

        Returns:
            True if index is ready.
        """
        pc = self._get_client()
        try:
            from pinecone import ServerlessSpec
            existing_indexes = pc.list_indexes()
            existing_names = [idx.name for idx in existing_indexes]

            if self.index_name not in existing_names:
                print(f"[Pinecone] Index '{self.index_name}' not found. Creating serverless index...")
                pc.create_index(
                    name=self.index_name,
                    dimension=dimension,
                    metric=metric,
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                )
                # Wait until index is ready
                while not pc.describe_index(self.index_name).status['ready']:
                    time.sleep(1)
                print(f"[Pinecone] Index '{self.index_name}' created successfully.")
            return True
        except Exception as e:
            raise RuntimeError(f"Error initializing Pinecone index '{self.index_name}': {str(e)}")

    def get_index(self):
        """Gets or initializes the Pinecone Index handle."""
        if self._index is None:
            self.ensure_index_exists()
            pc = self._get_client()
            self._index = pc.Index(self.index_name)
        return self._index

    def check_connection(self) -> Dict[str, Any]:
        """
        Tests connection to Pinecone and returns health status.

        Returns:
            Dictionary with status, message, and stats if connected.
        """
        try:
            self._validate_credentials()
            pc = self._get_client()
            indexes = [idx.name for idx in pc.list_indexes()]
            index_exists = self.index_name in indexes
            stats = {}
            if index_exists:
                idx = pc.Index(self.index_name)
                stats = idx.describe_index_stats()
                # Convert stats to dict if needed
                if hasattr(stats, 'to_dict'):
                    stats = stats.to_dict()

            return {
                "connected": True,
                "index_name": self.index_name,
                "index_exists": index_exists,
                "stats": stats,
                "message": "Connected to Pinecone successfully."
            }
        except PineconeConfigurationError as pce:
            return {
                "connected": False,
                "error_type": "ConfigurationError",
                "message": str(pce)
            }
        except Exception as e:
            return {
                "connected": False,
                "error_type": "ConnectionError",
                "message": f"Pinecone connection failed: {str(e)}"
            }

    def upsert_document_chunks(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: List[List[float]],
        batch_size: int = 50
    ) -> int:
        """
        Upserts document chunks and their embeddings into Pinecone in batches.

        Args:
            chunks: List of chunk objects containing 'id' and 'metadata'.
            embeddings: Corresponding list of vector embeddings.
            batch_size: Batch size for upserting.

        Returns:
            Total number of vectors upserted.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks count must match embeddings count.")

        if not chunks:
            return 0

        index = self.get_index()
        vectors_to_upsert = []

        for chunk, emb in zip(chunks, embeddings):
            vector_item = {
                "id": chunk["id"],
                "values": emb,
                "metadata": {
                    "document_name": str(chunk["metadata"].get("document_name", "")),
                    "page_number": int(chunk["metadata"].get("page_number", 1)),
                    "chunk_index": int(chunk["metadata"].get("chunk_index", 1)),
                    "total_pages": int(chunk["metadata"].get("total_pages", 1)),
                    "text": str(chunk["metadata"].get("text", ""))[:1000]  # Store text in metadata
                }
            }
            vectors_to_upsert.append(vector_item)

        # Batch upsert
        total_upserted = 0
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            index.upsert(vectors=batch)
            total_upserted += len(batch)

        return total_upserted

    def query_similar_chunks(
        self,
        query_vector: List[float],
        top_k: int = 5,
        min_score: float = 0.20
    ) -> List[Dict[str, Any]]:
        """
        Searches Pinecone for chunks semantically similar to the query vector.

        Args:
            query_vector: 384-dimensional query vector.
            top_k: Number of nearest neighbors to retrieve.
            min_score: Minimum cosine similarity score threshold (0.0 to 1.0).

        Returns:
            List of matching chunk dictionaries sorted by relevance score.
        """
        index = self.get_index()

        try:
            response = index.query(
                vector=query_vector,
                top_k=top_k,
                include_metadata=True
            )
        except Exception as e:
            raise RuntimeError(f"Pinecone query failed: {str(e)}")

        results = []
        matches = response.get("matches", []) if isinstance(response, dict) else getattr(response, "matches", [])

        for match in matches:
            score = float(match.get("score", 0.0) if isinstance(match, dict) else getattr(match, "score", 0.0))
            if score < min_score:
                continue

            metadata = match.get("metadata", {}) if isinstance(match, dict) else getattr(match, "metadata", {})
            match_id = match.get("id", "") if isinstance(match, dict) else getattr(match, "id", "")

            results.append({
                "id": match_id,
                "score": round(score, 4),
                "document_name": metadata.get("document_name", "Unknown Document"),
                "page_number": int(metadata.get("page_number", 1)),
                "chunk_index": int(metadata.get("chunk_index", 1)),
                "text": metadata.get("text", "")
            })

        return results

    def delete_document(self, document_name: str) -> bool:
        """
        Deletes all vectors associated with a specific document name.

        Args:
            document_name: Name of the document to delete.

        Returns:
            True if deletion was successful.
        """
        try:
            index = self.get_index()
            # Delete by metadata filter
            index.delete(filter={"document_name": {"$eq": document_name}})
            return True
        except Exception as e:
            print(f"[Pinecone] Error deleting document vectors for '{document_name}': {e}")
            return False

    def clear_index(self) -> bool:
        """Deletes all vectors in the index."""
        try:
            index = self.get_index()
            index.delete(delete_all=True)
            return True
        except Exception as e:
            print(f"[Pinecone] Error clearing index: {e}")
            return False


# Global convenient instance
pinecone_manager = PineconeManager()
