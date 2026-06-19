from abc import ABC, abstractmethod
from typing import List, Dict, Any

class VectorStore(ABC):
    """
    Abstract Base Class (Interface) defining the contract for a vector database.
    This component manages storing pre-computed vector embeddings along with their
    source text/metadata, and executing similarity searches.
    """

    @abstractmethod
    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> None:
        """
        Inserts a collection of document text chunks and their pre-computed
        embedding vectors into the database.

        Args:
            chunks: A list of dicts representing structured document chunks.
                    Each dict must contain:
                    - "text": (str) Snippet content of the chunk.
                    - "metadata": (Dict[str, Any]) Key-value pairs like:
                        - "document_id": (str) Parent document ID.
                        - "filename": (str) Name of the parent file.
                        - "chunk_index": (int) Sequence index.
                        - "char_start": (int) Starting char offset.
                        - "char_end": (int) Ending char offset.
            embeddings: A parallel list of vector embeddings representing each chunk.
                        Must satisfy len(embeddings) == len(chunks).
        """
        pass

    @abstractmethod
    def query_similarity(self, query_embedding: List[float], top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Queries the database for vector chunks closest to the search vector.

        Args:
            query_embedding: A list of floats representing the query vector.
            top_k: The number of closest matching documents to retrieve.

        Returns:
            A list of dictionary objects representing the matching chunks.
            Each dictionary MUST contain:
            - "text": (str) Snippet content of the matched chunk.
            - "metadata": (Dict[str, Any]) Original positional and source metadata.
            - "score": (float) Distance/similarity metric (e.g. Cosine Similarity).
        """
        pass
