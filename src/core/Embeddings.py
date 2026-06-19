from abc import ABC, abstractmethod
from typing import List

class Embeddings(ABC):
    """
    Abstract Base Class (Interface) defining the contract for generating vector embeddings.
    Any custom provider (e.g. Ollama, OpenAI, HuggingFace SentenceTransformers)
    must implement these methods to support semantic queries in the RAG pipeline.
    """

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """
        Generates a vector embedding for a single text query.
        This is typically used during query similarity searches when the user
        asks a question.

        Args:
            text: A single string query (the user's question).

        Returns:
            A list of floating point values representing the query embedding vector.
        """
        pass

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generates vector embeddings for a list of document text segments.
        This is typically used during indexing/ingestion when a set of text chunks
        needs to be converted into vectors for storage.

        Args:
            texts: A list of strings representing the document chunks.

        Returns:
            A list of list of floating point values, where each sub-list is the
            embedding vector for the corresponding input string.
        """
        pass
