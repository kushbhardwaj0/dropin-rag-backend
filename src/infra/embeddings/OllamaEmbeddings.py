import httpx
from typing import List
from concurrent.futures import ThreadPoolExecutor
from src.core.Embeddings import Embeddings


class OllamaEmbeddings(Embeddings):
    """
    Adapter class for generating vector embeddings using Ollama's local HTTP API.
    
    This class connects to a running local Ollama instance (typically on port 11434)
    and utilizes the configured embeddings model (e.g. `nomic-embed-text`) to
    vectorize query strings and document chunks.
    """

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "nomic-embed-text"):
        """
        Args:
            base_url: The base HTTP URL where Ollama is hosted.
            model: The name of the local model to use for embeddings (e.g., nomic-embed-text, llama3).
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = 30.0

    def embed_query(self, text: str) -> List[float]:
        """
        Generates a vector embedding for a single text query by sending a POST
        request to Ollama's `/api/embeddings` endpoint.

        Args:
            text: A single string query.

        Returns:
            A list of floating point values representing the query embedding vector.
        """
        url = f"{self.base_url}/api/embeddings"
        payload = {
            "model": self.model,
            "prompt": text
        }
        
        try:
            with httpx.Client() as client:
                response = client.post(url, json=payload, timeout=self.timeout)
                response.raise_for_status()
                data = response.json()
                
                if "embedding" not in data:
                    raise ValueError(
                        f"Expected 'embedding' key in Ollama API response, got: {data.keys()}"
                    )
                return data["embedding"]
                
        except httpx.ConnectError as e:
            raise RuntimeError(
                f"Could not connect to local Ollama server at {self.base_url}. "
                "Please make sure Ollama is running and active on your machine."
            ) from e
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Ollama server returned an HTTP error status: {e.response.status_code}. "
                f"Details: {e.response.text}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"An unexpected error occurred during Ollama embedding generation: {str(e)}"
            ) from e

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generates vector embeddings for a list of document text segments.
        Uses a ThreadPoolExecutor to request embeddings concurrently from Ollama,
        substantially reducing ingestion latency for multi-chunk documents.

        Args:
            texts: A list of strings representing the document chunks.

        Returns:
            A list of list of floating point values, where each sub-list is the
            embedding vector for the corresponding input string.
        """
        if not texts:
            return []

        # Dispatch embedding requests concurrently using a thread pool.
        # This prevents sequential network round-trips from blocking execution.
        with ThreadPoolExecutor(max_workers=8) as executor:
            # map preserves original order of the texts
            results = list(executor.map(self.embed_query, texts))
            
        return results
