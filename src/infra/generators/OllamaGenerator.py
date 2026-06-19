import httpx
from typing import Optional, Dict, List
from src.core.Generator import Generator


class OllamaGenerator(Generator):
    """
    Adapter class for generating text completions using Ollama's local HTTP API.
    
    This class connects to a running local Ollama instance (typically on port 11434)
    and dispatches chat formatting payloads to models like `llama3` to synthesize
    responses.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3",
        temperature: float = 0.0,
    ):
        """
        Args:
            base_url: The base HTTP URL where Ollama is hosted.
            model: The name of the local model to use for generation (e.g. llama3, mistral).
            temperature: Sampling temperature. 0.0 gives deterministic outputs, which is
                         ideal for retrieval-grounded generation (RAG) tasks to reduce hallucination.
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = 60.0  # Generation can take time, especially on consumer machines

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Synthesizes a response for the given user prompt using Ollama's `/api/chat` API.

        Args:
            prompt: The full context prompt containing the retrieved context text
                    and the user's question.
            system_prompt: An optional system message defining rules and constraints
                           for the assistant's persona.

        Returns:
            A string containing the generated text response.
        """
        url = f"{self.base_url}/api/chat"
        
        # Build the chat messages context block
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,  # Disable streaming for clean synchronous RAG orchestration
            "options": {
                "temperature": self.temperature
            }
        }

        try:
            with httpx.Client() as client:
                response = client.post(url, json=payload, timeout=self.timeout)
                response.raise_for_status()
                data = response.json()
                
                if "message" not in data or "content" not in data["message"]:
                    raise ValueError(
                        f"Expected 'message.content' hierarchy in Ollama response, got: {data}"
                    )
                return data["message"]["content"]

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
                f"An unexpected error occurred during Ollama generation: {str(e)}"
            ) from e
