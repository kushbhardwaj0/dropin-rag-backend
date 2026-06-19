from abc import ABC, abstractmethod
from typing import Optional

class Generator(ABC):
    """
    Abstract Base Class (Interface) defining the contract for Large Language Model (LLM) text generation.
    Any custom provider (e.g. Ollama, OpenAI, Anthropic) must implement this interface
    to handle conversational synthesis in the RAG retrieval pipeline.
    """

    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Synthesizes a response for the given user prompt.

        Args:
            prompt: The full context prompt containing the retrieved context text
                    and the user's question.
            system_prompt: An optional system message defining the constraints,
                           behavior guidelines, and context of the AI assistant.

        Returns:
            A string containing the generated text response.
        """
        pass
