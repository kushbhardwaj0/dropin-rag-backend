from abc import ABC, abstractmethod
from typing import List, Dict, Any

class Chunker(ABC):
    """
    Abstract Base Class (Interface) defining the contract for document text chunking.
    Any custom splitter or chunking strategy implementation must inherit from this
    class and implement the abstract `chunk_text` method.
    """
    
    @abstractmethod
    def chunk_text(self, text: str, document_id: str, filename: str) -> List[Dict[str, Any]]:
        """
        Splits a single raw text string into a list of structured text chunks
        with metadata fields for indexing and citation trace queries.
        
        Args:
            text: The full raw text content extracted from the document source.
            document_id: A unique identifier representing the source document.
            filename: The name of the parsed file (used for human-readable references).
            
        Returns:
            A list of dictionary objects representing individual chunks.
            Each dictionary MUST contain:
            - "text": (str) The specific text snippet content of the chunk.
            - "metadata": (Dict[str, Any]) Key-value pairs containing chunk positions:
                - "document_id": (str) Parent document reference.
                - "filename": (str) Parent file reference.
                - "chunk_index": (int) Sequence index of the chunk (0-indexed).
                - "char_start": (int) Start character index in the raw text stream.
                - "char_end": (int) End character index in the raw text stream.
        """
        pass
