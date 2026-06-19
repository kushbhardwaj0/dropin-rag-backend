from typing import List, Dict, Any
from src.core.Chunker import Chunker


class RecursiveChunker(Chunker):
    """
    A recursive character text splitter that attempts to split text using a
    hierarchy of increasingly fine-grained separators to keep semantically
    related text together within each chunk.

    Splitting Strategy (in order of preference):
        1. Paragraphs  (\\n\\n)  — Keeps full paragraphs intact.
        2. Lines       (\\n)    — Falls back to line-level splits.
        3. Words       (" ")   — Falls back to word boundaries.
        4. Characters  ("")    — Hard character-level split as last resort.

    Each chunk includes a configurable character overlap with the previous chunk
    so that context is not lost at splitting boundaries.
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Args:
            chunk_size: Maximum number of characters allowed in a single chunk.
            chunk_overlap: Number of trailing characters from the previous chunk
                           to prepend to the next chunk for context continuity.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be less than "
                f"chunk_size ({chunk_size})."
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Ordered from coarsest to finest granularity
        self.separators = ["\n\n", "\n", " ", ""]

    # ------------------------------------------------------------------
    # Core recursive algorithm
    # ------------------------------------------------------------------

    def _split_text_recursive(self, text: str, separators: List[str]) -> List[str]:
        """
        Recursively splits *text* into segments that are each at most
        *chunk_size* characters long.

        Algorithm:
            1. If the text already fits, return it as-is.
            2. Pick the current (coarsest) separator and split the text.
            3. Walk through the resulting fragments, accumulating them into a
               buffer until adding the next fragment would exceed chunk_size.
            4. When the buffer is full, flush it as a finished chunk and start
               a new buffer — carrying forward an overlap window from the tail
               of the previous buffer.
            5. If any individual fragment is still longer than chunk_size,
               recurse with the next finer separator.
        """
        # Base case — text already fits within one chunk
        if len(text) <= self.chunk_size:
            return [text]

        # Base case — no separators remaining; hard-split by character count
        if not separators:
            chunks: List[str] = []
            step = self.chunk_size - self.chunk_overlap
            for i in range(0, len(text), step):
                chunks.append(text[i : i + self.chunk_size])
            return chunks

        separator = separators[0]
        remaining_separators = separators[1:]

        # Split on the current separator
        if separator == "":
            fragments = list(text)
        else:
            fragments = text.split(separator)

        # ------------------------------------------------------------------
        # Accumulate fragments into chunks respecting chunk_size
        # ------------------------------------------------------------------
        final_chunks: List[str] = []
        current_buffer: List[str] = []  # fragments collected so far
        current_length = 0              # character count of current_buffer joined

        for fragment in fragments:
            # Length the buffer would reach if we appended this fragment
            sep_len = len(separator) if current_buffer else 0
            projected_length = current_length + sep_len + len(fragment)

            # --- Fragment itself exceeds chunk_size → recurse deeper ----------
            if len(fragment) > self.chunk_size:
                # Flush whatever we have accumulated so far
                if current_buffer:
                    final_chunks.append(separator.join(current_buffer))
                    current_buffer = []
                    current_length = 0

                # Recursively split the oversized fragment with finer separators
                sub_chunks = self._split_text_recursive(fragment, remaining_separators)
                final_chunks.extend(sub_chunks)
                continue

            # --- Adding fragment would exceed chunk_size → flush buffer -------
            if projected_length > self.chunk_size:
                if current_buffer:
                    final_chunks.append(separator.join(current_buffer))

                # Build overlap window from the tail of the flushed buffer
                overlap_parts: List[str] = []
                overlap_len = 0
                for elem in reversed(current_buffer):
                    candidate = overlap_len + len(elem) + (
                        len(separator) if overlap_parts else 0
                    )
                    if candidate <= self.chunk_overlap:
                        overlap_parts.insert(0, elem)
                        overlap_len = candidate
                    else:
                        break

                # Start new buffer: overlap context + current fragment
                current_buffer = overlap_parts + [fragment]
                current_length = (
                    sum(len(p) for p in current_buffer)
                    + len(separator) * (len(current_buffer) - 1)
                )
            else:
                # --- Fragment fits → append to buffer -------------------------
                current_buffer.append(fragment)
                current_length = projected_length

        # Flush remaining buffer
        if current_buffer:
            final_chunks.append(separator.join(current_buffer))

        return final_chunks

    # ------------------------------------------------------------------
    # Public interface (fulfils the Chunker contract)
    # ------------------------------------------------------------------

    def chunk_text(
        self, text: str, document_id: str, filename: str
    ) -> List[Dict[str, Any]]:
        """
        Splits *text* into overlapping chunks and attaches positional metadata
        so downstream services can build source citations.
        """
        raw_chunks = self._split_text_recursive(text, self.separators)

        processed: List[Dict[str, Any]] = []
        search_start = 0  # sliding pointer to track position in original text

        for idx, chunk_text in enumerate(raw_chunks):
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue

            # Locate the chunk inside the original text for citation coordinates
            char_start = text.find(chunk_text, max(0, search_start - self.chunk_overlap))
            if char_start == -1:
                # Fallback: search from beginning (overlap may have shifted)
                char_start = text.find(chunk_text)

            char_end = char_start + len(chunk_text) if char_start != -1 else -1
            search_start = char_end if char_end != -1 else search_start

            processed.append({
                "text": chunk_text,
                "metadata": {
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": idx,
                    "char_start": char_start,
                    "char_end": char_end,
                },
            })

        return processed
