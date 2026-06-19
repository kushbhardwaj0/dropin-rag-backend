from src.infra.chunkers.RecursiveChunker import RecursiveChunker

def test_recursive_chunker_single_chunk():
    """
    Verifies that a short text fitting within chunk_size is returned as a single chunk
    with correct metadata coordinates.
    """
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
    text = "Hello, world! This is a simple test text that should not be split."
    doc_id = "doc_123"
    filename = "test.txt"

    chunks = chunker.chunk_text(text, doc_id, filename)

    assert len(chunks) == 1
    assert chunks[0]["text"] == text
    assert chunks[0]["metadata"]["document_id"] == doc_id
    assert chunks[0]["metadata"]["filename"] == filename
    assert chunks[0]["metadata"]["chunk_index"] == 0
    assert chunks[0]["metadata"]["char_start"] == 0
    assert chunks[0]["metadata"]["char_end"] == len(text)


def test_recursive_chunker_paragraph_splitting():
    """
    Verifies that the chunker splits along paragraph separators (\n\n) first
    when text exceeds chunk_size.
    """
    chunker = RecursiveChunker(chunk_size=30, chunk_overlap=0)
    text = "Paragraph one.\n\nParagraph two here.\n\nParagraph three."
    doc_id = "doc_456"
    filename = "paragraphs.txt"

    chunks = chunker.chunk_text(text, doc_id, filename)

    # Should split into three distinct paragraph chunks
    assert len(chunks) == 3
    assert chunks[0]["text"] == "Paragraph one."
    assert chunks[1]["text"] == "Paragraph two here."
    assert chunks[2]["text"] == "Paragraph three."

    # Validate offsets map perfectly back to the original text
    for i, c in enumerate(chunks):
        start = c["metadata"]["char_start"]
        end = c["metadata"]["char_end"]
        # Extract original slice using coordinates
        original_slice = text[start:end]
        assert original_slice == c["text"]
        assert c["metadata"]["chunk_index"] == i


def test_recursive_chunker_overlap_preservation():
    """
    Verifies that when split boundary overflows, the overlapping trailing content
    is prepended to the subsequent chunk.
    """
    chunker = RecursiveChunker(chunk_size=40, chunk_overlap=15)
    # The chunker will split at spaces or words.
    text = "This is a long sentence that will be split across multiple chunks."
    
    chunks = chunker.chunk_text(text, "doc_789", "overlap.txt")

    assert len(chunks) > 1
    
    # Check that subsequent chunks contain some trailing content of previous ones
    for i in range(1, len(chunks)):
        prev_chunk_text = chunks[i-1]["text"]
        current_chunk_text = chunks[i]["text"]
        
        # Verify there is a shared sub-string between the trailing part of previous
        # and leading part of current due to overlap window
        found_overlap = False
        for length in range(5, 16):
            suffix = prev_chunk_text[-length:]
            if current_chunk_text.startswith(suffix):
                found_overlap = True
                break
        assert found_overlap, f"No overlap found between chunk {i-1} and {i}!"


def test_recursive_chunker_coordinate_slices():
    """
    Performs rigorous checks on long text to assert that for every chunk generated,
    original_text[char_start:char_end] matches chunk_text exactly.
    """
    chunker = RecursiveChunker(chunk_size=60, chunk_overlap=20)
    text = (
        "Software testing is an investigation conducted to provide stakeholders "
        "with information about the quality of the software product or service "
        "under test. Testing can also provide an objective, independent view of "
        "the software to allow the business to appreciate and understand the risks "
        "of software implementation."
    )
    
    chunks = chunker.chunk_text(text, "doc_999", "quality.txt")

    assert len(chunks) > 2
    for chunk in chunks:
        start = chunk["metadata"]["char_start"]
        end = chunk["metadata"]["char_end"]
        
        # Slice original text using metadata boundaries
        sliced_text = text[start:end]
        
        assert sliced_text == chunk["text"], (
            f"Coordinate mismatch! Slice at [{start}:{end}] is '{repr(sliced_text)}', "
            f"but chunk text is '{repr(chunk['text'])}'"
        )
