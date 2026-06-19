import pytest
import httpx
from src.infra.embeddings.OllamaEmbeddings import OllamaEmbeddings
from src.infra.generators.OllamaGenerator import OllamaGenerator

def test_ollama_embeddings_query_success(mocker):
    """
    Asserts OllamaEmbeddings.embed_query correctly formats requests and returns
    embeddings on successful API response.
    """
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
    
    mock_post = mocker.patch("httpx.Client.post", return_value=mock_response)

    embedder = OllamaEmbeddings(base_url="http://localhost:11434", model="nomic-embed-text")
    result = embedder.embed_query("test query")

    assert result == [0.1, 0.2, 0.3]
    mock_post.assert_called_once_with(
        "http://localhost:11434/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": "test query"},
        timeout=30.0
    )


def test_ollama_embeddings_documents_success(mocker):
    """
    Asserts OllamaEmbeddings.embed_documents concurrently batches queries
    and maintains ordering.
    """
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"embedding": [0.5, 0.6]}
    
    mock_post = mocker.patch("httpx.Client.post", return_value=mock_response)

    embedder = OllamaEmbeddings()
    result = embedder.embed_documents(["doc1", "doc2"])

    assert result == [[0.5, 0.6], [0.5, 0.6]]
    assert mock_post.call_count == 2


def test_ollama_embeddings_connection_refused(mocker):
    """
    Asserts OllamaEmbeddings correctly handles network offline connection states.
    """
    mocker.patch("httpx.Client.post", side_effect=httpx.ConnectError("Connection refused"))

    embedder = OllamaEmbeddings()
    with pytest.raises(RuntimeError) as exc_info:
        embedder.embed_query("test")
        
    assert "Could not connect to local Ollama server" in str(exc_info.value)


def test_ollama_embeddings_http_500_error(mocker):
    """
    Asserts OllamaEmbeddings raises a RuntimeError containing status detail
    if server returns an error.
    """
    req = httpx.Request("POST", "http://localhost:11434/api/embeddings")
    response = httpx.Response(status_code=500, request=req, text="Ollama Model Crashed")
    mocker.patch("httpx.Client.post", return_value=response)

    embedder = OllamaEmbeddings()
    with pytest.raises(RuntimeError) as exc_info:
        embedder.embed_query("test")
        
    assert "Ollama server returned an HTTP error status: 500" in str(exc_info.value)
    assert "Ollama Model Crashed" in str(exc_info.value)


def test_ollama_generator_success(mocker):
    """
    Asserts OllamaGenerator parses response fields and transmits temperature,
    system, and user prompt payloads correctly.
    """
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "message": {
            "role": "assistant",
            "content": "The generated answer"
        }
    }
    
    mock_post = mocker.patch("httpx.Client.post", return_value=mock_response)

    generator = OllamaGenerator(base_url="http://localhost:11434", model="llama3", temperature=0.0)
    result = generator.generate("User query context", system_prompt="System instructions")

    assert result == "The generated answer"
    mock_post.assert_called_once_with(
        "http://localhost:11434/api/chat",
        json={
            "model": "llama3",
            "messages": [
                {"role": "system", "content": "System instructions"},
                {"role": "user", "content": "User query context"}
            ],
            "stream": False,
            "options": {"temperature": 0.0}
        },
        timeout=60.0
    )


def test_ollama_generator_connection_refused(mocker):
    """
    Asserts OllamaGenerator raises error on client disconnection.
    """
    mocker.patch("httpx.Client.post", side_effect=httpx.ConnectError("Connection refused"))

    generator = OllamaGenerator()
    with pytest.raises(RuntimeError) as exc_info:
        generator.generate("test")
        
    assert "Could not connect to local Ollama server" in str(exc_info.value)
