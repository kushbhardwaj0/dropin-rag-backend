import pytest
from fastapi.testclient import TestClient
from src.main import app

@pytest.fixture
def client():
    """
    TestClient fixture that sets up a mock wrapper around our FastAPI app.
    """
    return TestClient(app)


def test_health_check_endpoint(client):
    """
    Verifies that GET /health queries successfully return status codes
    and config provider environment metadata.
    """
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "environment" in data
    assert data["environment"]["embeddings_provider"] == "ollama"


def test_query_documents_endpoint_success(client, mocker):
    """
    Verifies that POST /api/v1/query executes the RAG retrieval sequence:
    1. Embeds question using mock embeddings.
    2. Queries mock vector store for chunks.
    3. Prompts LLM using mock generator.
    4. Compiles citations and completion outputs into clean response formats.
    """
    # 1. Mock dependencies
    mock_embeddings = mocker.Mock()
    mock_embeddings.embed_query.return_value = [0.1, 0.2, 0.3]
    
    mock_vector_store = mocker.Mock()
    mock_vector_store.query_similarity.return_value = [
        {
            "text": "Antigravity is a codebase orchestrator built by Google DeepMind.",
            "score": 0.98,
            "metadata": {"filename": "specs.txt", "char_start": 0, "char_end": 64, "document_id": "doc_123"}
        }
    ]
    
    mock_generator = mocker.Mock()
    mock_generator.generate.return_value = "According to specs.txt, Antigravity was built by Google DeepMind."

    # 2. Swap state properties in active test client context
    app.state.embeddings = mock_embeddings
    app.state.vector_store = mock_vector_store
    app.state.generator = mock_generator

    # 3. Dispatch queries
    payload = {
        "question": "Who created Antigravity?",
        "top_k": 2,
        "system_prompt": "Answer precisely."
    }
    response = client.post("/api/v1/query", json=payload)

    # 4. Verify outputs
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert data["answer"] == "According to specs.txt, Antigravity was built by Google DeepMind."
    assert len(data["sources"]) == 1
    assert data["sources"][0]["text"] == "Antigravity is a codebase orchestrator built by Google DeepMind."
    assert data["sources"][0]["score"] == 0.98
    assert data["sources"][0]["metadata"]["filename"] == "specs.txt"

    # 5. Verify interfaces were called with correct parameters
    mock_embeddings.embed_query.assert_called_once_with("Who created Antigravity?")
    mock_vector_store.query_similarity.assert_called_once_with([0.1, 0.2, 0.3], top_k=2)
    
    # Assert generated prompt was built using source contexts correctly
    expected_prompt = (
        "Context information is provided below.\n"
        "---------------------\n"
        "[Source 1: specs.txt]\nAntigravity is a codebase orchestrator built by Google DeepMind.\n"
        "---------------------\n"
        "Given the context information and not prior knowledge, answer the query.\n"
        "Query: Who created Antigravity?\n"
        "Answer: "
    )
    mock_generator.generate.assert_called_once_with(expected_prompt, system_prompt="Answer precisely.")


def test_query_documents_endpoint_embedding_error(client, mocker):
    """
    Verifies that /api/v1/query raises a 500 error status if the query
    embedding model raises an error.
    """
    mock_embeddings = mocker.Mock()
    mock_embeddings.embed_query.side_effect = Exception("Ollama server down")
    
    app.state.embeddings = mock_embeddings

    payload = {"question": "Who created Antigravity?"}
    response = client.post("/api/v1/query", json=payload)

    assert response.status_code == 500
    assert "Query embedding generation failed" in response.json()["detail"]
