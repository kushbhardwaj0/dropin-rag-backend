import os
from src.config import load_config, Settings

def test_load_config_defaults(tmp_path):
    """
    Verifies that when a configuration file does not exist, load_config
    falls back cleanly to standard Pydantic defaults.
    """
    non_existent_file = str(tmp_path / "non_existent_config.yaml")
    settings = load_config(non_existent_file)

    assert isinstance(settings, Settings)
    assert settings.app.host == "0.0.0.0"
    assert settings.app.port == 8000
    assert settings.app.api_key is None
    assert settings.vector_store.provider == "chroma"
    assert settings.embeddings.provider == "ollama"
    assert settings.embeddings.ollama.model == "nomic-embed-text"
    assert settings.generator.provider == "ollama"
    assert settings.generator.ollama.model == "llama3"


def test_load_config_from_yaml(tmp_path):
    """
    Verifies that load_config successfully parses custom configuration fields
    defined in a local YAML file.
    """
    custom_yaml = """
app:
  host: "127.0.0.1"
  port: 9090
  api_key: "yaml_secret_key"

vector_store:
  provider: "qdrant"
  qdrant:
    url: "http://qdrant-server:6333"
    collection_name: "custom_docs"

embeddings:
  provider: "openai"
  openai:
    model: "text-embedding-3-large"

generator:
  provider: "anthropic"
  anthropic:
    model: "claude-3-opus"
    temperature: 0.2
"""
    config_file = tmp_path / "custom_config.yaml"
    config_file.write_text(custom_yaml)

    settings = load_config(str(config_file))

    assert settings.app.host == "127.0.0.1"
    assert settings.app.port == 9090
    assert settings.app.api_key == "yaml_secret_key"
    assert settings.vector_store.provider == "qdrant"
    assert settings.vector_store.qdrant.url == "http://qdrant-server:6333"
    assert settings.vector_store.qdrant.collection_name == "custom_docs"
    assert settings.embeddings.provider == "openai"
    assert settings.embeddings.openai.model == "text-embedding-3-large"
    assert settings.generator.provider == "anthropic"
    assert settings.generator.anthropic.model == "claude-3-opus"
    assert settings.generator.anthropic.temperature == 0.2


def test_config_environment_overrides(tmp_path):
    """
    Verifies that environment variables successfully override both default
    and file-loaded configuration settings.
    """
    custom_yaml = """
app:
  host: "127.0.0.1"
  port: 9090
  api_key: "old_key"
"""
    config_file = tmp_path / "test_overrides.yaml"
    config_file.write_text(custom_yaml)

    # Set overriding environment variables
    os.environ["RAG_HOST"] = "10.0.0.5"
    os.environ["RAG_PORT"] = "9999"
    os.environ["RAG_API_KEY"] = "env_override_key"
    os.environ["RAG_VECTOR_PROVIDER"] = "qdrant"
    os.environ["QDRANT_URL"] = "http://env-qdrant:6333"
    os.environ["RAG_EMBEDDING_PROVIDER"] = "openai"
    os.environ["OLLAMA_BASE_URL"] = "http://env-ollama:11434"

    try:
        settings = load_config(str(config_file))

        # Check overrides applied correctly
        assert settings.app.host == "10.0.0.5"
        assert settings.app.port == 9999
        assert settings.app.api_key == "env_override_key"
        assert settings.vector_store.provider == "qdrant"
        assert settings.vector_store.qdrant.url == "http://env-qdrant:6333"
        assert settings.embeddings.provider == "openai"
        assert settings.embeddings.ollama.base_url == "http://env-ollama:11434"
        assert settings.generator.ollama.base_url == "http://env-ollama:11434"

    finally:
        # Clean up environment variables to avoid leaking to other tests
        for var in [
            "RAG_HOST", "RAG_PORT", "RAG_API_KEY",
            "RAG_VECTOR_PROVIDER", "QDRANT_URL",
            "RAG_EMBEDDING_PROVIDER", "OLLAMA_BASE_URL"
        ]:
            if var in os.environ:
                del os.environ[var]
