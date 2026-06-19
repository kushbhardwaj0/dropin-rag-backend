import os
from typing import Optional
import yaml
from pydantic import BaseModel, Field

class AppConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    api_key: Optional[str] = None

class ChromaConfig(BaseModel):
    persist_directory: str = "./data/chroma"

class QdrantConfig(BaseModel):
    url: str = "http://localhost:6333"
    api_key: Optional[str] = None
    collection_name: str = "rag_documents"

class VectorStoreConfig(BaseModel):
    provider: str = "chroma"  # "chroma" | "qdrant"
    chroma: ChromaConfig = Field(default_factory=ChromaConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)

class OllamaEmbeddingsConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    model: str = "nomic-embed-text"

class OpenAIEmbeddingsConfig(BaseModel):
    api_key: Optional[str] = None
    model: str = "text-embedding-3-small"

class SentenceTransformersConfig(BaseModel):
    model_name: str = "all-MiniLM-L6-v2"

class EmbeddingsConfig(BaseModel):
    provider: str = "ollama"  # "ollama" | "openai" | "sentence-transformers"
    ollama: OllamaEmbeddingsConfig = Field(default_factory=OllamaEmbeddingsConfig)
    openai: OpenAIEmbeddingsConfig = Field(default_factory=OpenAIEmbeddingsConfig)
    sentence_transformers: SentenceTransformersConfig = Field(default_factory=SentenceTransformersConfig)

class OllamaGeneratorConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    model: str = "llama3"
    temperature: float = 0.0

class OpenAIGeneratorConfig(BaseModel):
    api_key: Optional[str] = None
    model: str = "gpt-4o-mini"
    temperature: float = 0.0

class AnthropicGeneratorConfig(BaseModel):
    api_key: Optional[str] = None
    model: str = "claude-3-5-sonnet-20240620"
    temperature: float = 0.0

class GeneratorConfig(BaseModel):
    provider: str = "ollama"  # "ollama" | "openai" | "anthropic"
    ollama: OllamaGeneratorConfig = Field(default_factory=OllamaGeneratorConfig)
    openai: OpenAIGeneratorConfig = Field(default_factory=OpenAIGeneratorConfig)
    anthropic: AnthropicGeneratorConfig = Field(default_factory=AnthropicGeneratorConfig)

class ChunkingConfig(BaseModel):
    chunk_size: int = 500
    chunk_overlap: int = 50
    strategy: str = "recursive"  # "recursive" | "character"

class Settings(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    generator: GeneratorConfig = Field(default_factory=GeneratorConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)

def load_config(config_path: str = "rag-config.yaml") -> Settings:
    """
    Loads configuration parameters from a YAML file and initializes
    a strongly-typed Pydantic Settings model. Applies environment variable
    overrides if they are defined on the host container or environment.
    """
    yaml_data = {}
    
    # 1. Attempt to read and parse the configuration file if it exists
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            try:
                yaml_data = yaml.safe_load(f) or {}
            except Exception as e:
                # Fallback gracefully, printing error. Pydantic will check validations.
                print(f"Warning: Failed to parse configuration file '{config_path}': {e}. Using defaults.")
    
    # 2. Instantiate settings using file contents or Pydantic field defaults
    settings = Settings(**yaml_data)

    # 3. Apply standard Environmental Overrides
    # App Settings overrides
    if os.getenv("RAG_API_KEY"):
        settings.app.api_key = os.getenv("RAG_API_KEY")
    if os.getenv("RAG_HOST"):
        settings.app.host = os.getenv("RAG_HOST")
    if os.getenv("RAG_PORT"):
        settings.app.port = int(os.getenv("RAG_PORT"))

    # Vector Database overrides
    if os.getenv("RAG_VECTOR_PROVIDER"):
        settings.vector_store.provider = os.getenv("RAG_VECTOR_PROVIDER")
    if os.getenv("QDRANT_URL"):
        settings.vector_store.qdrant.url = os.getenv("QDRANT_URL")
    if os.getenv("QDRANT_API_KEY"):
        settings.vector_store.qdrant.api_key = os.getenv("QDRANT_API_KEY")

    # Embeddings Provider overrides
    if os.getenv("RAG_EMBEDDING_PROVIDER"):
        settings.embeddings.provider = os.getenv("RAG_EMBEDDING_PROVIDER")
    
    # Shared API keys
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        if not settings.embeddings.openai.api_key:
            settings.embeddings.openai.api_key = openai_key
        if not settings.generator.openai.api_key:
            settings.generator.openai.api_key = openai_key
            
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key and not settings.generator.anthropic.api_key:
        settings.generator.anthropic.api_key = anthropic_key

    # Local AI Server URLs (Ollama)
    if os.getenv("OLLAMA_BASE_URL"):
        settings.embeddings.ollama.base_url = os.getenv("OLLAMA_BASE_URL")
        settings.generator.ollama.base_url = os.getenv("OLLAMA_BASE_URL")

    return settings
