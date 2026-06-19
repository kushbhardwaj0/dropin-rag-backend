import os
import uuid
import io
from typing import Optional, List
from fastapi import FastAPI, Header, HTTPException, UploadFile, File, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from pydantic import BaseModel, Field

from src.config import load_config
from src.infra.chunkers.RecursiveChunker import RecursiveChunker
from src.infra.embeddings.OllamaEmbeddings import OllamaEmbeddings
from src.infra.generators.OllamaGenerator import OllamaGenerator
from src.infra.vector_stores.ChromaStore import ChromaStore

# 1. Load configuration settings from yaml/environment
settings = load_config()

# 2. Initialize FastAPI main application
app = FastAPI(
    title="Drop-in RAG Backend API",
    description=(
        "A modular, plug-and-play RAG API backend. "
        "Allows developers to upload documents, build local indexes, "
        "and retrieve similarity-grounded completions with sources."
    ),
    version="0.1.0",
)

# 3. Add CORS Middleware to support web-client dashboards
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------
# Global Dependency & Component Initializations
# ------------------------------------------------------------------
# To avoid reinstantiating database clients and HTTP pools on every request,
# we initialize components at startup and store them in the app state context.

# Initialize the text split chunker strategy
if settings.chunking.strategy == "recursive":
    app.state.chunker = RecursiveChunker(
        chunk_size=settings.chunking.chunk_size,
        chunk_overlap=settings.chunking.chunk_overlap,
    )
else:
    # Fallback to default recursive split strategy
    app.state.chunker = RecursiveChunker(
        chunk_size=settings.chunking.chunk_size,
        chunk_overlap=settings.chunking.chunk_overlap,
    )

# Initialize vector embedding model client
if settings.embeddings.provider == "ollama":
    app.state.embeddings = OllamaEmbeddings(
        base_url=settings.embeddings.ollama.base_url,
        model=settings.embeddings.ollama.model,
    )
else:
    raise ValueError(f"Unsupported embeddings provider configuration: {settings.embeddings.provider}")

# Initialize LLM text generator client
if settings.generator.provider == "ollama":
    app.state.generator = OllamaGenerator(
        base_url=settings.generator.ollama.base_url,
        model=settings.generator.ollama.model,
        temperature=settings.generator.ollama.temperature,
    )
else:
    raise ValueError(f"Unsupported generator provider configuration: {settings.generator.provider}")

# Initialize vector database client
if settings.vector_store.provider == "chroma":
    app.state.vector_store = ChromaStore(
        persist_directory=settings.vector_store.chroma.persist_directory,
        collection_name="rag_documents",
    )
else:
    raise ValueError(f"Unsupported vector store provider configuration: {settings.vector_store.provider}")


# ------------------------------------------------------------------
# Authentication Dependency Function
# ------------------------------------------------------------------
def verify_api_key(x_api_key: Optional[str] = Header(None, alias="X-API-KEY")) -> None:
    """
    FastAPI dependency function to authorize HTTP requests.
    
    If `app.api_key` is set to a non-empty string in the active configuration,
    the request MUST include a matching header: `X-API-KEY: <secret_token>`.
    If no API key is configured in settings, authentication is disabled (MVP mode).
    """
    configured_key = settings.app.api_key
    if configured_key:
        if not x_api_key or x_api_key != configured_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid, missing, or unauthorized API credentials.",
            )


# ------------------------------------------------------------------
# API Routes
# ------------------------------------------------------------------

@app.get("/health", tags=["System Lifecycle"])
def health_check():
    """
    Performs systems diagnostic checks and returns active provider configurations.
    """
    return {
        "status": "healthy",
        "service": app.title,
        "version": app.version,
        "environment": {
            "chunk_strategy": settings.chunking.strategy,
            "chunk_size": settings.chunking.chunk_size,
            "chunk_overlap": settings.chunking.chunk_overlap,
            "embeddings_provider": settings.embeddings.provider,
            "embeddings_model": settings.embeddings.ollama.model if settings.embeddings.provider == "ollama" else "unknown",
            "generator_provider": settings.generator.provider,
            "generator_model": settings.generator.ollama.model if settings.generator.provider == "ollama" else "unknown",
            "vector_store_provider": settings.vector_store.provider,
        },
    }


# ------------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """
    Extracts raw text content from an uploaded file based on its extension.

    Supports:
    - `.txt` / `.md`: Decoded directly as UTF-8 text.
    - `.pdf`: Pages are extracted using the pypdf library and concatenated.

    Args:
        file_bytes: The raw binary content of the uploaded file.
        filename: The original filename (used to determine extension).

    Returns:
        A single string containing all extracted text.

    Raises:
        ValueError: If the file type is not supported.
    """
    ext = os.path.splitext(filename)[1].lower()

    if ext in {".txt", ".md"}:
        return file_bytes.decode("utf-8")

    elif ext == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                pages_text.append(page_text)
        return "\n\n".join(pages_text)

    else:
        raise ValueError(f"Unsupported file type: '{ext}'. Supported: {SUPPORTED_EXTENSIONS}")


# ------------------------------------------------------------------
# Ingestion Pipeline Route
# ------------------------------------------------------------------

@app.post("/api/v1/upload", tags=["Ingestion Pipeline"], dependencies=[Depends(verify_api_key)])
async def upload_documents(files: List[UploadFile] = File(...)):
    """
    Accepts one or more document file uploads and executes the full RAG ingestion pipeline:
    1. Reads file bytes and extracts raw text (PDF pages, TXT, MD).
    2. Splits extracted text into overlapping chunks using the RecursiveChunker.
    3. Generates vector embeddings for each chunk via the configured Embeddings provider.
    4. Indexes the chunks and embeddings into the persistent vector database.

    Supported file types: `.txt`, `.md`, `.pdf`

    Returns:
        A JSON summary describing the number of files processed, chunks created,
        and document IDs assigned.
    """
    # Pull live adapter instances from the application state
    chunker = app.state.chunker
    embeddings = app.state.embeddings
    vector_store = app.state.vector_store

    results = []
    total_chunks = 0

    for upload_file in files:
        filename = upload_file.filename or "unknown"
        ext = os.path.splitext(filename)[1].lower()

        # Validate file extension before reading bytes
        if ext not in SUPPORTED_EXTENSIONS:
            results.append({
                "filename": filename,
                "status": "skipped",
                "reason": f"Unsupported file type '{ext}'. Supported: {list(SUPPORTED_EXTENSIONS)}",
            })
            continue

        # Step 1: Read raw bytes and extract text
        try:
            file_bytes = await upload_file.read()
            text = extract_text_from_file(file_bytes, filename)
        except Exception as e:
            results.append({
                "filename": filename,
                "status": "error",
                "reason": f"Text extraction failed: {str(e)}",
            })
            continue

        if not text.strip():
            results.append({
                "filename": filename,
                "status": "skipped",
                "reason": "File contained no extractable text.",
            })
            continue

        # Step 2: Generate a unique document ID
        document_id = str(uuid.uuid4())

        # Step 3: Chunk the extracted text
        chunks = chunker.chunk_text(text, document_id=document_id, filename=filename)

        if not chunks:
            results.append({
                "filename": filename,
                "status": "skipped",
                "reason": "Chunker produced zero chunks from extracted text.",
            })
            continue

        # Step 4: Generate vector embeddings for all chunks
        chunk_texts = [c["text"] for c in chunks]
        chunk_embeddings = embeddings.embed_documents(chunk_texts)

        # Step 5: Index chunks and embeddings into the vector database
        vector_store.add_chunks(chunks, chunk_embeddings)

        total_chunks += len(chunks)
        results.append({
            "filename": filename,
            "status": "indexed",
            "document_id": document_id,
            "chunks_created": len(chunks),
            "text_length": len(text),
        })

    return {
        "message": f"Processed {len(files)} file(s), created {total_chunks} indexed chunks.",
        "files": results,
    }


# ------------------------------------------------------------------
# Query and LLM Synthesis Endpoint
# ------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(..., description="The user query or question.")
    top_k: int = Field(default=4, ge=1, le=20, description="Number of source context chunks to retrieve.")
    system_prompt: Optional[str] = Field(default=None, description="Optional custom system rules to instruct the model.")

class ChunkSource(BaseModel):
    text: str = Field(..., description="The text content of the chunk source.")
    score: float = Field(..., description="Cosine similarity score of the matched chunk.")
    metadata: dict = Field(..., description="Source and position metadata of the chunk.")

class QueryResponse(BaseModel):
    answer: str = Field(..., description="The synthesized answer from the local LLM.")
    sources: List[ChunkSource] = Field(..., description="Source segments retrieved to ground the answer.")

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert Q&A assistant designed to answer queries based solely on the provided context document segments.\n"
    "If the provided context does not contain enough information to answer the query, state that you do not know the answer.\n"
    "Do not make up facts or extrapolate beyond the provided information. Keep answers factual, concise, and direct."
)

@app.post("/api/v1/query", response_model=QueryResponse, tags=["Query Pipeline"], dependencies=[Depends(verify_api_key)])
async def query_documents(request: QueryRequest):
    """
    Accepts a semantic search question and executes the complete RAG query pipeline:
    1. Embeds the incoming question using the configured Embeddings provider.
    2. Queries the VectorStore (Chroma) for the top_k most similar indexed text chunks.
    3. Builds a context-grounded prompt incorporating the text of retrieved chunks.
    4. Submits the prompt + system instructions to the local LLM Generator (Ollama).
    5. Returns the synthesized answer and the list of source chunks for citation.
    """
    # Pull live adapter instances from application state
    embeddings = app.state.embeddings
    vector_store = app.state.vector_store
    generator = app.state.generator

    # Step 1: Embed the incoming query question
    try:
        query_vector = embeddings.embed_query(request.question)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query embedding generation failed: {str(e)}",
        )

    # Step 2: Retrieve the most similar chunks from the vector store
    try:
        retrieved_chunks = vector_store.query_similarity(query_vector, top_k=request.top_k)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector similarity search failed: {str(e)}",
        )

    # Step 3: Build the context string from the retrieved segments
    context_blocks = []
    for idx, chunk in enumerate(retrieved_chunks):
        filename = chunk.get("metadata", {}).get("filename", "unknown")
        context_blocks.append(f"[Source {idx + 1}: {filename}]\n{chunk['text']}")
    
    context_str = "\n\n".join(context_blocks)

    # Step 4: Construct the final LLM prompt
    prompt = (
        "Context information is provided below.\n"
        "---------------------\n"
        f"{context_str}\n"
        "---------------------\n"
        f"Given the context information and not prior knowledge, answer the query.\n"
        f"Query: {request.question}\n"
        "Answer: "
    )

    # Step 5: Generate answer using LLM Generator
    system_instruction = request.system_prompt if request.system_prompt is not None else DEFAULT_SYSTEM_PROMPT
    try:
        answer_text = generator.generate(prompt, system_prompt=system_instruction)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"LLM answer synthesis failed: {str(e)}",
        )

    # Step 6: Map to final response structure
    sources = [
        ChunkSource(
            text=c["text"],
            score=c["score"],
            metadata=c["metadata"]
        )
        for c in retrieved_chunks
    ]

    return QueryResponse(
        answer=answer_text.strip(),
        sources=sources
    )


