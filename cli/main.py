import os
import shutil
import typer
import httpx
import uvicorn
from typing import List, Optional
from src.config import load_config

app = typer.Typer(
    name="rag",
    help="CLI developer tooling for the Drop-in RAG Backend.",
    no_args_is_help=True
)

@app.command("init")
def init_config(
    output: str = typer.Option(
        "rag-config.yaml",
        "--output", "-o",
        help="Path where configuration file should be initialized."
    )
):
    """
    Initializes a local configuration file from the default example template.
    """
    example_path = "rag-config.yaml.example"
    if os.path.exists(output):
        typer.echo(f"Configuration file '{output}' already exists. Skipping initialization.")
        raise typer.Exit(0)
        
    if not os.path.exists(example_path):
        # Generate a fallback default YAML configuration if template is missing
        default_yaml = """# Drop-in RAG configuration settings
app:
  host: "0.0.0.0"
  port: 8000
  api_key: ""

vector_store:
  provider: "chroma"
  chroma:
    persist_directory: "./data/chroma"

embeddings:
  provider: "ollama"
  ollama:
    base_url: "http://localhost:11434"
    model: "nomic-embed-text"

generator:
  provider: "ollama"
  ollama:
    base_url: "http://localhost:11434"
    model: "llama3"
    temperature: 0.0

chunking:
  chunk_size: 500
  chunk_overlap: 50
  strategy: "recursive"
"""
        with open(output, "w") as f:
            f.write(default_yaml)
        typer.echo(f"Initialized default config file: {output}")
    else:
        shutil.copy(example_path, output)
        typer.echo(f"Copied template config file to: {output}")


@app.command("start")
def start_server(
    config: str = typer.Option(
        "rag-config.yaml",
        "--config", "-c",
        help="Path to configuration yaml file."
    ),
    reload: bool = typer.Option(
        False,
        "--reload",
        help="Enable uvicorn auto-reload for local development."
    )
):
    """
    Starts the FastAPI backend application server using uvicorn.
    """
    try:
        settings = load_config(config)
    except Exception as e:
        typer.secho(f"Error loading configuration: {e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    host = settings.app.host
    port = settings.app.port
    
    typer.secho(f"Starting Drop-in RAG Backend API server on {host}:{port}...", fg=typer.colors.GREEN, bold=True)
    uvicorn.run("src.main:app", host=host, port=port, reload=reload)


@app.command("index")
def index_files(
    files: List[str] = typer.Argument(..., help="Path(s) to files to ingest (.txt, .md, .pdf)."),
    config: str = typer.Option(
        "rag-config.yaml",
        "--config", "-c",
        help="Path to configuration yaml file to read API host/port and API key."
    )
):
    """
    Ingests and indexes document files by sending them to the running FastAPI server.
    """
    try:
        settings = load_config(config)
    except Exception as e:
        typer.secho(f"Error loading configuration: {e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    host = settings.app.host
    port = settings.app.port
    api_key = settings.app.api_key
    
    # Avoid routing binding resolution issues with 0.0.0.0
    api_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{api_host}:{port}/api/v1/upload"
    
    valid_files = []
    for filepath in files:
        if not os.path.exists(filepath):
            typer.secho(f"Warning: File not found: '{filepath}'. Skipping.", fg=typer.colors.YELLOW)
            continue
        valid_files.append(filepath)
        
    if not valid_files:
        typer.secho("Error: No valid input files provided to index.", fg=typer.colors.RED)
        raise typer.Exit(1)
        
    headers = {}
    if api_key:
        headers["X-API-KEY"] = api_key
        
    opened_files = []
    try:
        multipart_files = []
        for filepath in valid_files:
            filename = os.path.basename(filepath)
            f = open(filepath, "rb")
            opened_files.append(f)
            
            # Infer basic Content-Type
            if filepath.endswith(".pdf"):
                content_type = "application/pdf"
            elif filepath.endswith(".md"):
                content_type = "text/markdown"
            else:
                content_type = "text/plain"
            multipart_files.append(("files", (filename, f, content_type)))
            
        typer.echo(f"Sending {len(valid_files)} file(s) to server for ingestion...")
        
        with httpx.Client() as client:
            response = client.post(url, files=multipart_files, headers=headers, timeout=120.0)
            
        if response.status_code != 200:
            typer.secho(f"Failed to index files. Server returned status code {response.status_code}.", fg=typer.colors.RED, bold=True)
            typer.echo(response.text)
            raise typer.Exit(1)
            
        data = response.json()
        typer.secho("Success! Ingestion pipeline completed.", fg=typer.colors.GREEN, bold=True)
        typer.echo(f"Server Message: {data.get('message')}")
        for file_res in data.get("files", []):
            filename = file_res.get("filename")
            status = file_res.get("status")
            if status == "indexed":
                chunks = file_res.get("chunks_created")
                doc_id = file_res.get("document_id")
                typer.echo(f"  - [INDEXED] {filename} -> {chunks} chunks (Doc ID: {doc_id})")
            elif status == "skipped":
                reason = file_res.get("reason")
                typer.secho(f"  - [SKIPPED] {filename}: {reason}", fg=typer.colors.YELLOW)
            elif status == "error":
                reason = file_res.get("reason")
                typer.secho(f"  - [ERROR] {filename}: {reason}", fg=typer.colors.RED)
                
    except httpx.ConnectError:
        typer.secho(f"Connection Error: Could not connect to RAG server at {url}.", fg=typer.colors.RED, bold=True)
        typer.secho("Please ensure the backend API server is running ('rag start').", fg=typer.colors.RED)
        raise typer.Exit(1)
    except Exception as e:
        typer.secho(f"An unexpected error occurred: {str(e)}", fg=typer.colors.RED)
        raise typer.Exit(1)
    finally:
        for f in opened_files:
            f.close()


@app.command("query")
def query_system(
    question: str = typer.Argument(..., help="Question or search query text."),
    top_k: int = typer.Option(
        4,
        "--top-k", "-k",
        help="Number of source context chunks to retrieve."
    ),
    system_prompt: Optional[str] = typer.Option(
        None,
        "--system-prompt", "-s",
        help="Override default system instructions for the LLM."
    ),
    config: str = typer.Option(
        "rag-config.yaml",
        "--config", "-c",
        help="Path to configuration yaml file to read API host/port and API key."
    ),
    show_sources: bool = typer.Option(
        True,
        "--show-sources/--hide-sources",
        help="Display reference chunk texts and similarity scores."
    )
):
    """
    Queries the RAG system to retrieve similarity-grounded answers and source documents.
    """
    try:
        settings = load_config(config)
    except Exception as e:
        typer.secho(f"Error loading configuration: {e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    host = settings.app.host
    port = settings.app.port
    api_key = settings.app.api_key
    
    api_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{api_host}:{port}/api/v1/query"
    
    headers = {}
    if api_key:
        headers["X-API-KEY"] = api_key
        
    payload = {
        "question": question,
        "top_k": top_k,
        "system_prompt": system_prompt
    }
    
    try:
        with httpx.Client() as client:
            response = client.post(url, json=payload, headers=headers, timeout=60.0)
            
        if response.status_code != 200:
            typer.secho(f"Failed to query system. Server returned status code {response.status_code}.", fg=typer.colors.RED, bold=True)
            typer.echo(response.text)
            raise typer.Exit(1)
            
        data = response.json()
        answer = data.get("answer")
        sources = data.get("sources", [])
        
        typer.secho("\nAnswer:", fg=typer.colors.GREEN, bold=True)
        typer.echo(answer)
        typer.echo()
        
        if show_sources and sources:
            typer.secho("Sources:", fg=typer.colors.CYAN, bold=True)
            for idx, src in enumerate(sources):
                meta = src.get("metadata", {})
                filename = meta.get("filename", "unknown")
                score = src.get("score", 0.0)
                char_start = meta.get("char_start", 0)
                char_end = meta.get("char_end", 0)
                
                typer.secho(f"[{idx + 1}] File: {filename} (Similarity Score: {score:.4f} | Chars: {char_start}-{char_end})", fg=typer.colors.YELLOW, bold=True)
                snippet = src.get("text", "").strip()
                indented_snippet = "\n".join(f"    {line}" for line in snippet.splitlines())
                typer.echo(indented_snippet)
                typer.echo()
                
    except httpx.ConnectError:
        typer.secho(f"Connection Error: Could not connect to RAG server at {url}.", fg=typer.colors.RED, bold=True)
        typer.secho("Please ensure the backend API server is running ('rag start').", fg=typer.colors.RED)
        raise typer.Exit(1)
    except Exception as e:
        typer.secho(f"An unexpected error occurred: {str(e)}", fg=typer.colors.RED)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
