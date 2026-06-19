# SDLC Development Progress Tracker: Drop-in RAG Backend

This tracker documents the lifecycle status, development speed, and sprints for the Drop-in RAG Backend. It represents our Software Development Life Cycle (SDLC) states:
* 🔴 **Backlog** - Not started.
* 🟡 **In Progress** - Under development / code review.
* 🟢 **Completed** - Completed, unit-tested, and verified.

---

## 📊 Sprint Status Dashboard

| Sprint | Phase | Complexity | Story Points | Est. Dev Time | Status | Key Deliverables |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sprint 1** | Configuration & Packaging | Low | 3 SP | 8 hrs | 🟢 Completed | `pyproject.toml`, `rag-config.yaml.example`, `config.py` |
| **Sprint 2** | Parsing & Custom Chunking | Medium-High | 5 SP | 16 hrs | 🟢 Completed | `Chunker.py` (abstract interface), custom `RecursiveChunker.py` |
| **Sprint 3** | Ollama & Chroma Adapters | High | 8 SP | 24 hrs | 🟢 Completed | Core interfaces, `OllamaEmbeddings`, `OllamaGenerator`, `ChromaStore` |
| **Sprint 4** | Web APIs (FastAPI) | Medium | 5 SP | 16 hrs | 🟢 Completed | Ingestion route `/upload`, context query engine route `/query` |
| **Sprint 5** | CLI Developer Experience | Medium | 5 SP | 16 hrs | 🟢 Completed | CLI bootstrap & index utilities, `pytest` mock suite, `README.md` |

---

## 📝 Sprint Detailed Task Breakdown

### 🟢 Sprint 1: Setup & Configuration
* [x] **Task 1.1**: Initialize `pyproject.toml` packaging setup. (Completed 🟢)
* [x] **Task 1.2**: Create `rag-config.yaml.example` setup configurations. (Completed 🟢)
* [x] **Task 1.3**: Implement settings module `src/config.py` using Pydantic. (Completed 🟢)
  * *Complexity*: Medium (requires parsing nested dicts and binding environmental variable overrides)
  * *Est. Time*: 4 hrs

### 🟢 Sprint 2: Ingestion Engine & Chunking
* [x] **Task 2.1**: Define abstract interface `Chunker` (`src/core/Chunker.py`). (Completed 🟢)
  * *Complexity*: Low | *Est. Time*: 2 hrs
* [x] **Task 2.2**: Implement custom `RecursiveChunker` splitter with overlap boundaries. (Completed 🟢)
  * *Complexity*: High (requires recursive splitting string manipulation and boundary check logic)
  * *Est. Time*: 14 hrs

### 🟢 Sprint 3: Database & Local AI Integrations
* [x] **Task 3.1**: Define interfaces for `Embeddings`, `VectorStore`, and `Generator`. (Completed 🟢)
  * *Complexity*: Low | *Est. Time*: 3 hrs
* [x] **Task 3.2**: Implement `OllamaEmbeddings` HTTP client integration. (Completed 🟢)
  * *Complexity*: Medium | *Est. Time*: 6 hrs
* [x] **Task 3.3**: Implement `OllamaGenerator` HTTP prompt inference client. (Completed 🟢)
  * *Complexity*: Medium | *Est. Time*: 6 hrs
* [x] **Task 3.4**: Implement local persistent `ChromaStore` database adapter. (Completed 🟢)
  * *Complexity*: High (requires setting up persistent storage and mapping search scores to cosine distances)
  * *Est. Time*: 9 hrs

### 🟢 Sprint 4: Web Application Layer (FastAPI API)
* [x] **Task 4.1**: Setup FastAPI main routing and initialization. (Completed 🟢)
  * *Complexity*: Low | *Est. Time*: 3 hrs
* [x] **Task 4.2**: Implement `/api/v1/upload` PDF parsing, chunking, and database ingestion pipeline. (Completed 🟢)
  * *Complexity*: High (orchestrates files uploads, PDF text extractor stream processing, chunking, and embedding)
  * *Est. Time*: 7 hrs
* [x] **Task 4.3**: Implement `/api/v1/query` semantic context retrieval and LLM completion pipeline. (Completed 🟢)
  * *Complexity*: Medium-High (retrieves top_k context chunks, builds system/user prompts, retrieves response and sources)
  * *Est. Time*: 6 hrs

### 🟢 Sprint 5: Developer Experience Tools (CLI & Testing)
* [x] **Task 5.1**: Implement Typer CLI structure (`rag init`, `rag start`, `rag index`, `rag query`). (Completed 🟢)
  * *Complexity*: Medium | *Est. Time*: 8 hrs
* [x] **Task 5.2**: Write unit tests for chunking algorithms & test config overrides. (Completed 🟢)
  * *Complexity*: Medium | *Est. Time*: 4 hrs
* [x] **Task 5.3**: Mock external HTTP requests to test integration logic. (Completed 🟢)
  * *Complexity*: Medium | *Est. Time*: 4 hrs
* [x] **Task 5.4**: Clean up codebase, check for temporary/cache file leakage, audit `.gitignore`, and prepare repository for public GitHub publishing. (Completed 🟢)
  * *Complexity*: Low | *Est. Time*: 4 hrs
