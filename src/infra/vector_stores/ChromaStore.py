import chromadb
from typing import List, Dict, Any
from src.core.VectorStore import VectorStore


class ChromaStore(VectorStore):
    """
    Adapter class for Chroma DB, a lightweight embedded vector database.
    
    This class connects to a local persistent SQLite instance stored on the filesystem
    and manages vector collection indexing and similarity retrieval.
    """

    def __init__(
        self,
        persist_directory: str = "./data/chroma",
        collection_name: str = "rag_documents",
    ):
        """
        Args:
            persist_directory: Local filesystem directory path to save Chroma DB database files.
            collection_name: Name of the collection where vector segments are stored.
        """
        # Create a persistent SQLite client on the local disk
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Initialize the target collection, forcing Cosine Similarity for distance calculation
        # Other alternatives: "l2" (Euclidean), "ip" (Inner Product)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> None:
        """
        Inserts document text chunks and their pre-computed embedding vectors into Chroma DB.

        Args:
            chunks: A list of dicts representing structured document chunks containing 'text' and 'metadata'.
            embeddings: A parallel list of vector embeddings representing each chunk.
        """
        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch between chunks count ({len(chunks)}) and embeddings count ({len(embeddings)})."
            )

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for idx, chunk in enumerate(chunks):
            # Extract parent metadata
            meta = chunk.get("metadata", {})
            doc_id = meta.get("document_id", "default_doc")
            chunk_idx = meta.get("chunk_index", idx)
            
            # Generate a unique deterministic ID for each vector chunk
            chunk_id = f"{doc_id}_chunk_{chunk_idx}"
            
            ids.append(chunk_id)
            documents.append(chunk.get("text", ""))
            # Chroma expects flat dictionaries for metadata values (str, int, float, bool)
            metadatas.append(meta)

        # Bulk write to local SQLite database
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )

    def query_similarity(self, query_embedding: List[float], top_k: int = 4) -> List[Dict[str, Any]]:
        """
        Queries the database for vector chunks closest to the query vector.

        Args:
            query_embedding: A list of floats representing the query vector.
            top_k: The number of closest matching documents to retrieve.

        Returns:
            A list of dictionary objects representing the matching chunks, sorted by similarity.
            Each dictionary contains:
            - "text": (str) Snippet content of the matched chunk.
            - "metadata": (Dict[str, Any]) Original positional and source metadata.
            - "score": (float) Cosine similarity score mapped from Chroma's distance metric.
        """
        # Search the SQLite index
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        # Parse and format Chroma results to match the project's standard contract
        formatted_results: List[Dict[str, Any]] = []
        
        # Check if we have any valid matching documents
        if results and "documents" in results and results["documents"]:
            # Chroma returns lists of lists because it supports querying batches.
            # Since we only send 1 query vector, we extract index 0.
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            distances = results["distances"][0] if "distances" in results else [0.0] * len(docs)

            for i in range(len(docs)):
                # Chroma's Cosine distance is defined as: Distance = 1.0 - CosineSimilarity.
                # Distance = 0.0 -> Identical (Similarity = 1.0)
                # Distance = 1.0 -> Orthogonal (Similarity = 0.0)
                # Distance = 2.0 -> Opposite (Similarity = -1.0)
                #
                # We convert this back to Cosine Similarity score for intuitive UI reporting.
                similarity_score = 1.0 - distances[i]

                formatted_results.append({
                    "text": docs[i],
                    "metadata": metas[i],
                    "score": round(similarity_score, 4)
                })

        return formatted_results
