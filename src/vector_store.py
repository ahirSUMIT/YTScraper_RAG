from pathlib import Path
import json

import chromadb


CHROMA_DIR = Path("data/chroma")
COLLECTION_NAME = "youtube_chunks"


class VectorStore:

    def __init__(self):

        CHROMA_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine",
                "description": "Timestamp-aware YouTube RAG chunks"
            },
        )

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
        video_metadata: dict,
    ):

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:

            chunk_id = (
                f"{chunk['video_id']}_"
                f"{chunk['chunk_id']}"
            )

            ids.append(chunk_id)

            documents.append(
                chunk["chunk_text"]
            )

            metadatas.append(
                {
                    "video_id": chunk["video_id"],
                    "chunk_id": chunk["chunk_id"],
                    "start_time": chunk["start_time"],
                    "end_time": chunk["end_time"],
                    "video_url": video_metadata["webpage_url"],
                    "title": video_metadata["title"],
                }
            )

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        print(
            f"Indexed {len(chunks)} chunks "
            f"into ChromaDB."
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        video_id: str | None = None,
    ):
        """
        Search ChromaDB for relevant chunks.

        If video_id is provided, only chunks belonging
        to that video are searched.
        """

        query_kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }

        if video_id:
            query_kwargs["where"] = {
                "video_id": video_id
            }

        return self.collection.query(**query_kwargs)

    def get_all_chunks(self, video_id: str | None = None) -> tuple[list[str], list[dict]]:
        """
        Fetch every chunk (document + metadata) in scope, with no similarity
        search involved -- this is what lets BM25 build a real full-corpus
        index instead of just re-scoring whatever semantic search already found.
        """
        query_kwargs = {}
        if video_id:
            query_kwargs["where"] = {"video_id": video_id}

        result = self.collection.get(**query_kwargs)
        return result["documents"], result["metadatas"]