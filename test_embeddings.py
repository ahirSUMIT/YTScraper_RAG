import json

from src.embedder import Embedder
from src.vector_store import VectorStore


CHUNK_PATH = "data/chunks/SkAuyWNOeaQ.json"
METADATA_PATH = "data/metadata/SkAuyWNOeaQ.json"


def main():

    # Load chunks
    with open(
        CHUNK_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        chunks = json.load(file)

    # Load video metadata
    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        video_metadata = json.load(file)

    print(f"Chunks loaded: {len(chunks)}")

    # Create embeddings
    embedder = Embedder()

    texts = [
        chunk["chunk_text"]
        for chunk in chunks
    ]

    embeddings = embedder.embed_documents(texts)

    print(
        f"Embedding dimension: "
        f"{len(embeddings[0])}"
    )

    # Store in ChromaDB
    vector_store = VectorStore()

    vector_store.add_chunks(
        chunks=chunks,
        embeddings=embeddings,
        video_metadata=video_metadata,
    )


if __name__ == "__main__":
    main()