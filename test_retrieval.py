from src.embedder import Embedder
from src.vector_store import VectorStore


def main():

    query = "What is a perceptron?"

    print("\n" + "=" * 60)
    print("RAG RETRIEVAL TEST")
    print("=" * 60)
    print(f"Question: {query}")

    # Create embedding model
    embedder = Embedder()

    # Convert question into vector
    query_embedding = embedder.embed_query(query)

    # Search ChromaDB
    vector_store = VectorStore()

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=5,
    )

    print("\nRetrieved chunks:")
    print("=" * 60)

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for i, (document, metadata, distance) in enumerate(
        zip(documents, metadatas, distances)
    ):

        start = metadata["start_time"]

        minutes = int(start // 60)
        seconds = int(start % 60)

        timestamp_url = (
            f"{metadata['video_url']}"
            f"&t={int(start)}s"
        )

        print(f"\nResult #{i + 1}")

        print(
            f"Title: {metadata['title']}"
        )

        print(
            f"Time: {minutes:02d}:{seconds:02d}"
        )

        print(
            f"Distance: {distance:.4f}"
        )

        print(
            f"URL: {timestamp_url}"
        )

        print(
            f"Text: {document[:300]}..."
        )


if __name__ == "__main__":
    main()