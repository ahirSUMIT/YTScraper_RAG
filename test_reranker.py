from src.embedder import Embedder
from src.vector_store import VectorStore
from src.reranker import Reranker


VIDEO_ID = "SkAuyWNOeaQ"


def main():

    question = "Who is Rosenblatt?"

    print("\n" + "=" * 60)
    print("RERANKER TEST")
    print("=" * 60)

    print(f"Question: {question}")
    print(f"Video ID: {VIDEO_ID}")

    # --------------------------------------------------
    # 1. Create query embedding
    # --------------------------------------------------

    embedder = Embedder()

    query_embedding = embedder.embed_query(
        question
    )

    # --------------------------------------------------
    # 2. Retrieve candidates
    # --------------------------------------------------

    vector_store = VectorStore()

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=10,
        video_id=VIDEO_ID,
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print(
        f"\nInitial candidates: "
        f"{len(documents)}"
    )

    # --------------------------------------------------
    # 3. Rerank
    # --------------------------------------------------

    reranker = Reranker()

    reranked = reranker.rerank(
        query=question,
        documents=documents,
        top_k=5,
    )

    # --------------------------------------------------
    # 4. Display results
    # --------------------------------------------------

    print("\nReranked results:")
    print("=" * 60)

    for index, result in enumerate(
        reranked,
        start=1,
    ):

        document = result["document"]
        score = result["score"]

        # Find original metadata
        original_index = documents.index(
            document
        )

        metadata = metadatas[
            original_index
        ]

        distance = distances[
            original_index
        ]

        start_time = float(
            metadata["start_time"]
        )

        minutes = int(
            start_time // 60
        )

        seconds = int(
            start_time % 60
        )

        timestamp = (
            f"{minutes:02d}:{seconds:02d}"
        )

        print(
            f"\nResult #{index}"
        )

        print(
            f"Reranker score: "
            f"{score:.4f}"
        )

        print(
            f"Vector distance: "
            f"{distance:.4f}"
        )

        print(
            f"Time: {timestamp}"
        )

        print(
            f"Text: "
            f"{document[:500]}"
        )


if __name__ == "__main__":
    main()