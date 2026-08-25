from src.hybrid_retriever import HybridRetriever


VIDEO_ID = "SkAuyWNOeaQ"


def main():

    query = "Who is Rosenblatt?"

    print("\n" + "=" * 60)
    print("HYBRID RETRIEVER TEST")
    print("=" * 60)

    print(f"Question: {query}")
    print(f"Video ID: {VIDEO_ID}")

    retriever = HybridRetriever()

    results = retriever.search(
        query=query,
        top_k=5,
        video_id=VIDEO_ID,
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print("\nRetrieved chunks:")
    print("=" * 60)

    for i, (
        document,
        metadata,
        distance,
    ) in enumerate(
        zip(
            documents,
            metadatas,
            distances,
        )
    ):

        start = float(
            metadata["start_time"]
        )

        minutes = int(
            start // 60
        )

        seconds = int(
            start % 60
        )

        print(
            f"\nResult #{i + 1}"
        )

        print(
            f"Time: "
            f"{minutes:02d}:{seconds:02d}"
        )

        print(
            f"Distance: "
            f"{distance:.4f}"
        )

        print(
            f"Text: "
            f"{document[:300]}..."
        )


if __name__ == "__main__":
    main()