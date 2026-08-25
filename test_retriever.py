from src.retriever import Retriever


VIDEO_ID = "SkAuyWNOeaQ"


def main():

    query = "Who is Rosenblatt?"

    print("\n" + "=" * 60)
    print("VIDEO-SPECIFIC RETRIEVER TEST")
    print("=" * 60)

    print(f"Question: {query}")
    print(f"Video ID: {VIDEO_ID}")

    retriever = Retriever()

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

    if not documents:
        print("No relevant chunks found.")
        return

    for i, (document, metadata, distance) in enumerate(
        zip(documents, metadatas, distances)
    ):

        start = float(metadata["start_time"])

        minutes = int(start // 60)
        seconds = int(start % 60)

        timestamp_url = (
            f"{metadata['video_url']}"
            f"&t={int(start)}s"
        )

        print(f"\nResult #{i + 1}")
        print(f"Title: {metadata['title']}")
        print(f"Time: {minutes:02d}:{seconds:02d}")
        print(f"Distance: {distance:.4f}")
        print(f"URL: {timestamp_url}")
        print(f"Text: {document[:300]}...")


if __name__ == "__main__":
    main()