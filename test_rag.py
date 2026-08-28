from src.retriever import Retriever
from src.llm import LLM


VIDEO_ID = "SkAuyWNOeaQ"


def main():

    question = input(
        "\nAsk a question about the video: "
    ).strip().strip('"').strip("'")

    if not question:
        print("Please enter a question.")
        return

    print("\nSearching vector database...")

    retriever = Retriever()

    results = retriever.search(
        query=question,
        top_k=5,
        video_id=VIDEO_ID,
    )

    if not results["documents"][0]:

        print(
            "\nNo relevant information was found "
            "in the selected video."
        )

        return

    print("\nGenerating answer...")

    llm = LLM()

    answer = llm.generate_answer(
        question=question,
        results=results,
    )

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)

    print(answer)

    print("\n" + "=" * 60)
    print("SOURCES")
    print("=" * 60)

    sources = Retriever.format_sources(
        results
    )

    for source in sources:

        metadata = source["metadata"]

        print(
            f"\n▶ {metadata['title']}"
        )

        print(
            f"   Timestamp: "
            f"{source['timestamp']}"
        )

        print(
            f"   URL: "
            f"{source['timestamp_url']}"
        )

        print(
            f"   Relevance score: "
            f"{source.get('reranker_score', 0):.4f}"
        )


if __name__ == "__main__":
    main()