from src.pipeline import YouTubeRAGPipeline


YOUTUBE_URL = "https://youtube.com/playlist?list=PLXq6NVt63Eic&si=KoF644gs0caMsRvz"


def main():

    pipeline = YouTubeRAGPipeline()

    result = pipeline.process_url(
        YOUTUBE_URL
    )

    print("\nRESULT")
    print("=" * 60)

    print(f"Type: {result['type']}")
    print(
        f"Processed: "
        f"{result['processed']}"
    )

    for item in result["results"]:

        print("\n" + "-" * 60)

        for key, value in item.items():

            print(
                f"{key}: {value}"
            )


if __name__ == "__main__":
    main()