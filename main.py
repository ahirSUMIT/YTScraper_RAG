from src.youtube import inspect_youtube_url


def main():
    url = input("Enter a YouTube video or playlist URL: ").strip()

    try:
        result = inspect_youtube_url(url)

        print("\n" + "=" * 60)
        print("YouTube Resource")
        print("=" * 60)

        print(f"Type: {result['type']}")

        if result["type"] == "video":
            print(f"Video ID: {result['video_id']}")
            print(f"Title: {result['title']}")
            print(f"Duration: {result['duration']} seconds")
            print(f"URL: {result['url']}")

        else:
            print(f"Playlist ID: {result['id']}")
            print(f"Title: {result['title']}")
            print(f"Videos: {result['video_count']}")

            print("\nVideos:")
            for index, video in enumerate(result["videos"], start=1):
                print(f"{index}. {video['title']}")
                print(f"   ID: {video['video_id']}")

        print("=" * 60)

    except Exception as e:
        print(f"\nError: {e}")


if __name__ == "__main__":
    main()