from src.downloader import download_audio


VIDEO_URL = "https://youtu.be/SkAuyWNOeaQ"
VIDEO_ID = "SkAuyWNOeaQ"


def main():
    result = download_audio(VIDEO_URL, VIDEO_ID)

    print("\nDownload complete!")
    print(f"Title: {result['title']}")
    print(f"Video ID: {result['video_id']}")
    print(f"Duration: {result['duration']} seconds")
    print(f"URL: {result['webpage_url']}")


if __name__ == "__main__":
    main()