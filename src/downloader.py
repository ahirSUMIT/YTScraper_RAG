from pathlib import Path
import json

from yt_dlp import YoutubeDL


AUDIO_DIR = Path("data/audio")
METADATA_DIR = Path("data/metadata")


def download_audio(video_url: str, video_id: str) -> dict:
    """
    Download audio for a single YouTube video
    and save its metadata.
    """

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    output_template = str(AUDIO_DIR / f"{video_id}.%(ext)s")

    options = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": False,
        "no_warnings": False,
    }

    print(f"\nDownloading audio for: {video_id}")

    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(video_url, download=True)

    metadata = {
        "video_id": info.get("id"),
        "title": info.get("title"),
        "duration": info.get("duration"),
        "webpage_url": info.get("webpage_url"),
        "channel": info.get("channel"),
        "channel_id": info.get("channel_id"),
        "upload_date": info.get("upload_date"),
    }

    metadata_path = METADATA_DIR / f"{video_id}.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print(f"Metadata saved to: {metadata_path}")

    return metadata