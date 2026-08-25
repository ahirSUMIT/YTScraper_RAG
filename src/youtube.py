from yt_dlp import YoutubeDL


def inspect_youtube_url(url: str) -> dict:
    """
    Inspect a YouTube video or playlist URL without downloading it.
    """

    options = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
    }

    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

    if info.get("_type") == "playlist":
        videos = []

        for entry in info.get("entries", []):
            if not entry:
                continue

            videos.append(
                {
                    "video_id": entry.get("id"),
                    "title": entry.get("title"),
                    "url": f"https://www.youtube.com/watch?v={entry.get('id')}",
                }
            )

        return {
            "type": "playlist",
            "id": info.get("id"),
            "title": info.get("title"),
            "video_count": len(videos),
            "videos": videos,
        }

    return {
        "type": "video",
        "video_id": info.get("id"),
        "title": info.get("title"),
        "duration": info.get("duration"),
        "url": info.get("webpage_url"),
    }