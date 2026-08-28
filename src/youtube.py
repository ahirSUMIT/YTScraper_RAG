from urllib.parse import urlparse, parse_qs

from yt_dlp import YoutubeDL


def inspect_youtube_url(url: str) -> dict:
    """
    Inspect a YouTube video or playlist URL without downloading it.

    If the URL has both a video id (v=) and a playlist id (list=) --
    e.g. copied while watching one video inside a playlist -- this is
    treated as that single video, not the whole playlist. Silently
    processing 40 videos when the person meant to ask about one is the
    wrong default for a tool where "Add Content" can trigger a lot of
    download+transcribe work.
    """

    query_params = parse_qs(urlparse(url).query)
    video_id_from_url = query_params.get("v", [None])[0]

    # Normalize to a plain video URL when a video id is present, so
    # yt-dlp can't reinterpret this as the playlist instead.
    lookup_url = (
        f"https://www.youtube.com/watch?v={video_id_from_url}"
        if video_id_from_url
        else url
    )

    options = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
    }

    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(lookup_url, download=False)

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