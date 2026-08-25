from pathlib import Path
import json


CHUNK_DURATION = 75
CHUNK_DIR = Path("data/chunks")


def create_chunks(transcript_path: str, video_id: str) -> list[dict]:
    """
    Convert Whisper timestamped segments into chunks of approximately
    CHUNK_DURATION seconds.

    Chunks are created at Whisper segment boundaries.

    Each chunk preserves:
    - chunk_id
    - video_id
    - start_time
    - end_time
    - chunk_text
    """

    CHUNK_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        transcript_path,
        "r",
        encoding="utf-8",
    ) as file:
        transcript = json.load(file)

    segments = transcript["segments"]

    chunks = []

    current_segments = []
    chunk_start = None

    for segment in segments:

        # Start a new chunk
        if chunk_start is None:
            chunk_start = segment["start"]

        # If adding this segment would cross the target,
        # compare two options:
        #
        # Option A: close BEFORE this segment
        # Option B: include this segment
        #
        # We choose whichever is closer to 75 seconds.

        if current_segments:

            current_end = current_segments[-1]["end"]

            duration_before = current_end - chunk_start
            duration_after = segment["end"] - chunk_start

            distance_before = abs(
                CHUNK_DURATION - duration_before
            )

            distance_after = abs(
                CHUNK_DURATION - duration_after
            )

            # If the current chunk is already at least
            # halfway toward the target and adding this
            # segment makes it substantially worse,
            # close before this segment.
            if (
                duration_after >= CHUNK_DURATION
                and distance_before < distance_after
            ):

                chunk_text = " ".join(
                    item["text"]
                    for item in current_segments
                ).strip()

                chunks.append(
                    {
                        "chunk_id": len(chunks),
                        "video_id": video_id,
                        "start_time": round(
                            chunk_start,
                            2,
                        ),
                        "end_time": round(
                            current_end,
                            2,
                        ),
                        "chunk_text": chunk_text,
                    }
                )

                # Start the new chunk with this segment
                current_segments = [segment]
                chunk_start = segment["start"]

            else:
                current_segments.append(segment)

        else:
            current_segments.append(segment)

    # Add final chunk
    if current_segments:

        chunk_text = " ".join(
            item["text"]
            for item in current_segments
        ).strip()

        chunks.append(
            {
                "chunk_id": len(chunks),
                "video_id": video_id,
                "start_time": round(
                    chunk_start,
                    2,
                ),
                "end_time": round(
                    current_segments[-1]["end"],
                    2,
                ),
                "chunk_text": chunk_text,
            }
        )

    # Save chunks
    output_path = CHUNK_DIR / f"{video_id}.json"

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            chunks,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # Report
    print(
        f"\nChunks saved to: {output_path}"
    )

    print(
        f"Total chunks: {len(chunks)}"
    )

    print("\nChunk durations:")

    for chunk in chunks:

        duration = (
            chunk["end_time"]
            - chunk["start_time"]
        )

        print(
            f"Chunk {chunk['chunk_id']:02d}: "
            f"{chunk['start_time']:7.2f}s → "
            f"{chunk['end_time']:7.2f}s "
            f"({duration:6.2f}s)"
        )

    return chunks