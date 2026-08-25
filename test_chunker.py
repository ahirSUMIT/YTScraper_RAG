from src.chunker import create_chunks


TRANSCRIPT_PATH = "data/transcripts/SkAuyWNOeaQ_fixed.json"
VIDEO_ID = "SkAuyWNOeaQ"


def main():

    chunks = create_chunks(
        transcript_path=TRANSCRIPT_PATH,
        video_id=VIDEO_ID,
    )

    print("\n" + "=" * 60)
    print("CHUNKING COMPLETE")
    print("=" * 60)

    for chunk in chunks:

        print(
            f"\nChunk {chunk['chunk_id']}"
        )

        print(
            f"Time: "
            f"{chunk['start_time']}s → "
            f"{chunk['end_time']}s"
        )

        print(
            f"Text: {chunk['chunk_text'][:150]}..."
        )

    print("=" * 60)


if __name__ == "__main__":
    main()