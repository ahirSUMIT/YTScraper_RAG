from src.transcriber import transcribe_audio


AUDIO_PATH = "data/audio/SkAuyWNOeaQ.webm"
VIDEO_ID = "SkAuyWNOeaQ"


def main():
    result = transcribe_audio(
        audio_path=AUDIO_PATH,
        video_id=VIDEO_ID,
        model_size="small",
    )

    print("\n" + "=" * 60)
    print("TRANSCRIPTION COMPLETE")
    print("=" * 60)
    print(f"Video ID: {result['video_id']}")
    print(f"Language: {result['language']}")
    print(f"Segments: {len(result['segments'])}")
    print("=" * 60)


if __name__ == "__main__":
    main()