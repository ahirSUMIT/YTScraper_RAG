from pathlib import Path
import json

from faster_whisper import WhisperModel


TRANSCRIPT_DIR = Path("data/transcripts")


def transcribe_audio(
    audio_path: str,
    video_id: str,
    model_size: str = "small",
) -> dict:
    """
    Transcribe an audio file using Faster-Whisper.

    Returns timestamped Whisper segments and saves
    the complete transcription as JSON.
    """

    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading Whisper model: {model_size}")
    print("Device: CPU")
    print("Compute type: int8")

    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
    )

    print(f"\nTranscribing: {audio_path}")

    segments, info = model.transcribe(
        audio_path,
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=True,
        temperature=0,
    )

    timestamped_segments = []

    for segment in segments:
        item = {
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip(),
        }

        timestamped_segments.append(item)

        print(
            f"[{item['start']:.2f}s → {item['end']:.2f}s] "
            f"{item['text']}"
        )

    result = {
        "video_id": video_id,
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "segments": timestamped_segments,
    }

    output_path = TRANSCRIPT_DIR / f"{video_id}.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print(f"\nTranscript saved to: {output_path}")
    print(f"Segments: {len(timestamped_segments)}")

    return result