from pathlib import Path
import json
import os

# Point Windows' DLL loader at the CUDA libs you downloaded, since pip-installed
# faster-whisper doesn't bundle cuBLAS/cuDNN itself.
_CUDA_LIBS_DIR = Path(__file__).resolve().parent.parent / "cuda_libs"
if os.name == "nt" and _CUDA_LIBS_DIR.exists():
    os.add_dll_directory(str(_CUDA_LIBS_DIR))
    os.environ["PATH"] = str(_CUDA_LIBS_DIR) + os.pathsep + os.environ.get("PATH", "")

from faster_whisper import WhisperModel


def repair_mojibake(text: str) -> str:
    """
    Repair UTF-8 text that was incorrectly decoded as Latin-1/Windows-1252.
    Safe no-op for text that was never corrupted -- the round-trip only
    succeeds when the original bytes really were UTF-8 misread as Latin-1,
    so correctly-encoded text passes through unchanged.
    """
    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text

TRANSCRIPT_DIR = Path("data/transcripts")

_model_cache: dict[tuple[str, str, str], WhisperModel] = {}


def _get_model(model_size: str, device: str, compute_type: str) -> WhisperModel:
    key = (model_size, device, compute_type)
    if key not in _model_cache:
        print(f"\nLoading Whisper model: {model_size}")
        print(f"Device: {device}")
        print(f"Compute type: {compute_type}")
        _model_cache[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _model_cache[key]


def transcribe_audio(
    audio_path: str,
    video_id: str,
    model_size: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
) -> dict:
    """
    Transcribe an audio file using Faster-Whisper.

    Returns timestamped Whisper segments and saves
    the complete transcription as JSON.
    """

    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    model = _get_model(model_size, device, compute_type)

    print(f"\nTranscribing: {audio_path}")

    segments, info = model.transcribe(
        audio_path,
        beam_size=5,
        vad_filter=False,  # still isolating Issue A — see below
        condition_on_previous_text=False,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    )

    timestamped_segments = []

    for segment in segments:
        item = {
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": repair_mojibake(segment.text.strip()),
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