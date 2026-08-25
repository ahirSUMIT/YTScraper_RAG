from pathlib import Path
import json


INPUT_PATH = Path("data/transcripts/SkAuyWNOeaQ.json")
OUTPUT_PATH = Path("data/transcripts/SkAuyWNOeaQ_fixed.json")


def repair_mojibake(text: str) -> str:
    """
    Repair UTF-8 text that was incorrectly decoded
    as Latin-1 / Windows-1252.
    """

    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def main():
    # Read the existing transcript
    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        transcript = json.load(file)

    # Repair every Whisper segment
    for segment in transcript["segments"]:
        segment["text"] = repair_mojibake(segment["text"])

    # Save repaired transcript
    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            transcript,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Fixed transcript saved to: {OUTPUT_PATH}")

    print("\nFirst segment:")
    print(transcript["segments"][0]["text"])


if __name__ == "__main__":
    main()