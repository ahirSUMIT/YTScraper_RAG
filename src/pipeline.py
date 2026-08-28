from pathlib import Path

from src.downloader import download_audio
from src.transcriber import transcribe_audio
from src.chunker import create_chunks
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.youtube import inspect_youtube_url


AUDIO_DIR = Path("data/audio")
TRANSCRIPT_DIR = Path("data/transcripts")

WHISPER_MODEL_SIZE = "medium"
WHISPER_DEVICE = "cuda"
WHISPER_COMPUTE_TYPE = "float16"

class YouTubeRAGPipeline:

    def __init__(self):
        self.embedder = Embedder()
        self.vector_store = VectorStore()

    def is_video_processed(self, video_id: str) -> bool:
        """
        Check whether this video has already been fully indexed.
        Checks the vector store directly, since that's the actual
        source of truth for "can this be searched right now" —
        not just an earlier, cheaper artifact.
        """
        existing = self.vector_store.collection.get(
            where={"video_id": video_id}, limit=1
        )
        return len(existing["ids"]) > 0

    def process_video(
        self,
        video_url: str,
        video_id: str,
    ) -> dict:

        print("\n" + "=" * 60)
        print("YOUTUBE RAG INGESTION PIPELINE")
        print("=" * 60)

        # ------------------------------------------
        # Check for existing video
        # ------------------------------------------

        if self.is_video_processed(video_id):

            print(
                f"\nVideo {video_id} is already processed."
            )

            metadata_path = (
                Path("data/metadata")
                / f"{video_id}.json"
            )

            if metadata_path.exists():

                import json

                with open(
                    metadata_path,
                    "r",
                    encoding="utf-8",
                ) as file:

                    metadata = json.load(file)

                # Count existing chunks
                chunk_path = (
                    Path("data/chunks")
                    / f"{video_id}.json"
                )

                chunks = []

                if chunk_path.exists():

                    with open(
                        chunk_path,
                        "r",
                        encoding="utf-8",
                    ) as file:

                        chunks = json.load(file)

                print(
                    "Skipping download, transcription "
                    "and embedding."
                )

                audio_files = [
                    path for path in AUDIO_DIR.glob(f"{video_id}.*")
                    if path.suffix.lower() != ".json"
                ]
                audio_path = str(audio_files[0]) if audio_files else None

                return {
                    "video_id": video_id,
                    "title": metadata.get("title", "Unknown"),
                    "chunks": len(chunks),
                    "audio_path": audio_path,
                    "transcript_path": str(TRANSCRIPT_DIR / f"{video_id}.json"),
                    "already_processed": True,
                }

        # ------------------------------------------
        # 1. Download audio
        # ------------------------------------------

        print("\n[1/5] Downloading audio...")

        metadata = download_audio(
            video_url=video_url,
            video_id=video_id,
        )

        audio_files = list(
            AUDIO_DIR.glob(f"{video_id}.*")
        )

        audio_files = [
            path
            for path in audio_files
            if path.suffix.lower() != ".json"
        ]

        if not audio_files:

            raise FileNotFoundError(
                f"Audio file not found for video: "
                f"{video_id}"
            )

        audio_path = audio_files[0]

        print(
            f"Audio found: {audio_path}"
        )

        # ------------------------------------------
        # 2. Transcribe
        # ------------------------------------------

        print(
            "\n[2/5] Transcribing audio..."
        )

        transcribe_audio(
            audio_path=str(audio_path),
            video_id=video_id,
            model_size=WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )

        transcript_path = (
            TRANSCRIPT_DIR
            / f"{video_id}.json"
        )

        # ------------------------------------------
        # 3. Create chunks
        # ------------------------------------------

        print(
            "\n[3/5] Creating chunks..."
        )

        chunks = create_chunks(
            transcript_path=str(
                transcript_path
            ),
            video_id=video_id,
        )

        # ------------------------------------------
        # 4. Generate embeddings
        # ------------------------------------------

        print(
            "\n[4/5] Creating embeddings..."
        )

        texts = [
            chunk["chunk_text"]
            for chunk in chunks
        ]

        embeddings = (
            self.embedder.embed_documents(
                texts
            )
        )

        # ------------------------------------------
        # 5. Index
        # ------------------------------------------

        print(
            "\n[5/5] Indexing into ChromaDB..."
        )

        self.vector_store.add_chunks(
            chunks=chunks,
            embeddings=embeddings,
            video_metadata=metadata,
        )

        # ------------------------------------------
        # Complete
        # ------------------------------------------

        print(
            "\n" + "=" * 60
        )

        print(
            "PIPELINE COMPLETE"
        )

        print(
            "=" * 60
        )

        print(
            f"Video: {metadata['title']}"
        )

        print(
            f"Chunks indexed: {len(chunks)}"
        )

        return {
            "video_id": video_id,
            "title": metadata["title"],
            "chunks": len(chunks),
            "audio_path": str(audio_path),
            "transcript_path": str(
                transcript_path
            ),
            "already_processed": False,
        }
    def process_url(self, url: str) -> dict:
        """
        Process either a single YouTube video
        or every video in a YouTube playlist.
        """

        print("\n" + "=" * 60)
        print("YOUTUBE RAG URL PROCESSOR")
        print("=" * 60)

        print("\nInspecting YouTube URL...")

        info = inspect_youtube_url(url)

        # ------------------------------------------
        # Single video
        # ------------------------------------------

        if info["type"] == "video":

            print(
                f"\nSingle video detected:"
                f"\n{info['title']}"
            )

            result = self.process_video(
                video_url=info["url"],
                video_id=info["video_id"],
            )

            return {
                "type": "video",
                "processed": 1,
                "results": [result],
            }

        # ------------------------------------------
        # Playlist
        # ------------------------------------------

        if info["type"] == "playlist":

            videos = info["videos"]

            print(
                f"\nPlaylist detected:"
                f"\n{info['title']}"
            )

            print(
                f"Videos found: {len(videos)}"
            )

            results = []

            for index, video in enumerate(
                videos,
                start=1,
            ):

                print(
                    "\n" + "=" * 60
                )

                print(
                    f"PLAYLIST VIDEO "
                    f"{index}/{len(videos)}"
                )

                print(
                    f"Title: {video['title']}"
                )

                print(
                    f"Video ID: {video['video_id']}"
                )

                print(
                    "=" * 60
                )

                try:

                    result = self.process_video(
                        video_url=video["url"],
                        video_id=video["video_id"],
                    )

                    results.append(result)

                except Exception as e:

                    print(
                        f"\nERROR processing "
                        f"{video['video_id']}: {e}"
                    )

                    results.append(
                        {
                            "video_id": video["video_id"],
                            "title": video["title"],
                            "error": str(e),
                        }
                    )

            successful = [
                result
                for result in results
                if "error" not in result
            ]

            failed = [
                result
                for result in results
                if "error" in result
            ]

            print(
                "\n" + "=" * 60
            )

            print(
                "PLAYLIST PROCESSING COMPLETE"
            )

            print(
                "=" * 60
            )

            print(
                f"Playlist: {info['title']}"
            )

            print(
                f"Videos found: {len(videos)}"
            )

            print(
                f"Successfully processed: "
                f"{len(successful)}"
            )

            print(
                f"Failed: {len(failed)}"
            )

            return {
                "type": "playlist",
                "playlist_id": info["id"],
                "playlist_title": info["title"],
                "videos_found": len(videos),
                "processed": len(successful),
                "failed": len(failed),
                "results": results,
            }

        raise ValueError(
            f"Unsupported YouTube URL type: "
            f"{info.get('type')}"
        )