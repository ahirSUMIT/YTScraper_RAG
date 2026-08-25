# 🎥 YTScraper_RAG

### YouTube Video & Playlist → Intelligent RAG Assistant

> A production-style Retrieval-Augmented Generation (RAG) application that transforms YouTube videos and playlists into a searchable knowledge base and provides grounded answers with clickable timestamped sources.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20DB-FF6F00?style=for-the-badge)](https://www.trychroma.com/)
[![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Groq](https://img.shields.io/badge/Groq-LLM-F55036?style=for-the-badge)](https://groq.com/)
[![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9?style=for-the-badge)](https://docs.astral.sh/uv/)

---

## 📌 Overview

**YTScraper_RAG** allows users to provide a YouTube video or playlist and interact with its content using natural-language questions.

Instead of manually watching an entire video to find a specific piece of information, the application:

1. Downloads the video's audio.
2. Transcribes the audio using Faster-Whisper.
3. Preserves timestamps during transcription.
4. Splits the transcript into searchable chunks.
5. Generates semantic embeddings.
6. Stores the embeddings in ChromaDB.
7. Retrieves relevant chunks for a user's question.
8. Reranks the retrieved candidates using a CrossEncoder.
9. Generates a grounded answer using a Groq-powered LLM.
10. Provides clickable YouTube timestamps so users can verify the source.

The result is a **YouTube-native RAG system** that connects AI-generated answers directly back to the original video content.

---

# ✨ Features

### 🎥 YouTube Ingestion
- Supports YouTube videos.
- Supports YouTube playlists.
- Automatically downloads audio.
- Avoids unnecessary re-processing of already indexed videos.

### 🎙️ Automatic Transcription
- Uses `faster-whisper`.
- Produces timestamp-aware transcripts.
- CPU-compatible using `int8`.
- GPU/CUDA support can be configured separately.

### 🧩 Intelligent Chunking
- Splits transcripts into retrieval-friendly chunks.
- Preserves start and end timestamps.
- Keeps source metadata attached to every chunk.

### 🧠 Semantic Retrieval
- Uses `all-MiniLM-L6-v2` for embeddings.
- Stores vectors in persistent ChromaDB.
- Supports video-specific retrieval.
- Supports searching across all indexed videos.

### 🎯 CrossEncoder Reranking
Initial vector retrieval is followed by a second-stage CrossEncoder reranker:

```text
Question
   ↓
Vector Search
   ↓
Candidate Chunks
   ↓
CrossEncoder
   ↓
Reranked Chunks