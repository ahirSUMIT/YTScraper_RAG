import streamlit as st

from src.youtube import inspect_youtube_url
from src.pipeline import YouTubeRAGPipeline
from src.retriever import Retriever
from src.llm import LLM

@st.cache_resource
def get_pipeline():
    return YouTubeRAGPipeline()


@st.cache_resource
def get_retriever():
    return Retriever()


@st.cache_resource
def get_llm():
    return LLM()


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="YouTube RAG",
    page_icon="🎥",
    layout="wide",
)


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "videos" not in st.session_state:
    st.session_state.videos = []

if "selected_video_id" not in st.session_state:
    st.session_state.selected_video_id = None


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("🎥 YouTube RAG")

st.caption(
    "Ingest YouTube videos or playlists and ask "
    "questions about them."
)


# --------------------------------------------------
# Add YouTube Content
# --------------------------------------------------

st.header("📥 Add YouTube Content")

youtube_url = st.text_input(
    "YouTube Video or Playlist URL",
    placeholder="https://www.youtube.com/watch?v=...",
)


if st.button(
    "➕ Add Content",
    type="primary",
):

    if not youtube_url.strip():

        st.warning(
            "Please enter a YouTube URL."
        )

    else:

        try:

            with st.spinner(
                "Inspecting YouTube URL..."
            ):

                info = inspect_youtube_url(
                    youtube_url.strip()
                )

            # --------------------------------------
            # Single video
            # --------------------------------------

            if info["type"] == "video":

                with st.spinner(
                    "Processing video..."
                ):

                    pipeline = get_pipeline()

                    result = pipeline.process_video(
                        video_url=info["url"],
                        video_id=info["video_id"],
                    )

                video = {
                    "video_id": result["video_id"],
                    "title": result["title"],
                    "url": info["url"],
                }

                # Avoid duplicates
                existing_ids = {
                    v["video_id"]
                    for v in st.session_state.videos
                }

                if video["video_id"] not in existing_ids:

                    st.session_state.videos.append(
                        video
                    )

                st.session_state.selected_video_id = (
                    video["video_id"]
                )

                st.success(
                    f"Ready: {video['title']}"
                )

            # --------------------------------------
            # Playlist
            # --------------------------------------

            elif info["type"] == "playlist":

                st.info(
                    f"Playlist detected: "
                    f"{info['title']}"
                )

                processed_count = 0

                progress = st.progress(
                    0
                )

                videos = info.get(
                    "videos",
                    []
                )

                total = len(videos)

                pipeline = get_pipeline()

                for index, video_info in enumerate(
                    videos
                ):

                    with st.spinner(
                        f"Processing "
                        f"{index + 1}/{total}: "
                        f"{video_info['title']}"
                    ):

                        result = (
                            pipeline.process_video(
                                video_url=video_info["url"],
                                video_id=video_info[
                                    "video_id"
                                ],
                            )
                        )

                    video = {
                        "video_id": result[
                            "video_id"
                        ],
                        "title": result[
                            "title"
                        ],
                        "url": video_info[
                            "url"
                        ],
                    }

                    existing_ids = {
                        v["video_id"]
                        for v in (
                            st.session_state.videos
                        )
                    }

                    if (
                        video["video_id"]
                        not in existing_ids
                    ):

                        st.session_state.videos.append(
                            video
                        )

                    processed_count += 1

                    if total:
                        progress.progress(
                            processed_count / total
                        )

                if videos:

                    st.session_state.selected_video_id = (
                        videos[0]["video_id"]
                    )

                st.success(
                    f"Processed {processed_count} "
                    f"video(s) from playlist."
                )

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )


# --------------------------------------------------
# Knowledge Base
# --------------------------------------------------

st.divider()

st.header("📚 Knowledge Base")

if st.session_state.videos:

    video_options = {
        video["title"]: video["video_id"]
        for video in st.session_state.videos
    }

    selected_title = st.selectbox(
        "Select the video you want to ask about",
        options=list(video_options.keys()),
        index=next(
            (
                i
                for i, video in enumerate(
                    st.session_state.videos
                )
                if video["video_id"]
                == st.session_state.selected_video_id
            ),
            0,
        ),
    )

    st.session_state.selected_video_id = (
        video_options[selected_title]
    )
    retrieval_mode = st.radio(
        "Retrieval mode",
        [
            "Selected Video",
            "All Videos",
        ],
        horizontal=True,
    )

    selected_video = next(
        video
        for video in st.session_state.videos
        if video["video_id"]
        == st.session_state.selected_video_id
    )

    st.success(
        f"Selected video: {selected_video['title']}"
    )

else:

    st.info(
        "Add a YouTube video or playlist above "
        "to create your knowledge base."
    )


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ RAG Configuration")

    st.write("**LLM**")
    st.code("openai/gpt-oss-120b")

    st.write("**Embedding Model**")
    st.code("all-MiniLM-L6-v2")

    st.write("**Vector Database**")
    st.code("ChromaDB")

    st.write("**Retriever**")
    st.code("Hybrid: Semantic + BM25 + CrossEncoder rerank")


# --------------------------------------------------
# Ask Question
# --------------------------------------------------

st.divider()

st.header("💬 Ask a Question")

question = st.text_input(
    "What do you want to know?",
    placeholder="Example: What is a perceptron?",
)


if st.button(
    "🔍 Ask",
    type="primary",
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    elif not st.session_state.videos:

        st.warning(
            "Please add a YouTube video first."
        )

    elif not st.session_state.selected_video_id:

        st.warning(
            "Please select a video first."
        )

    else:

        try:

            # --------------------------------------
            # Retrieval
            # --------------------------------------

            with st.spinner(
                "Searching the selected video..."
            ):
                retriever = get_retriever()
                if retrieval_mode == "Selected Video":

                    video_id = (
                        st.session_state
                        .selected_video_id
                    )

                else:

                    video_id = None


                results = retriever.search(
                    query=question.strip(),
                    top_k=5,
                    video_id=video_id,
                )

            # --------------------------------------
            # No results
            # --------------------------------------

            if not results["documents"][0]:

                st.warning(
                    "The selected video does not "
                    "contain enough relevant information "
                    "to answer this question."
                )

            else:

                sources = (
                    Retriever.format_sources(
                        results
                    )
                )

                # ----------------------------------
                # LLM
                # ----------------------------------

                with st.spinner(
                    "Generating answer..."
                ):

                    llm = get_llm()

                    answer = llm.generate_answer(
                        question=question.strip(),
                        results=results,
                    )

                # ----------------------------------
                # Answer
                # ----------------------------------

                st.subheader("💡 Answer")

                st.write(answer)

                # ----------------------------------
                # Sources
                # ----------------------------------

                st.subheader("📚 Sources")

                for source in sources:

                    metadata = source[
                        "metadata"
                    ]

                    st.markdown(
                        f"### 🎥 "
                        f"{metadata['title']}"
                    )

                    st.write(
                        f"⏱ Timestamp: "
                        f"`{source['timestamp']}`"
                    )

                    st.markdown(
                        f"[▶ Watch at "
                        f"{source['timestamp']}]"
                        f"({source['timestamp_url']})"
                    )

                    st.caption(
                        f"Relevance score: "
                        f"{source.get('reranker_score', 0):.4f}"
                    )
                    with st.expander("Show retrieved text"):
                        st.write(source["text"])                  

                    st.divider()

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )