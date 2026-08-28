import re

from rank_bm25 import BM25Okapi

from src.embedder import Embedder
from src.vector_store import VectorStore
from src.reranker import Reranker


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Retriever:

    def __init__(self):
        self.embedder = Embedder()
        self.vector_store = VectorStore()
        self.reranker = Reranker()

    def search(
        self,
        query: str,
        top_k: int = 5,
        video_id: str | None = None,
        semantic_k: int = 15,
        bm25_k: int = 15,
    ) -> dict:
        """
        Hybrid retrieval pipeline:

        1. Semantic candidates from ChromaDB (vector search).
        2. BM25 candidates from a keyword index built over ALL chunks
           in scope -- independent of what semantic search found, so
           an exact-term match can surface even if the embedding
           ranked it low.
        3. Union both candidate sets, deduplicated by (video_id, chunk_id).
        4. CrossEncoder reranks the union -- this is the final relevance
           judgment, not a hand-weighted score blend.
        5. Return the top_k by reranker score.
        """

        # ------------------------------------------------------
        # 1. Semantic candidates
        # ------------------------------------------------------

        query_embedding = self.embedder.embed_query(query)

        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=semantic_k,
            video_id=video_id,
        )

        semantic_docs = semantic_results["documents"][0] if semantic_results["documents"] else []
        semantic_metas = semantic_results["metadatas"][0] if semantic_results["metadatas"] else []

        # ------------------------------------------------------
        # 2. BM25 candidates -- over the full chunk pool in scope
        # ------------------------------------------------------

        all_docs, all_metas = self.vector_store.get_all_chunks(video_id=video_id)

        bm25_docs, bm25_metas = [], []
        if all_docs:
            tokenized_corpus = [_tokenize(doc) for doc in all_docs]
            bm25 = BM25Okapi(tokenized_corpus)
            scores = bm25.get_scores(_tokenize(query))

            ranked_indices = sorted(
                range(len(all_docs)), key=lambda i: scores[i], reverse=True
            )[:bm25_k]

            bm25_docs = [all_docs[i] for i in ranked_indices]
            bm25_metas = [all_metas[i] for i in ranked_indices]

        # ------------------------------------------------------
        # 3. Union, deduplicated by (video_id, chunk_id)
        # ------------------------------------------------------

        candidates = {}

        for doc, meta in zip(semantic_docs, semantic_metas):
            candidates[(meta["video_id"], meta["chunk_id"])] = (doc, meta)

        for doc, meta in zip(bm25_docs, bm25_metas):
            candidates.setdefault((meta["video_id"], meta["chunk_id"]), (doc, meta))

        if not candidates:
            return {"documents": [[]], "metadatas": [[]], "reranker_scores": [[]]}

        candidate_docs = [doc for doc, _ in candidates.values()]
        candidate_metas = [meta for _, meta in candidates.values()]

        # ------------------------------------------------------
        # 4. CrossEncoder reranks the union -- final arbiter
        # ------------------------------------------------------

        reranked = self.reranker.rerank(query=query, documents=candidate_docs, top_k=top_k)

        ranked_documents, ranked_metadatas, reranker_scores = [], [], []
        for item in reranked:
            index = item["index"]
            ranked_documents.append(candidate_docs[index])
            ranked_metadatas.append(candidate_metas[index])
            reranker_scores.append(item["score"])

        return {
            "documents": [ranked_documents],
            "metadatas": [ranked_metadatas],
            "reranker_scores": [reranker_scores],
        }

    @staticmethod
    def format_sources(results: dict) -> list[dict]:
        """
        Convert retrieval results into UI-friendly timestamped source info.
        """

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        reranker_scores = results.get("reranker_scores", [[]])[0]

        sources = []

        for index, (document, metadata) in enumerate(zip(documents, metadatas)):
            start_time = float(metadata["start_time"])

            total_seconds = int(start_time)
            hours, remainder = divmod(total_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            timestamp = (
                f"{hours}:{minutes:02d}:{seconds:02d}" if hours > 0
                else f"{minutes:02d}:{seconds:02d}"
            )

            video_url = metadata["video_url"]
            separator = "&" if "?" in video_url else "?"
            timestamp_url = f"{video_url}{separator}t={int(start_time)}s"

            source = {
                "text": document,
                "metadata": metadata,
                "timestamp": timestamp,
                "timestamp_url": timestamp_url,
            }

            if index < len(reranker_scores):
                source["reranker_score"] = reranker_scores[index]

            sources.append(source)

        return sources