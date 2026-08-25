from rank_bm25 import BM25Okapi

from src.embedder import Embedder
from src.vector_store import VectorStore

DEFAULT_MAX_DISTANCE = 1.93
class HybridRetriever:

    def __init__(self):
        self.embedder = Embedder()
        self.vector_store = VectorStore()

    def search(
        self,
        query: str,
        top_k: int = 5,
        video_id: str | None = None,
    ) -> dict:

        # ------------------------------------------
        # 1. Semantic retrieval
        # ------------------------------------------

        query_embedding = self.embedder.embed_query(
            query
        )

        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=10,
            video_id=video_id,
        )

        if not semantic_results["documents"]:
            return semantic_results

        documents = semantic_results["documents"][0]
        metadatas = semantic_results["metadatas"][0]
        distances = semantic_results["distances"][0]

        if not documents:
            return semantic_results

        # ------------------------------------------
        # 2. BM25 keyword retrieval
        # ------------------------------------------

        tokenized_documents = [
            document.lower().split()
            for document in documents
        ]

        bm25 = BM25Okapi(
            tokenized_documents
        )

        query_tokens = query.lower().split()

        bm25_scores = bm25.get_scores(
            query_tokens
        )

        # ------------------------------------------
        # 3. Normalize semantic scores
        #
        # Lower distance = better.
        # Convert distance into similarity.
        # ------------------------------------------

        semantic_scores = [
            1 / (1 + distance)
            for distance in distances
        ]

        # ------------------------------------------
        # 4. Normalize BM25 scores
        # ------------------------------------------

        max_bm25 = max(
            bm25_scores
        ) if bm25_scores.any() else 0

        if max_bm25 > 0:

            normalized_bm25 = [
                score / max_bm25
                for score in bm25_scores
            ]

        else:

            normalized_bm25 = [
                0.0
                for _ in bm25_scores
            ]

        # ------------------------------------------
        # 5. Combine scores
        # ------------------------------------------

        combined = []

        for index in range(
            len(documents)
        ):

            hybrid_score = (
                0.7 * semantic_scores[index]
                +
                0.3 * normalized_bm25[index]
            )

            combined.append(
                (
                    hybrid_score,
                    documents[index],
                    metadatas[index],
                    distances[index],
                )
            )

        # ------------------------------------------
        # 6. Sort by hybrid score
        # ------------------------------------------

        combined.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        # Remove weak semantic matches
        combined = [
            item
            for item in combined
            if item[3] <= DEFAULT_MAX_DISTANCE
        ]

        # ------------------------------------------
        # 7. Return best chunks
        # ------------------------------------------

        selected = combined[:top_k]

        return {
            "documents": [
                [
                    item[1]
                    for item in selected
                ]
            ],
            "metadatas": [
                [
                    item[2]
                    for item in selected
                ]
            ],
            "distances": [
                [
                    item[3]
                    for item in selected
                ]
            ],
        }