from src.embedder import Embedder
from src.vector_store import VectorStore
from src.reranker import Reranker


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
    ) -> dict:
        """
        Hybrid retrieval pipeline:

        1. Semantic retrieval from ChromaDB
        2. Retrieve a larger candidate pool
        3. CrossEncoder reranking
        4. Return the best top_k chunks
        """

        # --------------------------------------------------
        # 1. Query embedding
        # --------------------------------------------------

        query_embedding = self.embedder.embed_query(
            query
        )

        # --------------------------------------------------
        # 2. Retrieve candidate pool
        # --------------------------------------------------

        candidate_k = max(
            top_k * 2,
            10,
        )

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=candidate_k,
            video_id=video_id,
        )

        if not results["documents"]:
            return results

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        if not documents:
            return results

        # --------------------------------------------------
        # 3. CrossEncoder reranking
        # --------------------------------------------------

        reranked = self.reranker.rerank(
            query=query,
            documents=documents,
            top_k=top_k,
        )

        # --------------------------------------------------
        # 4. Rebuild Chroma-style result
        # --------------------------------------------------

        ranked_documents = []
        ranked_metadatas = []
        ranked_distances = []
        reranker_scores = []

        for item in reranked:

            document = item["document"]

            # Find original document index
            index = documents.index(
                document
            )

            ranked_documents.append(
                document
            )

            ranked_metadatas.append(
                metadatas[index]
            )

            ranked_distances.append(
                distances[index]
            )

            reranker_scores.append(
                item["score"]
            )

        results["documents"] = [
            ranked_documents
        ]

        results["metadatas"] = [
            ranked_metadatas
        ]

        results["distances"] = [
            ranked_distances
        ]

        results["reranker_scores"] = [
            reranker_scores
        ]

        return results

    @staticmethod
    def format_sources(
        results: dict,
    ) -> list[dict]:
        """
        Convert retrieval results into UI-friendly
        timestamped source information.
        """

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        reranker_scores = results.get(
            "reranker_scores",
            [[]],
        )[0]

        sources = []

        for index, (
            document,
            metadata,
            distance,
        ) in enumerate(
            zip(
                documents,
                metadatas,
                distances,
            )
        ):

            start_time = float(
                metadata["start_time"]
            )

            minutes = int(
                start_time // 60
            )

            seconds = int(
                start_time % 60
            )

            timestamp = (
                f"{minutes:02d}:{seconds:02d}"
            )

            video_url = metadata[
                "video_url"
            ]

            separator = (
                "&"
                if "?" in video_url
                else "?"
            )

            timestamp_url = (
                f"{video_url}"
                f"{separator}"
                f"t={int(start_time)}s"
            )

            source = {
                "text": document,
                "metadata": metadata,
                "distance": distance,
                "timestamp": timestamp,
                "timestamp_url": timestamp_url,
            }

            if index < len(
                reranker_scores
            ):
                source[
                    "reranker_score"
                ] = reranker_scores[index]

            sources.append(source)

        return sources