from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:

    def __init__(self):
        print(
            f"Loading reranker model: {MODEL_NAME}"
        )

        self.model = CrossEncoder(
            MODEL_NAME
        )

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
    ) -> list[dict]:
        """
        Rerank retrieved documents using a
        CrossEncoder.

        Higher score = better relevance.
        """

        if not documents:
            return []

        pairs = [
            (query, document)
            for document in documents
        ]

        scores = self.model.predict(
            pairs
        )

        ranked = sorted(
            zip(documents, scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )

        results = []

        for document, score in ranked[:top_k]:

            results.append(
                {
                    "document": document,
                    "score": float(score),
                }
            )

        return results