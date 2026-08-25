import os

from dotenv import load_dotenv
from groq import Groq


load_dotenv()


MODEL_NAME = "openai/gpt-oss-120b"


class LLM:

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Add it to your .env file."
            )

        self.client = Groq(
            api_key=api_key
        )

    def generate_answer(
        self,
        question: str,
        results: dict,
    ) -> str:

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        context_parts = []

        for document, metadata in zip(
            documents,
            metadatas,
        ):

            context_parts.append(
                f"""
SOURCE:
Title: {metadata['title']}
Video ID: {metadata['video_id']}
Start: {metadata['start_time']} seconds
End: {metadata['end_time']} seconds

Transcript:
{document}
"""
            )

        context = "\n".join(context_parts)

        prompt = f"""
        You are a YouTube RAG assistant.

        Your job is to answer the user's question using the
        retrieved transcript context.

        IMPORTANT:

        - Use the retrieved context as the primary source.
        - The transcript may contain speech-to-text errors,
        misspellings, broken words, or mixed languages.
        - If a person's name, technical term, or concept appears
        clearly in the transcript, use nearby context to determine
        what the video says about it.
        - You may make a reasonable contextual inference when the
        relationship is clearly supported by the retrieved text.
        - Do NOT introduce unrelated outside facts.
        - Do NOT invent details that are not supported by the context.
        - If the context genuinely provides no useful information,
        say that the information was not found.

        For questions such as "Who is X?", look for:
        - X's role
        - X's work
        - X's contribution
        - what the video says X did
        - concepts or projects directly associated with X

        USER QUESTION:
        {question}

        RETRIEVED TRANSCRIPT CONTEXT:
        {context}

        Answer clearly and concisely.
        """

        response = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            temperature=0.2,
        )

        return response.choices[0].message.content