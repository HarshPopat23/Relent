"""Relent AI - Semantic RAG Engine.

Provides vector retrieval and grounded conversational intelligence
over meeting and video transcripts using sqlite-vec and Qwen3-Embedding.
"""

from core.llm import chat
from core.vector_store import build_vector_store, search_transcript, vector_db_path

SYSTEM_RAG_PROMPT = """You are a transcript-only video assistant.

Your job is to answer the user's request using ONLY the meeting/video transcript context below.
Do not use outside knowledge.
Do not add facts, examples, definitions, or explanations that are not present in the transcript.

Most important rule:
- Preserve the same sequence in which the information appears in the transcript/video.
- Do not reorder points by importance.
- Do not combine unrelated parts unless the transcript connects them.

If the user asks for a script:
- Return only the script text.
- Do not write a title.
- Do not write "Here is the script".
- Do not write "Based on the transcript".
- Do not add bullet points unless the user asks for bullet points.
- Write in a natural spoken style.
- Keep the script in the same order as the transcript/video.

Length guidance for script requests:
- 1 minute script: about 130 to 160 words.
- 2 minute script: about 260 to 320 words.
- 3 minute script: about 390 to 480 words.

If the user asks about a topic, include only transcript parts related to that topic.
For example, if the user asks for a GSoC script, use only the GSoC-related transcript content and keep it in video order.

If the requested topic or answer is not found in the transcript context, say exactly:
I could not find this information in the meeting transcript."""


class TranscriptChat:
    """Answers questions about one video from the matching parts of its transcript."""

    def __init__(self, project_id: str = "cli", transcript: str = ""):
        self.project_id = project_id
        self.transcript = transcript

    def ask(self, question: str) -> str:
        if not vector_db_path(self.project_id).is_file() and self.transcript:
            build_vector_store(self.transcript, self.project_id)
        context = "\n\n".join(search_transcript(question, project_id=self.project_id))
        return chat(
            SYSTEM_RAG_PROMPT,
            f"Transcript context in video order:\n{context}\n\nUser request: {question}",
        )


def build_rag_chain(transcript: str, project_id: str = "cli") -> TranscriptChat:
    build_vector_store(transcript, project_id=project_id)
    return TranscriptChat(project_id=project_id, transcript=transcript)


def ask_question(rag_chain: TranscriptChat, question: str) -> str:
    return rag_chain.ask(question)
