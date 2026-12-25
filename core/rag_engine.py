"""Relent AI - Semantic RAG Engine.

Provides vector retrieval and grounded conversational intelligence
over meeting and video transcripts using Chroma and Ollama.
"""

from core.llm import chat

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

    def __init__(self, retriever):
        self._retriever = retriever

    def ask(self, question: str) -> str:
        context = "\n\n".join(doc.page_content for doc in self._retriever.invoke(question))
        return chat(
            SYSTEM_RAG_PROMPT,
            f"Transcript context in video order:\n{context}\n\nUser request: {question}",
        )


def build_rag_chain(transcript: str) -> TranscriptChat:
    from core.vector_store import build_vector_store, get_retriever

    return TranscriptChat(get_retriever(build_vector_store(transcript), k=4))


def ask_question(rag_chain: TranscriptChat, question: str) -> str:
    return rag_chain.ask(question)
