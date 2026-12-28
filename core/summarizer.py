"""Relent AI - Map-reduce video summarizer.

Generates summaries, titles and subtitles from transcript text.
"""

from core.llm import chat
from utils.text import split_text

MAP_PROMPT = "You are an expert video summarizer. Summarize the following section of the video into concise bullet points while preserving important decisions, action items, and discussions."

MAP_WORDS = 130
# About 2,000 tokens. Ollama often has room for only 4,096, and the answer needs room too.
REDUCE_CHARACTERS = 8000
GROUP_PROMPT = "You are an expert video summarizer. Combine these notes about one part of a video into concise bullet points. Keep important decisions, action items, names and numbers."

REDUCE_PROMPT = """You are an expert video summarizer. This video is NOT necessarily a meeting —
it could be a tutorial, a case study, a review, a talk, a vlog, a news breakdown, or anything else.

Combine the following partial summaries into one final summary of the video.

Rules:
- Start with a short "Overview" section (2-4 sentences) describing what the video is about.
- Then choose 2-4 section headings that actually fit THIS video's content — do not force
  generic meeting headers like "Decisions Made" or "Action Items" onto content that isn't
  a meeting. For example: a tutorial might use "Steps Covered" / "Tools Used"; a case study
  might use "Key Points" / "Data & Examples"; a review might use "Pros" / "Cons" / "Verdict";
  a talk might use "Main Arguments" / "Examples Given". Pick whatever headings genuinely
  match what's actually in the video.
- End with a "Key Takeaways" section (bullet points).
- Keep it clear, concise, and well-structured. Do not invent headings with no real content
  behind them — only include a section if the video actually covers that kind of content.
"""

TITLE_PROMPT = (
    "Based on the video transcript, generate a short, catchy title that "
    "reflects what the video is actually about. "
    "The title should be at most 8 words. Return only the title and nothing else."
)

SUBTITLE_PROMPT = (
    "Based on the video transcript, write ONE short subtitle line (max 20 words) "
    "that describes what this specific video covers. Do not repeat the title "
    "verbatim — add context (e.g. what topic, what angle, what the viewer will learn). "
    "Return only the subtitle line and nothing else."
)


def split_transcript(transcript: str) -> list[str]:
    """Split a long transcript into parts for map-reduce summarization."""
    return split_text(transcript, size=3000, overlap=200)


def _in_twos(parts: list[str]) -> list[str]:
    """Join neighbours, so that every round has fewer parts."""
    return ["\n\n".join(parts[n : n + 2]) for n in range(0, len(parts), 2)]


def summarize(transcript: str) -> str:
    """Summarize each part, then combine the parts into one summary."""
    if not transcript or not transcript.strip():
        return "No transcript content available to summarize."
    parts = split_transcript(transcript)
    # A short transcript fits in one call, so summarizing it twice only adds time and mistakes.
    if len(parts) > 1:
        short = f" Use at most {MAP_WORDS} words."
        parts = [chat(MAP_PROMPT + short, part) for part in parts]
        # The notes of a long video do not fit in one request, so they are combined in groups.
        while len(parts) > 1 and sum(map(len, parts)) > REDUCE_CHARACTERS:
            groups = split_text("\n\n".join(parts), size=REDUCE_CHARACTERS, overlap=0)
            # Stop when the model does not make the notes shorter.
            if len(groups) >= len(parts):
                groups = _in_twos(parts)
            parts = [chat(GROUP_PROMPT + short, group) for group in groups]
    limit = min(500, max(40, len(transcript.split()) // 3))
    length_rule = f"- Use at most {limit} words. Skip a section rather than pad it.\n"
    return chat(REDUCE_PROMPT + length_rule, "\n\n".join(parts))


def generate_title(transcript: str) -> str:
    """Generate a concise title from the transcript or a summary of it."""
    if not transcript or not transcript.strip():
        return "Untitled Video"
    return chat(TITLE_PROMPT, transcript[:2000]).strip('"').strip("'")


def about(name: str, summary: str) -> str:
    """The name and the start of the summary in one line, so the AI knows who is speaking."""
    lines = [line.strip(" #*-") for line in (summary or "").splitlines()]
    text = " ".join(line.replace("**", "") for line in lines if line and line != "Overview")
    if len(text) > 400:
        text = text[:400].rsplit(" ", 1)[0] + "..."
    return f"{name}. {text}".strip() if text else name


def generate_subtitle(transcript: str) -> str:
    """Generate a one-line description of the video."""
    if not transcript or not transcript.strip():
        return "No description available"
    return chat(SUBTITLE_PROMPT, transcript[:2000]).strip('"').strip("'")
