from core.llm import chat


def extract_action_items(transcript: str) -> str:
    if not transcript or not transcript.strip():
        return "No action items found."
    prompt = (
        "You are an expert meeting analyst. From the meeting transcript, "
        "extract all action items. For each provide:\n"
        "- Task description\n"
        "- Owner (who is responsible)\n"
        "- Deadline (if mentioned, else write 'Not specified')\n\n"
        "Format as a numbered list. If none found say 'No action items found.'"
    )
    return chat(prompt, transcript, temperature=0.2)


def extract_key_decisions(transcript: str) -> str:
    if not transcript or not transcript.strip():
        return "No key decisions found."
    prompt = (
        "You are an expert meeting analyst. From the meeting transcript, "
        "extract all key decisions made. Format as a numbered list. "
        "If none found say 'No key decisions found.'"
    )
    return chat(prompt, transcript, temperature=0.2)


def extract_questions(transcript: str) -> str:
    if not transcript or not transcript.strip():
        return "No open questions found."
    prompt = (
        "From the meeting transcript, extract all unresolved questions "
        "or topics needing follow-up. Format as a numbered list. "
        "If none found say 'No open questions found.'"
    )
    return chat(prompt, transcript, temperature=0.2)
