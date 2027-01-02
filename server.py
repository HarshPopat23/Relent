import asyncio
import os
import re
import shutil
import socket
import subprocess
import sys
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from urllib.parse import quote, urlsplit
from uuid import uuid4

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from core import (
    caption_plan,
    cleanup,
    color,
    color_chat,
    corrections,
    finder,
    judge,
    meaning,
    poster,
    spotlight,
    vector_store,
    vision,
    voices,
    wordcheck,
    zoom,
    zoom_chat,
)
from core.captions import FONT_FILE
from core.edges import clip_versions
from core.edit_chat import is_command, plan_edits
from core.llm import LLM_BASE_URL, LLM_FALLBACK_MODEL, LLM_MODEL, _is_local
from core.projects import JobCancelled, JobRunner, StaleEdit, Store, now
from core.rag_engine import TranscriptChat, ask_question
from core.review import (
    apply_accepted,
    choose_version,
    clip_with_versions,
    heard,
    is_clip,
    leftovers,
    line_range,
    make_proposal,
    mark_leftovers,
    move_edges,
    repair_clip,
    warnings,
    word_checks,
)
from core.script_generator import (
    ReelSelectionError,
    _parse_target_seconds,
    build_script_text,
    describe_range,
    select_segments_with_info,
)
from core.speaker import read_sound
from core.summarizer import about
from core.thoughts import also_kept
from core.timeline import (
    CAPTION_COLORS,
    CAPTION_STYLES,
    ZOOM_KINDS,
    EditError,
    apply_op,
    lines_in,
    new_timeline,
    output_words,
    part_of,
    total_frames,
)
from core.timeline import seconds as timeline_seconds
from core.timeline_export import to_fcpxml, to_srt, to_xml
from core.transcriber import SPEECH_MODEL
from core.video_clipper import (
    REEL_DIR,
    Boxes,
    caption_boxes,
    kept_ranges,
    plan_captions,
    render_timeline,
)
from main import run_pipeline
from utils.audio_processor import AUDIO_ONLY_EXTS, DOWNLOAD_DIR
from utils.ffmpeg import (
    MediaError,
    ffmpeg_path,
    frame_rate,
    media_info,
    run_ffmpeg_on_video,
)
from utils.youtube import youtube_url

PROJECT_ID_RE = re.compile(r"^[a-z0-9]{1,40}$")
ACTIVE_JOB_STATUSES = {"waiting", "running", "cancelling"}

VIDEO_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}
UPLOAD_CHUNK_BYTES = 1024 * 1024
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "4096"))
MAX_PROJECT_NAME = 120
MAX_FINE_KEYS = 300
MAX_CLIP_REQUEST = 500
PREVIEW_SECONDS = 5
# What the user picks and moves in a clip is kept in the database of this computer.
SAVE_CHOICES = os.getenv("SAVE_CHOICES", "").strip().lower() not in ("false", "0", "no", "off")
# One run of the meaning check. The app starts the next one when more places are waiting, so
# another job does not have to wait for all of them.
MAX_QUESTIONS = 12
MAX_RENDER_QUESTIONS = 60


def _valid_id(value: str) -> bool:
    return bool(value and PROJECT_ID_RE.fullmatch(value))


def clean_pdf_text(text: str) -> str:
    """Make text safe for ReportLab Paragraph rendering."""
    if text is None:
        return ""
    safe = (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )
    return safe.encode("latin-1", "replace").decode("latin-1")


def add_pdf_section(elements, styles, heading: str, content: str) -> None:
    elements.append(Paragraph(clean_pdf_text(heading), styles["Heading2"]))
    elements.append(Spacer(1, 8))
    elements.append(Paragraph(clean_pdf_text(content), styles["BodyText"]))
    elements.append(Spacer(1, 14))


def build_meeting_pdf(result: dict, chat_history: list[dict]) -> bytes:
    buffer = BytesIO()
    try:
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36,
        )
        styles = getSampleStyleSheet()
        elements = []

        elements.append(Paragraph("AI Video Intelligence Report", styles["Title"]))
        elements.append(Spacer(1, 16))

        add_pdf_section(elements, styles, "Video Title", result.get("title", ""))
        add_pdf_section(elements, styles, "Subtitle", result.get("subtitle", ""))
        add_pdf_section(elements, styles, "Executive Summary", result.get("summary", ""))
        add_pdf_section(elements, styles, "Action Items", result.get("action_items", ""))
        add_pdf_section(elements, styles, "Key Decisions", result.get("key_decisions", ""))
        add_pdf_section(elements, styles, "Open Questions", result.get("open_questions", ""))

        elements.append(PageBreak())
        add_pdf_section(elements, styles, "Full Transcript", result.get("transcript", ""))

        elements.append(PageBreak())
        elements.append(Paragraph("Chat Conversation", styles["Heading2"]))
        elements.append(Spacer(1, 8))

        if chat_history:
            for index, chat in enumerate(chat_history, start=1):
                question = chat.get("question", "")
                answer = chat.get("answer", "")
                elements.append(Paragraph(f"Question {index}", styles["Heading3"]))
                elements.append(Paragraph(clean_pdf_text(question), styles["BodyText"]))
                elements.append(Spacer(1, 6))
                elements.append(Paragraph("Answer", styles["Heading3"]))
                elements.append(Paragraph(clean_pdf_text(answer), styles["BodyText"]))
                elements.append(Spacer(1, 12))
        else:
            elements.append(Paragraph("No chat conversation recorded.", styles["BodyText"]))

        doc.build(elements)
        pdf_bytes = buffer.getvalue()
    except Exception:
        pdf_bytes = b""
    finally:
        buffer.close()

    return pdf_bytes


def resolve_source(source: str) -> str:
    """Accept one YouTube link, or a media file inside RELENT_MEDIA_ROOT."""
    if source.lower().startswith(("http://", "https://")):
        return youtube_url(source)
    # Check before touching the disk: resolving a UNC path makes Windows contact that server.
    if source.startswith(("\\\\", "//")) or "\x00" in source:
        raise ValueError("Network paths are not supported.")
    root = Path(os.getenv("RELENT_MEDIA_ROOT") or "media").resolve()
    path = (root / source).resolve()
    suffix = path.suffix.lower()
    if (
        not path.is_relative_to(root)
        or (suffix not in VIDEO_MEDIA_TYPES and suffix not in AUDIO_ONLY_EXTS)
        or not path.is_file()
    ):
        raise ValueError(
            "Choose a video or audio file inside the Relent media folder. "
            "Set RELENT_MEDIA_ROOT in .env to change that folder."
        )
    return str(path)


async def save_upload(uploaded_file) -> Path:
    """Stream an upload into the downloads folder under a name the client cannot choose."""
    suffix = Path(uploaded_file.filename or "").suffix.lower()
    if suffix not in VIDEO_MEDIA_TYPES and suffix not in AUDIO_ONLY_EXTS:
        raise ValueError("Upload an MP4, MOV, M4V, MKV, AVI, WebM or common audio file.")
    Path(DOWNLOAD_DIR).mkdir(parents=True, exist_ok=True)
    path = Path(DOWNLOAD_DIR) / f"upload_{uuid4().hex}{suffix}"
    try:
        with path.open("wb") as target:
            while chunk := await uploaded_file.read(UPLOAD_CHUNK_BYTES):
                await asyncio.to_thread(target.write, chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _serialize_job(job: dict) -> dict:
    """Return job state without exposing internal payloads or disk paths."""
    return {
        "id": job["id"],
        "project_id": job.get("project_id"),
        "kind": job["kind"],
        "status": job["status"],
        "stage": job.get("stage", ""),
        "progress": job.get("progress", 0.0),
        "result": job.get("result"),
        "error": job.get("error"),
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
    }


def _saved_answers(project: dict) -> dict:
    """{"known": answers of the meaning check, "fine": the findings that the user accepted,
    "judge": answers that the user pasted}."""
    saved = (project.get("result") or {}).get("meaning") or {}
    return {
        "known": dict(saved.get("known") or {}),
        "fine": list(saved.get("fine") or []),
        "judge": dict(saved.get("judge") or {}),
    }


def _meaning_state(project: dict) -> dict:
    """What the meaning check says about the edit as it is now. It never asks the model."""
    timeline = project.get("timeline")
    lines = (project.get("result") or {}).get("segments", [])
    if not timeline or not lines:
        return {
            "on": False,
            "found": [],
            "checked": 0,
            "waiting": 0,
            "note": "",
            "leftovers": [],
            "words": [],
            "judge": {"places": 0, "judged": 0, "found": []},
        }
    model, now_heard = meaning.service(), heard(timeline, lines)
    state = {"on": bool(model), "model": model.model if model else ""}
    state["leftovers"] = [
        {**item, "key": f"left:{item['line']}:{item['why']}"}
        for item in leftovers(now_heard, lines)
    ]
    if model:
        saved = _saved_answers(project)
        state |= meaning.check_edit(timeline, lines, model, saved["known"])
    else:
        state |= {"found": [], "checked": 0, "waiting": 0, "note": ""}
    # The word checks also look at cuts by hand. What the model already says is not shown twice.
    review = judge.state(meaning.Edit(timeline, lines), _saved_answers(project)["judge"])
    # The review by hand knows more than the small model and the word checks.
    covered = review.pop("covered")
    state["judge"] = review
    state["found"] = [item for item in state["found"] if item["line"] not in covered]
    said = {item["line"] for item in state["found"]} | covered
    state["words"] = [
        {"key": f"word:{line}:{text[:12]}", "line": line, "text": text}
        for line, text in word_checks(list(range(len(lines))), now_heard, lines)
        if line not in said
    ]
    fine = set(_saved_answers(project)["fine"])
    for item in [*state["found"], *state["leftovers"], *state["words"], *review["found"]]:
        item["fine"] = item["key"] in fine
    return state


def _judged_edit(project: dict) -> meaning.Edit:
    """What Claude judges: the clip that waits for "Apply", or the edit as it is now."""
    timeline, proposal = project["timeline"], project.get("proposal")
    if is_clip(proposal) and any(change["accepted"] for change in proposal["changes"]):
        timeline, _ = apply_accepted(timeline, proposal)
    return meaning.Edit(timeline, (project.get("result") or {}).get("segments", []))


def _shown_proposal(project: dict) -> dict | None:
    """The suggestion for the app. A clip also gets what Claude says about it."""
    proposal = project.get("proposal")
    if not is_clip(proposal) or not project.get("timeline"):
        return proposal
    if not any(change["accepted"] for change in proposal["changes"]):
        return {**proposal, "judge": {"places": 0, "judged": 0, "found": []}}
    saved = _saved_answers(project)
    review = judge.state(_judged_edit(project), saved["judge"])
    review.pop("covered")
    for item in review["found"]:
        item["fine"] = item["key"] in saved["fine"]
    return {**proposal, "judge": review}


def _open_findings(state: dict) -> list[dict]:
    found = [item for item in state["judge"]["found"] if not item.get("clumsy")]
    return [item for item in [*state["found"], *found] if not item["fine"]]


def _timeline_state(store: Store, project: dict) -> dict:
    """Return the current timeline, undo/redo metadata, total length, and heard line numbers."""
    timeline = project.get("timeline")
    revision = project.get("revision", 0)
    history = store.history(project["id"])
    active = [row for row in history if not row["undone"]]
    undone = [row for row in history if row["undone"]]
    lines = (project.get("result") or {}).get("segments", [])
    return {
        "timeline": timeline,
        "revision": revision,
        "can_undo": bool(active),
        "can_redo": bool(undone),
        "undo_label": active[0]["label"] if active else None,
        "seconds": timeline_seconds(timeline, total_frames(timeline)) if timeline else 0.0,
        "heard": heard(timeline, lines) if timeline else [],
        "meaning": _meaning_state(project),
        "proposal": _shown_proposal(project),
    }


def _op_label(op: dict) -> str:
    kind = op.get("type") if isinstance(op, dict) else ""
    if kind == "set" and "caption_style" in op:
        return "Caption style"
    labels = {
        "trim": "Trim piece",
        "split": "Split piece",
        "delete": "Delete piece",
        "move": "Reorder piece",
        "remove": "Cut part",
        "remove_parts": "Cut several parts",
        "add": "Bring back part",
        "keep_only": "Keep selection",
        "set": "Change settings",
        "zoom_add": "Add zoom",
        "zoom_edit": "Change zoom",
        "zoom_remove": "Delete zoom",
        "zoom_all": "Zooms",
        "color": "Color",
    }
    return labels.get(kind, "Edit timeline")


def _shown_lines(result: dict) -> list[dict]:
    """The transcript for the app. "tokens" are the words, only where the spaces do not show them."""
    shown = []
    for item in result.get("segments", []):
        line = {key: item[key] for key in ("start", "end", "text", "speaker") if key in item}
        words = corrections.words_of(item)
        if words != item["text"].split():
            line["tokens"] = words
        shown.append(line)
    return shown


def _serialize_project(project: dict, store: Store | None = None) -> dict:
    """Return everything the UI needs for a project without exposing disk paths."""
    result = project.get("result") or {}
    video_path = project.get("video_path")
    has_video = bool(video_path and os.path.isfile(video_path))
    segments = _shown_lines(result)
    clips = [
        {
            "script": clip.get("script", ""),
            "reel_url": clip.get("reel_url"),
            "selected_segments": clip.get("selected_segments", []),
            "revision": clip.get("revision"),
            "created_at": clip.get("created_at"),
        }
        for clip in result.get("clips", [])
    ]
    payload = {
        "id": project["id"],
        "name": project["name"],
        "created_at": project["created_at"],
        "updated_at": project["updated_at"],
        "title": result.get("title", project["name"]),
        "subtitle": result.get("subtitle", ""),
        "summary": result.get("summary", ""),
        "action_items": result.get("action_items", ""),
        "key_decisions": result.get("key_decisions", ""),
        "open_questions": result.get("open_questions", ""),
        "transcript": result.get("transcript", ""),
        "segments": segments,
        "segments_count": len(segments),
        "video_url": f"/api/projects/{project['id']}/video" if has_video else None,
        "chat_history": result.get("chat_history", []),
        "edit_requests": result.get("edit_requests", []),
        "seen": result.get("seen", []),
        "llm_is_local": _is_local(),
        "llm_host": urlsplit(LLM_BASE_URL).hostname or "",
        "clips": clips,
        "media": result.get("media"),
        "proposal": _shown_proposal(project),
    }
    if store is not None:
        payload.update(_timeline_state(store, project))
    return payload


def _is_inside(candidate: Path, folder: Path) -> bool:
    try:
        resolved = candidate.resolve()
        base = folder.resolve()
        return resolved.is_relative_to(base) and resolved != base
    except OSError:
        return False


def _delete_unreferenced_media(store: Store, project: dict) -> None:
    """Delete files only when inside Relent's own downloads/reels folders and unused."""
    downloads_root = Path(DOWNLOAD_DIR).resolve()
    reels_root = Path(REEL_DIR).resolve()

    other_paths: set[str] = set()
    for row in store.projects():
        if row["id"] == project["id"]:
            continue
        other = store.project(row["id"])
        if not other:
            continue
        if other.get("video_path"):
            other_paths.add(str(Path(other["video_path"]).resolve()))
        for clip in (other.get("result") or {}).get("clips", []):
            clip_path = clip.get("path")
            if clip_path:
                other_paths.add(str(Path(clip_path).resolve()))

    candidates: list[tuple[str, Path]] = []
    video_path = project.get("video_path")
    if video_path:
        candidates.append((video_path, downloads_root))
    for clip in (project.get("result") or {}).get("clips", []):
        clip_path = clip.get("path")
        if clip_path:
            candidates.append((clip_path, reels_root))

    for raw_path, allowed_root in candidates:
        path = Path(raw_path)
        if not _is_inside(path, allowed_root):
            continue
        resolved = str(path.resolve())
        if resolved in other_paths:
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


# ----------------------------------------------------
# API Route Handlers
# ----------------------------------------------------


async def api_health(request: Request):
    return JSONResponse(
        {
            "status": "online",
            "model": LLM_MODEL,
            "fallback_model": LLM_FALLBACK_MODEL,
            "speech_model": SPEECH_MODEL,
            "base_url": LLM_BASE_URL,
        }
    )


async def api_process(request: Request):
    """Queue a background job to process a YouTube URL, local file, or upload."""
    content_type = request.headers.get("content-type", "")
    source = ""
    uploaded_name = ""

    if "multipart/form-data" in content_type:
        # Check the declared size first, so an oversized file is refused before it is stored.
        declared = request.headers.get("content-length", "")
        if not declared.isdigit():
            return JSONResponse({"error": "The upload size is missing."}, status_code=411)
        if int(declared) > MAX_UPLOAD_MB * 1024 * 1024:
            return JSONResponse(
                {"error": f"This file is too large. The limit is {MAX_UPLOAD_MB} MB."},
                status_code=413,
            )
        form = await request.form()
        uploaded_file = form.get("file")

        if not hasattr(uploaded_file, "read"):
            return JSONResponse({"error": "No file uploaded"}, status_code=400)
        uploaded_name = getattr(uploaded_file, "filename", "") or ""
        try:
            source = str(await save_upload(uploaded_file))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
    else:
        try:
            body = await request.json()
            source = body.get("source", "").strip()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    if not source:
        return JSONResponse({"error": "Source URL or file path is required."}, status_code=400)

    if "multipart/form-data" not in content_type:
        try:
            source = resolve_source(source)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    runner: JobRunner = request.app.state.runner
    payload = {"source": source}
    if uploaded_name:
        payload["name"] = Path(uploaded_name).stem[:MAX_PROJECT_NAME]
    job_id = runner.start("process", payload)
    return JSONResponse({"job_id": job_id}, status_code=202)


async def api_list_jobs(request: Request):
    store: Store = request.app.state.store
    jobs = []
    for row in store.jobs():
        full = store.job(row["id"])
        if full:
            jobs.append(_serialize_job(full))
    return JSONResponse({"jobs": jobs})


async def api_get_job(request: Request):
    job_id = request.path_params.get("id", "")
    if not _valid_id(job_id):
        return JSONResponse({"error": "Job not found."}, status_code=404)
    store: Store = request.app.state.store
    job = store.job(job_id)
    if not job:
        return JSONResponse({"error": "Job not found."}, status_code=404)
    return JSONResponse(_serialize_job(job))


async def api_cancel_job(request: Request):
    job_id = request.path_params.get("id", "")
    if not _valid_id(job_id):
        return JSONResponse({"error": "Job not found."}, status_code=404)
    store: Store = request.app.state.store
    job = store.job(job_id)
    if not job:
        return JSONResponse({"error": "Job not found."}, status_code=404)
    runner: JobRunner = request.app.state.runner
    cancelled = runner.cancel(job_id)
    updated = store.job(job_id)
    return JSONResponse(
        {"cancelled": cancelled, "job": _serialize_job(updated) if updated else None}
    )


async def api_list_projects(request: Request):
    store: Store = request.app.state.store
    return JSONResponse({"projects": store.projects()})


async def api_get_project(request: Request):
    project_id = request.path_params.get("id", "")
    if not _valid_id(project_id):
        return JSONResponse({"error": "Project not found."}, status_code=404)
    store: Store = request.app.state.store
    project = store.project(project_id)
    if not project:
        return JSONResponse({"error": "Project not found."}, status_code=404)
    return JSONResponse(_serialize_project(project, store))


async def api_rename_project(request: Request):
    project_id = request.path_params.get("id", "")
    if not _valid_id(project_id):
        return JSONResponse({"error": "Project not found."}, status_code=404)
    try:
        body = await request.json()
        name = str(body.get("name", "")).strip()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not name or len(name) > MAX_PROJECT_NAME:
        return JSONResponse(
            {"error": f"Project name must be between 1 and {MAX_PROJECT_NAME} characters."},
            status_code=400,
        )
    store: Store = request.app.state.store
    if not store.rename(project_id, name):
        return JSONResponse({"error": "Project not found."}, status_code=404)
    project = store.project(project_id)
    return JSONResponse(
        {
            "id": project["id"],
            "name": project["name"],
            "created_at": project["created_at"],
            "updated_at": project["updated_at"],
        }
    )


async def api_delete_project(request: Request):
    project_id = request.path_params.get("id", "")
    if not _valid_id(project_id):
        return JSONResponse({"error": "Project not found."}, status_code=404)
    store: Store = request.app.state.store
    project = store.project(project_id)
    if not project:
        return JSONResponse({"error": "Project not found."}, status_code=404)

    for job in store.jobs(limit=200):
        if job.get("project_id") == project_id and job.get("status") in ACTIVE_JOB_STATUSES:
            return JSONResponse(
                {"error": "A job is running for this project. Wait or cancel it first."},
                status_code=409,
            )

    _delete_unreferenced_media(store, project)
    _delete_caption_previews(project_id)
    vector_store.delete_vector_store(project_id)
    shots_dir = request.app.state.data_dir / "shots" / project_id
    if shots_dir.is_dir():
        shutil.rmtree(shots_dir, ignore_errors=True)
    shutil.rmtree(request.app.state.data_dir / "captions" / project_id, ignore_errors=True)
    store.delete_project(project_id)
    return JSONResponse({"deleted": True, "id": project_id})


async def api_project_video(request: Request):
    project_id = request.path_params.get("id", "")
    if not _valid_id(project_id):
        return JSONResponse({"error": "File not found"}, status_code=404)
    store: Store = request.app.state.store
    project = store.project(project_id)
    video_path = project.get("video_path") if project else None
    if not video_path or not os.path.isfile(video_path):
        return JSONResponse({"error": "File not found"}, status_code=404)
    suffix = Path(video_path).suffix.lower()
    return FileResponse(video_path, media_type=VIDEO_MEDIA_TYPES.get(suffix, "video/mp4"))


async def api_project_chat(request: Request):
    project_id = request.path_params.get("id", "")
    if not _valid_id(project_id):
        return JSONResponse({"error": "Project not found."}, status_code=404)
    store: Store = request.app.state.store
    project = store.project(project_id)
    if not project:
        return JSONResponse({"error": "Project not found."}, status_code=404)

    try:
        body = await request.json()
        question = str(body.get("question", "")).strip()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not question:
        return JSONResponse({"error": "Question cannot be empty."}, status_code=400)

    result = project.get("result") or {}
    chat_engine = TranscriptChat(
        project_id=project_id,
        transcript=result.get("transcript", ""),
    )
    try:
        answer = await asyncio.to_thread(ask_question, chat_engine, question)
    except Exception as exc:
        return JSONResponse({"error": str(exc) or "Could not answer question."}, status_code=500)

    # An answer can take a minute. Add it to the newest result, not to the one read before.
    saved = store.change_result(
        project_id,
        lambda latest: latest.setdefault("chat_history", []).append(
            {"question": question, "answer": answer}
        ),
    )
    if saved is None:
        return JSONResponse({"error": "Project not found."}, status_code=404)
    return JSONResponse({"question": question, "answer": answer, "history": saved["chat_history"]})


def _load_editable_project(request: Request):
    """Return (store, project, None) or (None, None, JSONResponse) for timeline routes."""
    project_id = request.path_params.get("id", "")
    if not _valid_id(project_id):
        return None, None, JSONResponse({"error": "Project not found."}, status_code=404)
    store: Store = request.app.state.store
    project = store.project(project_id)
    if not project:
        return None, None, JSONResponse({"error": "Project not found."}, status_code=404)
    if not project.get("timeline"):
        return (
            None,
            None,
            JSONResponse({"error": "This project has no picture to edit."}, status_code=409),
        )
    return store, project, None


async def api_project_edit(request: Request):
    store, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    revision = body.get("revision")
    if isinstance(revision, bool) or not isinstance(revision, int):
        return JSONResponse({"error": "Revision must be a whole number."}, status_code=400)

    timeline = project["timeline"]
    lines = (project.get("result") or {}).get("segments", [])

    try:
        if "lines" in body and body["lines"] is not None:
            spec = body["lines"]
            action = spec.get("action")
            first, last = spec.get("first"), spec.get("last")
            if action not in {"remove", "add"}:
                raise EditError("Line action must be remove or add.")
            if (
                isinstance(first, bool)
                or isinstance(last, bool)
                or not isinstance(first, int)
                or not isinstance(last, int)
            ):
                raise EditError("Line numbers must be whole numbers.")
            bounds = line_range(timeline, lines, first, last)
            op = {"type": action, **bounds}
            verb = "Cut" if action == "remove" else "Bring back"
            label = (
                f"{verb} line {first + 1}"
                if first == last
                else f"{verb} lines {first + 1} to {last + 1}"
            )
        elif "op" in body and body["op"] is not None:
            op = body["op"]
            label = _op_label(op)
        else:
            return JSONResponse({"error": "Provide an edit op or line range."}, status_code=400)

        updated = apply_op(timeline, op)
    except EditError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)

    try:
        store.commit(project["id"], revision, updated, label, "you")
    except StaleEdit as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)

    refreshed = store.project(project["id"])
    return JSONResponse(_timeline_state(store, refreshed))


async def api_project_correct(request: Request):
    """Correct a word of the transcript: {"line", "word", "was", "text", "everywhere"}.

    {"changes": [...]} with the "undo" of an earlier answer takes a correction back.
    """
    store, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        body = await request.json()
    except Exception:
        body = None
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    def whole(value) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    def fits(item) -> bool:
        return (
            isinstance(item, dict)
            and whole(item.get("line"))
            and whole(item.get("word"))
            and isinstance(item.get("was"), str)
            and isinstance(item.get("text"), str)
            and len(item["text"]) <= 2 * corrections.MAX_LETTERS
        )

    listed = body.get("changes")
    if listed is None:
        good = fits(body) and isinstance(body.get("everywhere", False), bool)
    else:
        good = isinstance(listed, list) and 0 < len(listed) <= corrections.MAX_CHANGES
        good = good and all(fits(item) and item["text"].strip() for item in listed)
    if not good:
        return JSONResponse({"error": "Choose a word and write the right one."}, status_code=422)
    done: list[dict] = []

    def change(result: dict) -> None:
        lines = result.get("segments") or []
        if listed is None:
            where = body["line"], body["word"], body["was"], body["text"]
            done.extend(corrections.changes_for(lines, *where, body.get("everywhere", False)))
        else:
            keys = ("line", "word", "was", "text")
            done.extend({key: item[key] for key in keys} for item in listed)
        corrections.apply(result, done)

    try:
        store.change_result(project["id"], change)
    except corrections.OldWord as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except corrections.CorrectionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    # Questions search in their own copy of the words. It is made again at the next question.
    try:
        vector_store.delete_vector_store(project["id"])
    except OSError:
        # Windows does not delete a file that a question is using. Then only the search is old.
        pass
    fresh = store.project(project["id"])
    return JSONResponse(
        {
            **_timeline_state(store, fresh),
            "segments": _shown_lines(fresh["result"]),
            "changed": len(done),
            "undo": corrections.reverse(done),
        }
    )


async def api_project_word_check(request: Request):
    """GET: the words of the edit that are in no word list: {"words": [{"line", "word", "was"}]}.

    POST {"words": [...], "second": false}: a job that hears them again. "second" uses another model.
    """
    _, project, err = _load_editable_project(request)
    if err:
        return err
    lines = (project.get("result") or {}).get("segments", [])
    found = wordcheck.strange(lines, project["name"], heard(project["timeline"], lines))
    if request.method == "GET":
        return JSONResponse({"words": found})
    try:
        body = await request.json()
        asked, second = body["words"], body.get("second", False)
        keys = {(one["line"], one["word"], one["was"]) for one in asked}
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    chosen = [one for one in found if (one["line"], one["word"], one["was"]) in keys]
    if not chosen or not isinstance(second, bool):
        return JSONResponse({"error": "These words are not there any more."}, status_code=409)
    source = project.get("video_path")
    if not source or not os.path.isfile(source):
        return JSONResponse({"error": "The original video was moved or deleted."}, status_code=409)
    runner: JobRunner = request.app.state.runner
    payload = {"words": chosen, "second": second}
    job_id = runner.start("word_check", payload, project_id=project["id"])
    return JSONResponse({"job_id": job_id}, status_code=202)


async def api_project_undo(request: Request):
    store, project, err = _load_editable_project(request)
    if err:
        return err
    store.step(project["id"], undo=True)
    return JSONResponse(_timeline_state(store, store.project(project["id"])))


async def api_project_redo(request: Request):
    store, project, err = _load_editable_project(request)
    if err:
        return err
    store.step(project["id"], undo=False)
    return JSONResponse(_timeline_state(store, store.project(project["id"])))


async def api_project_versions(request: Request):
    store, project, err = _load_editable_project(request)
    if err:
        return err
    return JSONResponse(
        {"versions": store.versions(project["id"]), **_timeline_state(store, project)}
    )


async def api_project_save_version(request: Request):
    store, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        body = await request.json()
        name = str(body.get("name", "")).strip()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not name or len(name) > MAX_PROJECT_NAME:
        return JSONResponse(
            {"error": f"Version name must be between 1 and {MAX_PROJECT_NAME} characters."},
            status_code=400,
        )
    version_id = store.save_version(project["id"], name, project["timeline"])
    return JSONResponse(
        {
            "id": version_id,
            "name": name,
            "versions": store.versions(project["id"]),
            **_timeline_state(store, project),
        },
        status_code=201,
    )


async def api_project_restore_version(request: Request):
    store, project, err = _load_editable_project(request)
    if err:
        return err
    version_id = request.path_params.get("version_id", "")
    if not _valid_id(version_id):
        return JSONResponse({"error": "Version not found."}, status_code=404)
    saved = store.version(project["id"], version_id)
    if saved is None:
        return JSONResponse({"error": "Version not found."}, status_code=404)
    version_name = next(
        (v["name"] for v in store.versions(project["id"]) if v["id"] == version_id),
        "saved version",
    )
    revision = project["revision"]
    try:
        body = await request.json()
        if isinstance(body, dict) and "revision" in body:
            if isinstance(body["revision"], bool) or not isinstance(body["revision"], int):
                return JSONResponse({"error": "Revision must be a whole number."}, status_code=400)
            revision = body["revision"]
    except Exception:
        pass
    try:
        store.commit(project["id"], revision, saved, f"Restore version: {version_name}", "you")
    except StaleEdit as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    return JSONResponse(_timeline_state(store, store.project(project["id"])))


async def api_project_render(request: Request):
    """Make the video. Findings of the meaning check come first, unless the user says "anyway"."""
    _, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        body = await request.json()
    except Exception:
        body = {}
    anyway = isinstance(body, dict) and body.get("anyway") is True
    runner: JobRunner = request.app.state.runner
    job_id = runner.start("render", {"anyway": anyway}, project_id=project["id"])
    return JSONResponse({"job_id": job_id}, status_code=202)


async def api_project_caption_preview(request: Request):
    """Show a caption style on a few seconds of the edit. The edit itself does not change."""
    _, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        body = await request.json()
        style, at = body.get("style"), body.get("at", 0)
        color = body.get("color")
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if style not in CAPTION_STYLES:
        return JSONResponse({"error": "Relent does not have that caption style."}, status_code=422)
    if color is not None and color not in CAPTION_COLORS:
        return JSONResponse({"error": "Choose yellow, green, white or red."}, status_code=422)
    if isinstance(at, bool) or not isinstance(at, int) or at < 0:
        return JSONResponse({"error": "The place must be a whole number."}, status_code=422)
    runner: JobRunner = request.app.state.runner
    payload = {"style": style, "color": color, "at": at}
    job_id = runner.start("caption_preview", payload, project_id=project["id"])
    return JSONResponse({"job_id": job_id}, status_code=202)


async def api_project_caption_plan(request: Request):
    """Where the caption words stand in the edit, for the player. Starts a job to find it."""
    _, project, err = _load_editable_project(request)
    if err:
        return err
    timeline, source = project["timeline"], project.get("video_path")
    if not caption_plan.needed(timeline) or not source or not os.path.isfile(source):
        return JSONResponse({"plan": None})
    lines = (project.get("result") or {}).get("segments", [])
    folder = request.app.state.data_dir / "captions" / project["id"]
    plan = caption_plan.saved(folder, source, timeline, lines)
    if plan:
        return JSONResponse({"plan": plan})
    runner: JobRunner = request.app.state.runner
    # A job that waits or runs may belong to an older edit. The player asks again after it.
    job_id = runner.active("caption_plan", project["id"]) or runner.start(
        "caption_plan", {}, project_id=project["id"]
    )
    return JSONResponse({"job_id": job_id}, status_code=202)


def _color_job(request: Request, project: dict) -> JSONResponse:
    """Read the pictures of this edit first. Only the first time it takes long."""
    runner: JobRunner = request.app.state.runner
    job_id = runner.active("color_look", project["id"]) or runner.start(
        "color_look", {}, project_id=project["id"]
    )
    return JSONResponse({"job_id": job_id}, status_code=202)


async def api_project_color_plan(request: Request):
    """The color tables of every camera, for the player."""
    _, project, err = _load_editable_project(request)
    if err:
        return err
    timeline, source = project["timeline"], project.get("video_path")
    if not color.used(timeline) or not source or not os.path.isfile(source):
        return JSONResponse({"plan": None})
    folder = request.app.state.data_dir / "captions" / project["id"]

    def find() -> dict | None:
        found = caption_plan.colors_of(folder, source, timeline, wait=False)
        return None if found is None else color.for_player(found)

    plan = await asyncio.to_thread(find)
    return JSONResponse({"plan": plan}) if plan else _color_job(request, project)


async def api_project_color_options(request: Request):
    """One picture of the edit in every look, for the window of /color. The edit does not change."""
    _, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        body = await request.json()
        at = body.get("at", 0)
        settings = {name: body.get(name, 0) for name in ("strength", "warmth", "light")}
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    numbers = [at, *settings.values()]
    if any(isinstance(number, bool) or not isinstance(number, int) for number in numbers) or at < 0:
        return JSONResponse({"error": "The settings must be whole numbers."}, status_code=422)
    timeline, source = project["timeline"], project.get("video_path")
    try:
        # The same rules as for the edit itself.
        apply_op(timeline, {"type": "color", "look": "clean", **settings})
    except EditError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    if not source or not os.path.isfile(source):
        return JSONResponse({"error": "The original video was moved or deleted."}, status_code=409)
    folder = request.app.state.data_dir / "captions" / project["id"]
    try:
        found = await asyncio.to_thread(
            caption_plan.color_options, folder, source, timeline, at, settings
        )
    except MediaError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    return JSONResponse(found) if found else _color_job(request, project)


async def api_project_zoom_auto(request: Request):
    """Choose zooms for the whole edit. The edit does not change: the page then sends "zoom_all"."""
    _, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        body = await request.json()
        kind, strength = body.get("kind", "auto"), body.get("strength", "normal")
        often = body.get("often", "normal")
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if kind not in ("auto", *ZOOM_KINDS):
        return JSONResponse({"error": "Relent does not have that zoom."}, status_code=422)
    if strength not in zoom.STRENGTHS or often not in zoom.OFTEN:
        return JSONResponse({"error": "Choose how strong and how often."}, status_code=422)
    runner: JobRunner = request.app.state.runner
    payload = {"kind": kind, "strength": strength, "often": often}
    job_id = runner.start("zoom_auto", payload, project_id=project["id"])
    return JSONResponse({"job_id": job_id}, status_code=202)


async def api_caption_font(request: Request):
    name = request.path_params.get("name")
    files = {None: FONT_FILE, "spotlight": spotlight.FONT_FILE}
    files |= {key: poster.FOLDER / file for key, (file, *_) in poster.FONTS.items()}
    if name not in files:
        return JSONResponse({"error": "Relent does not have that font."}, status_code=404)
    kind = "font/ttf" if str(files[name]).endswith(".ttf") else "font/otf"
    return FileResponse(files[name], media_type=kind, headers={"Cache-Control": "max-age=86400"})


def _delete_caption_previews(project_id: str) -> None:
    for old in Path(REEL_DIR).glob(f"caption_preview_{project_id}_*.mp4"):
        try:
            old.unlink()
        except OSError:
            # Windows does not delete a video that still plays. The next preview tries again.
            pass


async def api_project_meaning(request: Request):
    """Check the places of the suggestion or the edit that no model has seen yet."""
    _, project, err = _load_editable_project(request)
    if err:
        return err
    if not meaning.service():
        return JSONResponse(
            {"error": "Choose a model for the meaning check first: MEANING_MODEL in .env."},
            status_code=409,
        )
    runner: JobRunner = request.app.state.runner
    # A job that already runs reads the newest edit at its end, so a second one is not needed.
    job_id = runner.active("meaning", project["id"]) or runner.start(
        "meaning", {}, project_id=project["id"]
    )
    return JSONResponse({"job_id": job_id}, status_code=202)


async def api_project_meaning_fine(request: Request):
    """The user listened to a finding and says that it is fine, or takes that back."""
    store, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        body = await request.json()
        key, fine = body.get("key"), body.get("fine", True)
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not isinstance(key, str) or not 0 < len(key) <= 80 or not isinstance(fine, bool):
        return JSONResponse({"error": "Provide key and fine."}, status_code=422)

    def change(result: dict) -> None:
        saved = result.setdefault("meaning", {})
        keys = [item for item in saved.get("fine") or [] if item != key]
        saved["fine"] = ([*keys, key] if fine else keys)[-MAX_FINE_KEYS:]

    store.change_result(project["id"], change)
    return JSONResponse(_timeline_state(store, store.project(project["id"])))


async def api_project_review_sheet(request: Request):
    """The words around every cut, to paste in a chat with Claude. Nothing is sent anywhere."""
    _, project, err = _load_editable_project(request)
    if err:
        return err
    lines = (project.get("result") or {}).get("segments", [])
    if not lines:
        return JSONResponse({"error": "This project has no transcript."}, status_code=409)
    edit = _judged_edit(project)
    done = set(_saved_answers(project)["judge"])
    text, count = judge.sheet(edit, project["name"], done)
    if not count:
        # Everything has an answer already, so the user wants a second opinion.
        text, count = judge.sheet(edit, project["name"])
    return JSONResponse({"text": text, "places": count})


async def api_project_review_answer(request: Request):
    """Save the answer that the user pasted."""
    store, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        text = (await request.json()).get("text")
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not isinstance(text, str) or not text.strip():
        return JSONResponse({"error": "Paste the answer first."}, status_code=422)
    try:
        answers = judge.read_answer(text, _judged_edit(project))
    except judge.AnswerError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)

    def change(result: dict) -> None:
        saved = result.setdefault("meaning", {})
        merged = {**(saved.get("judge") or {}), **answers}
        saved["judge"] = dict(list(merged.items())[-judge.SAVED :])

    store.change_result(project["id"], change)
    return JSONResponse(_timeline_state(store, store.project(project["id"])))


async def api_project_review_repair(request: Request):
    """Do the repairs of the pasted answer: {"key": "judge:..."} for one place, or {} for all.

    In a clip that waits for "Apply" this changes the suggestion. Else it is one step to undo.
    """
    store, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        key = (await request.json()).get("key")
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if key is not None and not isinstance(key, str):
        return JSONResponse({"error": "Provide the key of one place."}, status_code=422)
    timeline, proposal = project["timeline"], project.get("proposal")
    lines = (project.get("result") or {}).get("segments", [])
    clip = is_clip(proposal)
    review = _shown_proposal(project)["judge"] if clip else _meaning_state(project)["judge"]
    back, cut = judge.repairs(review, key)
    if not back and not cut:
        return JSONResponse({"error": "There is nothing to repair here."}, status_code=422)
    try:
        if clip:
            _save_clip(store, project, repair_clip(timeline, lines, proposal, back, cut))
        else:
            for action, numbers in (("add", back), ("remove", cut)):
                for first, last in judge.groups(sorted(numbers)):
                    op = {"type": action, **line_range(timeline, lines, first, last)}
                    timeline = apply_op(timeline, op)
            if not heard(timeline, lines):
                raise EditError("This would leave no speech in the edit.")
            label = "Repairs of the review"
            store.commit(project["id"], project["revision"], timeline, label, "you")
    except EditError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    except StaleEdit as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    return JSONResponse(_timeline_state(store, store.project(project["id"])))


async def _clip_request(request: Request):
    """(store, project, body, the request of the user, error) for the two routes of the finder."""
    store, project, err = _load_editable_project(request)
    if err:
        return None, None, None, None, err
    try:
        body = await request.json()
        wish = body.get("request")
    except Exception:
        body, wish = None, None
    if not isinstance(wish, str) or not 0 < len(wish.strip()) <= MAX_CLIP_REQUEST:
        error = JSONResponse({"error": "Say what the clip should be about."}, status_code=422)
        return None, None, None, None, error
    if not (project.get("result") or {}).get("segments"):
        error = JSONResponse({"error": "This project has no transcript."}, status_code=409)
        return None, None, None, None, error
    return store, project, body, wish.strip(), None


async def api_project_find_sheet(request: Request):
    """The transcript and the request, to paste in a chat with Claude. Nothing is sent anywhere."""
    _, project, _, wish, err = await _clip_request(request)
    if err:
        return err
    lines = project["result"]["segments"]
    return JSONResponse(
        {"text": finder.sheet(lines, wish, _parse_target_seconds(wish), project["name"])}
    )


async def api_project_find_answer(request: Request):
    """Make a suggestion from the answer that the user pasted. No model is asked for the choice."""
    store, project, body, wish, err = await _clip_request(request)
    if err:
        return err
    if project.get("proposal"):
        return JSONResponse({"error": "A suggestion is already waiting."}, status_code=409)
    text, lines = body.get("text"), project["result"]["segments"]
    if not isinstance(text, str) or not text.strip():
        return JSONResponse({"error": "Paste the answer first."}, status_code=422)
    try:
        found = finder.read_answer(text, lines, wish, _parse_target_seconds(wish))
        if not found:
            raise finder.FindError("The answer says that the video does not talk about this.")
        versions = [{"lines": kept, "reasons": ["Found in a chat"], "by": "chat"} for kept in found]
        timeline = project["timeline"]
        proposal = clip_with_versions(timeline, project["revision"], lines, versions, wish)
    except (finder.FindError, EditError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    _save_clip(store, project, proposal)
    return JSONResponse(_timeline_state(store, store.project(project["id"])))


async def api_project_choose_version(request: Request):
    """Another version of the clip that waits for "Apply": {"id": ..., "version": 1}."""
    store, project, err = _load_editable_project(request)
    if err:
        return err
    proposal = project.get("proposal")
    try:
        body = await request.json()
        wanted, number = body.get("id"), body.get("version")
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not proposal or wanted != proposal.get("id"):
        return JSONResponse({"error": "Suggestion not found."}, status_code=404)
    if type(number) is not int:
        return JSONResponse({"error": "Provide the number of the version."}, status_code=422)
    lines = (project.get("result") or {}).get("segments", [])
    try:
        made = choose_version(project["timeline"], lines, proposal, number)
    except EditError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    _save_clip(store, project, made)
    return JSONResponse(_timeline_state(store, store.project(project["id"])))


def _save_clip(store: Store, project: dict, proposal: dict) -> None:
    model = meaning.service()
    if model:
        # Known answers only. The app asks for a new check when something is waiting.
        lines, known = project["result"]["segments"], _saved_answers(project)["known"]
        meaning.check(project["timeline"], lines, proposal, model, known, ask=0)
    store.set_proposal(project["id"], proposal)


async def api_project_patch_proposal(request: Request):
    store, project, err = _load_editable_project(request)
    if err:
        return err
    proposal = project.get("proposal")
    if not proposal:
        return JSONResponse({"error": "There is no waiting suggestion."}, status_code=404)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if body.get("id") != proposal.get("id"):
        return JSONResponse({"error": "Suggestion not found."}, status_code=404)
    edges = body.get("edges")
    if edges is not None:
        # {"change": 1, "start": -1, "end": 0}: move the first or last line of one change.
        steps = [edges.get(key, 0) for key in ("change", "start", "end")] if edges else []
        if not steps or any(type(step) is not int or abs(step) > 1000 for step in steps):
            return JSONResponse({"error": "Provide change, start and end."}, status_code=422)
        try:
            words = (project.get("result") or {}).get("segments", [])
            move_edges(project["timeline"], words, proposal, *steps)
        except EditError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
    accepted_map = body.get("accepted", {} if edges else None)
    if not isinstance(accepted_map, dict):
        return JSONResponse({"error": "Provide accepted change choices."}, status_code=422)

    valid_ids = {str(change["id"]) for change in proposal["changes"]}
    for key in accepted_map:
        if str(key) not in valid_ids:
            return JSONResponse({"error": f"Unknown change number: {key}."}, status_code=422)

    for change in proposal["changes"]:
        key = str(change["id"])
        if key in accepted_map:
            change["accepted"] = bool(accepted_map[key])

    timeline = project["timeline"]
    lines = (project.get("result") or {}).get("segments", [])
    if any(change["accepted"] for change in proposal["changes"]):
        preview_tl, _ = apply_accepted(timeline, proposal)
        new_seconds = timeline_seconds(preview_tl, total_frames(preview_tl))
        proposal["frames_after"] = total_frames(preview_tl)
        warn_list = warnings(heard(timeline, lines), heard(preview_tl, lines), lines)
    else:
        new_seconds = 0.0
        proposal["frames_after"] = 0
        warn_list = []

    mark_leftovers(timeline, lines, proposal)
    model = meaning.service()
    if model:
        # Known answers only. The app asks for a new check when something is waiting.
        known = _saved_answers(project)["known"]
        meaning.check(timeline, lines, proposal, model, known, ask=0)
    store.set_proposal(project["id"], proposal)
    return JSONResponse(
        {
            "proposal": _shown_proposal({**project, "proposal": proposal}),
            "seconds": new_seconds,
            "warnings": warn_list,
            "stale": proposal.get("revision") != project["revision"],
        }
    )


async def api_project_preview_proposal(request: Request):
    _, project, err = _load_editable_project(request)
    if err:
        return err
    proposal = project.get("proposal")
    if not proposal:
        return JSONResponse({"error": "There is no waiting suggestion."}, status_code=404)
    if not any(change["accepted"] for change in proposal["changes"]):
        return JSONResponse({"error": "Keep at least one passage to preview."}, status_code=422)
    preview_tl, failed = apply_accepted(project["timeline"], proposal)
    return JSONResponse(
        {
            "timeline": preview_tl,
            "seconds": timeline_seconds(preview_tl, total_frames(preview_tl)),
            "failed": failed,
        }
    )


def _remember_request(store: Store, project_id: str, request: str, status: str, **details) -> None:
    entry = {"request": request, "status": status, **details, "created_at": now()}
    store.change_result(
        project_id, lambda latest: latest.setdefault("edit_requests", []).append(entry)
    )


def _remember_choice(store: Store, project: dict, applied: bool) -> None:
    """Keep what the user did with a clip: later a local model can learn from it.

    It is saved only on this computer. scripts/make_training.py uses it, and nothing else.
    """
    proposal = project["proposal"]
    versions = proposal.get("versions")
    if not SAVE_CHOICES or not versions or not is_clip(proposal):
        return
    lines = {n for change in proposal["changes"] if change["accepted"] for n in change["added"]}
    shown = [
        {"first": version["lines"][0], "last": version["lines"][-1], "by": version.get("by", "")}
        for version in versions
    ]
    number = proposal.get("version", 0)
    details = {
        "applied": applied,
        "versions": shown,
        "picked": number,
        "lines": sorted(lines),
        "moved": sorted(lines) != sorted(versions[number]["lines"]),
        "repaired": bool(proposal.get("repaired")),
        "sure": (versions[0].get("check") or {}).get("sure"),
        # An applied clip that is undone later is not a good example.
        "edit": store.last_edit(project["id"]) if applied else None,
        "undone": False,
    }
    store.save_choice(project["id"], proposal.get("title", ""), details)


async def api_project_apply_proposal(request: Request):
    store, project, err = _load_editable_project(request)
    if err:
        return err
    proposal = project.get("proposal")
    if not proposal:
        return JSONResponse({"error": "There is no waiting suggestion."}, status_code=404)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if body.get("id") != proposal.get("id"):
        return JSONResponse({"error": "Suggestion not found."}, status_code=404)
    if project["revision"] != proposal.get("revision"):
        return JSONResponse(
            {"error": "You changed the edit after this suggestion was made. Ask again."},
            status_code=409,
        )
    if not any(change["accepted"] for change in proposal["changes"]):
        return JSONResponse(
            {"error": "Keep at least one passage before applying."}, status_code=422
        )

    store.save_version(
        project["id"],
        f"Before: {proposal.get('title', 'AI suggestion')}"[:MAX_PROJECT_NAME],
        project["timeline"],
    )
    updated, problems = apply_accepted(project["timeline"], proposal)
    try:
        store.commit(
            project["id"],
            project["revision"],
            updated,
            proposal.get("title", "AI suggestion"),
            "ai",
        )
    except StaleEdit as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    _remember_choice(store, project, applied=True)
    store.set_proposal(project["id"], None)
    _remember_request(store, project["id"], proposal.get("title", ""), "applied")
    refreshed = store.project(project["id"])
    return JSONResponse(
        {**_timeline_state(store, refreshed), "problems": problems, "proposal": None}
    )


async def api_project_delete_proposal(request: Request):
    store, project, err = _load_editable_project(request)
    if err:
        return err
    proposal = project.get("proposal")
    if proposal:
        _remember_choice(store, project, applied=False)
        _remember_request(store, project["id"], proposal.get("title", ""), "discarded")
    store.set_proposal(project["id"], None)
    return JSONResponse({"deleted": True, "proposal": None})


async def api_project_edit_request(request: Request):
    store, project, err = _load_editable_project(request)
    if err:
        return err
    try:
        body = await request.json()
        user_request = str(body.get("request", "")).strip()
        replace = bool(body.get("replace", False))
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not user_request or len(user_request) > 500:
        return JSONResponse(
            {"error": "Edit request must be between 1 and 500 characters."}, status_code=400
        )
    if project.get("proposal") and not replace:
        return JSONResponse(
            {"error": "A suggestion is already waiting. Replace it?", "has_proposal": True},
            status_code=409,
        )
    runner: JobRunner = request.app.state.runner
    job_id = runner.start("edit", {"request": user_request}, project_id=project["id"])
    return JSONResponse({"job_id": job_id}, status_code=202)


def _safe_filename(name: str, ext: str) -> str:
    """Safe ASCII download filename: letters, digits, space, dash, underscore, max 80 chars."""
    cleaned = str(name).replace("..", "")
    ascii_only = re.sub(r"[^A-Za-z0-9 _-]+", "", cleaned).strip(" ._")[:80]
    return f"{ascii_only or 'relent-export'}{ext}"


def _content_disposition(name: str, ext: str) -> str:
    ascii_name = _safe_filename(name, ext)
    utf8_clean = re.sub(r'[\\/"\r\n]+', "", str(name).replace("..", "")).strip()[:80]
    utf8_name = quote(f"{utf8_clean or 'relent-export'}{ext}")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{utf8_name}"


def _export_video_path(project: dict) -> str | None:
    result = project.get("result") or {}
    editing_copy = result.get("editing_copy_path")
    if editing_copy and os.path.isfile(editing_copy):
        return editing_copy
    video_path = project.get("video_path")
    if video_path and os.path.isfile(video_path):
        return video_path
    return None


def _probe_export_warnings(video_path: str) -> dict:
    """Inspect container, codec, and frame-rate constancy without returning any disk paths."""
    warnings_list: list[str] = []
    suffix = Path(video_path).suffix.lower().lstrip(".")
    codec = ""
    variable_fps = False

    try:
        details = subprocess.run(
            [ffmpeg_path(), "-hide_banner", "-nostdin", "-i", video_path],
            capture_output=True,
        ).stderr.decode("utf-8", "replace")
        match = re.search(r"Video:\s*([A-Za-z0-9_]+)", details)
        if match:
            codec = match.group(1).lower()
    except Exception:
        pass

    if suffix in {"webm", "mkv"} or codec in {"vp9", "av1"}:
        warnings_list.append("Some editors cannot open this file. Make an editing copy first.")

    # Compare r_frame_rate and avg_frame_rate via ffprobe when available.
    try:
        ffprobe_bin = shutil.which("ffprobe")
        if ffprobe_bin:
            out = subprocess.check_output(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=r_frame_rate,avg_frame_rate",
                    "-of",
                    "csv=p=0",
                    video_path,
                ],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8", "replace")
            parts = [p.strip() for p in out.strip().splitlines()[0].split(",") if p.strip()]
            if len(parts) == 2 and "/" in parts[0] and "/" in parts[1]:
                r_fps = float(Fraction(parts[0]))
                a_fps = float(Fraction(parts[1]))
                if r_fps > 0 and a_fps > 0 and abs(r_fps - a_fps) / max(r_fps, a_fps) > 0.01:
                    variable_fps = True
                    warnings_list.append(
                        "The frame rate of this video changes. "
                        "Cuts can be off by a few frames in the editor."
                    )
    except Exception:
        pass

    return {
        "warnings": warnings_list,
        "needs_editing_copy": bool(warnings_list),
        "container": suffix,
        "codec": codec,
        "variable_fps": variable_fps,
    }


async def api_export_xml(request: Request):
    _, project, err = _load_editable_project(request)
    if err:
        return err
    video_path = _export_video_path(project)
    if not video_path:
        return JSONResponse({"error": "The original video was moved or deleted."}, status_code=409)
    info = media_info(video_path)
    media = {
        "path": str(Path(video_path).resolve()),
        "width": info["width"],
        "height": info["height"],
        "channels": info["channels"],
        "audio_rate": info["audio_rate"],
        "timecode": info["timecode"],
    }
    # DaVinci Resolve gets its own format. See to_fcpxml.
    for_resolve = request.url.path.endswith(".fcpxml")
    write, ending = (to_fcpxml, ".fcpxml") if for_resolve else (to_xml, ".xml")
    return Response(
        content=write(project["name"], project["timeline"], media),
        media_type="application/xml; charset=utf-8",
        headers={"Content-Disposition": _content_disposition(project["name"], ending)},
    )


async def api_export_srt(request: Request):
    _, project, err = _load_editable_project(request)
    if err:
        return err
    lines = (project.get("result") or {}).get("segments", [])
    srt_text = to_srt(project["timeline"], lines)
    return Response(
        content=srt_text.encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": _content_disposition(project["name"], ".srt")},
    )


async def api_export_check(request: Request):
    _, project, err = _load_editable_project(request)
    if err:
        return err
    video_path = _export_video_path(project)
    if not video_path:
        return JSONResponse({"error": "The original video was moved or deleted."}, status_code=409)
    report = _probe_export_warnings(video_path)
    editing_copy = (project.get("result") or {}).get("editing_copy_path")
    report["has_editing_copy"] = bool(editing_copy and os.path.isfile(editing_copy))
    return JSONResponse(report)


async def api_export_editing_copy(request: Request):
    _, project, err = _load_editable_project(request)
    if err:
        return err
    video_path = project.get("video_path")
    if not video_path or not os.path.isfile(video_path):
        return JSONResponse({"error": "The original video was moved or deleted."}, status_code=409)
    Path(DOWNLOAD_DIR).mkdir(parents=True, exist_ok=True)
    needed = max(50 * 1024 * 1024, os.path.getsize(video_path) * 2)
    free = shutil.disk_usage(DOWNLOAD_DIR).free
    if free < needed:
        return JSONResponse(
            {"error": "Not enough free disk space to make an editing copy."}, status_code=507
        )
    runner: JobRunner = request.app.state.runner
    job_id = runner.start("editing_copy", {}, project_id=project["id"])
    return JSONResponse({"job_id": job_id}, status_code=202)


async def api_project_look(request: Request):
    _, project, err = _load_editable_project(request)
    if err:
        return err
    video_path = _export_video_path(project)
    if not video_path:
        return JSONResponse({"error": "The original video was moved or deleted."}, status_code=409)
    try:
        body = await request.json()
    except Exception:
        body = {}
    describe = bool(body.get("describe", False))
    allow_online = bool(body.get("allow_online", False))
    if describe and not _is_local() and not allow_online:
        return JSONResponse(
            {
                "error": "Pictures would leave this computer.",
                "needs_permission": True,
                "service": urlsplit(LLM_BASE_URL).hostname or LLM_BASE_URL,
            },
            status_code=409,
        )
    runner: JobRunner = request.app.state.runner
    job_id = runner.start("look", {"describe": describe}, project_id=project["id"])
    return JSONResponse({"job_id": job_id}, status_code=202)


async def api_project_shot_image(request: Request):
    project_id = request.path_params.get("id", "")
    index_str = request.path_params.get("index", "")
    if not _valid_id(project_id) or not index_str.isdigit():
        return JSONResponse({"error": "Not found."}, status_code=404)
    path = request.app.state.data_dir / "shots" / project_id / f"{int(index_str)}.jpg"
    if not path.is_file():
        return JSONResponse({"error": "Not found."}, status_code=404)
    return FileResponse(path, media_type="image/jpeg")


async def api_project_reel(request: Request):
    project_id = request.path_params.get("id", "")
    if not _valid_id(project_id):
        return JSONResponse({"error": "Project not found."}, status_code=404)
    store: Store = request.app.state.store
    project = store.project(project_id)
    if not project:
        return JSONResponse({"error": "Project not found."}, status_code=404)

    try:
        body = await request.json()
        user_request = str(body.get("request", "")).strip()
        replace = bool(body.get("replace", False))
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not user_request:
        return JSONResponse({"error": "Reel prompt description is required."}, status_code=400)
    if project.get("proposal") and not replace:
        return JSONResponse(
            {
                "error": "A suggestion is already waiting. Replace it?",
                "has_proposal": True,
            },
            status_code=409,
        )

    runner: JobRunner = request.app.state.runner
    job_id = runner.start("clip", {"request": user_request}, project_id=project_id)
    return JSONResponse({"job_id": job_id}, status_code=202)


async def api_project_download(request: Request):
    project_id = request.path_params.get("id", "")
    if not _valid_id(project_id):
        return JSONResponse({"error": "Project not found."}, status_code=404)
    store: Store = request.app.state.store
    project = store.project(project_id)
    if not project:
        return JSONResponse({"error": "Project not found."}, status_code=404)

    result = project.get("result") or {}
    format_type = request.path_params.get("format", "summary")

    if format_type == "summary":
        content = result.get("summary", "")
        return Response(
            content=content,
            media_type="text/plain",
            headers={"Content-Disposition": 'attachment; filename="video_summary.txt"'},
        )
    elif format_type == "transcript":
        content = result.get("transcript", "")
        return Response(
            content=content,
            media_type="text/plain",
            headers={"Content-Disposition": 'attachment; filename="transcript.txt"'},
        )
    elif format_type == "markdown":
        md = f"""# {result.get("title", project["name"])}

**{result.get("subtitle", "")}**

## Executive Summary
{result.get("summary", "")}

## Action Items
{result.get("action_items", "")}

## Key Decisions
{result.get("key_decisions", "")}

## Open Questions
{result.get("open_questions", "")}

## Full Transcript
{result.get("transcript", "")}
"""
        return Response(
            content=md,
            media_type="text/markdown",
            headers={"Content-Disposition": 'attachment; filename="video_intelligence_report.md"'},
        )
    elif format_type == "pdf":
        pdf_bytes = build_meeting_pdf(result, result.get("chat_history", []))
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="video_intelligence_report.pdf"'},
        )
    else:
        return JSONResponse({"error": f"Unknown format {format_type}"}, status_code=400)


async def api_serve_media(request: Request):
    folder = request.path_params.get("folder")
    filename = request.path_params.get("filename")

    allowed_folders = {"downloads": DOWNLOAD_DIR, "reels": REEL_DIR, "clips": "clips"}
    if folder not in allowed_folders:
        return JSONResponse({"error": "Forbidden"}, status_code=403)

    base = Path(allowed_folders[folder]).resolve()
    filepath = (base / filename).resolve()
    if filepath.parent != base or not filepath.is_file():
        return JSONResponse({"error": "File not found"}, status_code=404)

    return FileResponse(filepath, media_type="video/mp4")


# ----------------------------------------------------
# Application Setup
# ----------------------------------------------------


LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local_request(request) -> bool:
    origin = request.headers.get("origin")
    try:
        host = request.url.hostname
        return host in LOOPBACK_HOSTS and (
            not origin or urlsplit(origin).hostname in LOOPBACK_HOSTS
        )
    except ValueError:
        return False


class LocalOnlyMiddleware:
    """Reject requests from other websites and requests for non-loopback host names.

    CORS alone is not enough: it hides responses but still lets another site trigger a POST.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not is_local_request(Request(scope)):
            response = JSONResponse(
                {"error": "Relent only accepts requests from this computer."}, status_code=403
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


FRONTEND_DIST = Path(__file__).resolve().parent / "frontend" / "dist"


# Only these built files are served from the site root. Everything else lives in /assets.
FRONTEND_FILES = {
    "/": "index.html",
    "/app": "app.html",
    "/app.html": "app.html",
    "/favicon.svg": "favicon.svg",
    "/og.png": "og.png",
    "/robots.txt": "robots.txt",
    "/sitemap.xml": "sitemap.xml",
}


async def frontend_file(request: Request):
    file = FRONTEND_DIST / FRONTEND_FILES[request.url.path]
    if not file.is_file():
        return Response(
            "Not found. Build the frontend with npm ci and npm run build.", status_code=404
        )
    return FileResponse(file)


def _make_handlers(store: Store, data_dir: Path) -> dict:
    def handle_process(job: dict, report) -> dict:
        payload = job["payload"]
        source = payload["source"]
        temp_id = uuid4().hex
        try:
            result = run_pipeline(source, report=report, project_id=temp_id)
            report("Saving project", 0.96)
        except BaseException:
            vector_store.delete_vector_store(temp_id)
            raise

        video_path = result.get("video_path")
        media = None
        timeline = None
        if video_path and os.path.isfile(video_path):
            try:
                info = media_info(video_path)
                media = {
                    "seconds": info.get("seconds", 0.0),
                    "width": info.get("width", 0),
                    "height": info.get("height", 0),
                }
                if info.get("width", 0) > 0 and info.get("seconds", 0) > 0:
                    timeline = new_timeline(frame_rate(video_path), info["seconds"])
            except Exception:
                media = None
                timeline = None

        stored = {
            "title": result.get("title", ""),
            "subtitle": result.get("subtitle", ""),
            "transcript": result.get("transcript", ""),
            "segments": [
                {key: s[key] for key in ("start", "end", "text", "words") if key in s}
                for s in result.get("segments", [])
            ],
            "summary": result.get("summary", ""),
            "action_items": result.get("action_items", ""),
            "key_decisions": result.get("key_decisions", ""),
            "open_questions": result.get("open_questions", ""),
            "chat_history": [],
            "clips": [],
            "media": media,
        }
        if timeline:
            # Every later check needs to know who says each line, with or without a model.
            try:
                find_speakers(video_path, stored["segments"], report, 0.97)
            except JobCancelled:
                vector_store.delete_vector_store(temp_id)
                raise
        name = (
            (result.get("title") or "").strip()
            or (payload.get("name") or "").strip()
            or "Untitled video"
        )[:MAX_PROJECT_NAME]
        project_id = store.create_project(name, video_path, stored, timeline)

        temp_vec = vector_store.vector_db_path(temp_id)
        if temp_vec.is_file():
            final_vec = vector_store.vector_db_path(project_id)
            final_vec.parent.mkdir(parents=True, exist_ok=True)
            temp_vec.replace(final_vec)

        store._write("UPDATE jobs SET project_id = ? WHERE id = ?", (project_id, job["id"]))
        return {"project_id": project_id}

    def _save_rendered_clip(
        project_id: str,
        timeline: dict,
        revision: int,
        segments: list[dict],
        reel_path: str,
    ) -> str:
        filename = os.path.basename(reel_path)
        reel_url = f"/api/media/reels/{filename}"
        heard_ids = heard(timeline, segments)
        selected_segments = [
            {key: value for key, value in segments[i].items() if key != "words"}
            for i in heard_ids
            if 0 <= i < len(segments)
        ]
        script_text = build_script_text(selected_segments)
        clip = {
            "script": script_text,
            "reel_url": reel_url,
            "selected_segments": selected_segments,
            "revision": revision,
            "path": reel_path,
            "created_at": now(),
        }
        store.change_result(project_id, lambda latest: latest.setdefault("clips", []).append(clip))
        return reel_url

    def handle_clip(job: dict, report) -> dict:
        project_id = job.get("project_id")
        if not project_id or not _valid_id(project_id):
            raise ValueError("Project not found.")
        project = store.project(project_id)
        if not project:
            raise ValueError("Project not found.")
        if not project.get("timeline"):
            raise ValueError("This project has no picture to edit.")
        user_request = job["payload"]["request"]
        result = project.get("result") or {}
        segments = result.get("segments", [])
        if not segments:
            raise RuntimeError("No transcript segments available to build a suggestion.")
        report("Choosing moments", 0.25)
        try:
            selected, info = select_segments_with_info(
                segments, user_request, about(project["name"], result.get("summary", ""))
            )
        except ReelSelectionError as exc:
            raise RuntimeError(str(exc)) from exc
        numbers = {line["start"]: number for number, line in enumerate(segments)}
        chosen = [numbers[line["start"]] for line in selected]
        seconds = _parse_target_seconds(user_request)
        report("Reading the video a second time", 0.5)
        readings = finder.second_readings(segments, user_request, seconds, project["name"], chosen)
        places = [reading.piece for reading in readings if reading.piece]
        if not chosen and not places:
            raise RuntimeError("No matching content was found in the transcript for that request.")
        report("Finding a good start and stop", 0.7)
        # A clip must start where its thought starts, and stop after its point.
        found = clip_versions(
            segments, chosen, user_request, seconds, project["name"], tuple(places)
        )
        if not found:
            raise RuntimeError("No matching content was found in the transcript for that request.")
        found, moved = finder.better_first(
            segments, found, readings, user_request, seconds, project["name"]
        )
        versions = []
        for version in found:
            kept = version.lines
            parts = kept_ranges([{**segments[number], "line": number} for number in kept], segments)
            reasons = [
                ("Found in a second reading" if version.read else "")
                or describe_range(start, end, segments, info)
                for start, end in parts
            ]
            reasons = [
                reason + also_kept(start, end, segments, version.added)
                for reason, (start, end) in zip(reasons, parts, strict=True)
            ]
            by = "reading" if version.read else "search"
            versions.append({"lines": kept, "reasons": reasons, "by": by})
        versions[0]["check"] = finder.check(found[0], readings, moved)
        proposal = clip_with_versions(
            project["timeline"], project["revision"], segments, versions, user_request
        )
        check_meaning(project, proposal, report)
        store.set_proposal(project_id, proposal)
        return {"project_id": project_id, "proposal_id": proposal["id"]}

    def handle_render(job: dict, report) -> dict:
        project_id = job.get("project_id")
        if not project_id or not _valid_id(project_id):
            raise ValueError("Project not found.")
        project = store.project(project_id)
        if not project:
            raise ValueError("Project not found.")
        if not project.get("timeline"):
            raise ValueError("This project has no picture to edit.")
        timeline = project["timeline"]
        revision = project["revision"]
        model = meaning.service()
        if model and not job["payload"].get("anyway"):
            with_speakers(project, report, 0.1)
            known = _saved_answers(project)["known"]
            lines = (project.get("result") or {}).get("segments", [])
            try:
                meaning.check_edit(
                    timeline, lines, model, known, MAX_RENDER_QUESTIONS, checking(report, 0.2)
                )
            finally:
                save_answers(project_id, known)
            project = store.project(project_id)
        if not job["payload"].get("anyway"):
            found = _open_findings(_meaning_state({**project, "timeline": timeline}))
            if found:
                # The user sees them first and decides. Nothing is rendered yet.
                return {"project_id": project_id, "reel_url": None, "meaning": len(found)}
        result = project.get("result") or {}
        segments = result.get("segments", [])
        source, crops, plan = project.get("video_path"), None, None
        if caption_plan.needed(timeline):
            # The same plan as in the player. When the player has it already, this takes no time.
            plan = caption_plan.make(
                data_dir / "captions" / project_id, source, timeline, segments, report
            )
            crops = plan["crops"]
        elif timeline.get("shape") != "source" and timeline.get("crop_x") is None:
            crops = vision.follow_faces(source, timeline, report)
        report("Rendering video", 0.4)
        folder = data_dir / "captions" / project_id
        colors = caption_plan.colors_of(folder, source, timeline, report)
        reel_path = render_timeline(
            source, timeline, segments, crops=crops, report=report, plan=plan, colors=colors
        )
        report("Saving video", 0.9)
        reel_url = _save_rendered_clip(project_id, timeline, revision, segments, reel_path)
        return {"project_id": project_id, "reel_url": reel_url, "revision": revision}

    def handle_caption_plan(job: dict, report) -> dict:
        project_id = job.get("project_id")
        project = store.project(project_id) if project_id and _valid_id(project_id) else None
        if not project or not project.get("timeline"):
            raise ValueError("This project has no picture to edit.")
        if caption_plan.needed(project["timeline"]):
            lines = (project.get("result") or {}).get("segments", [])
            folder = data_dir / "captions" / project_id
            source = project.get("video_path")
            caption_plan.make(folder, source, project["timeline"], lines, report)
        return {"project_id": project_id}

    def handle_color_look(job: dict, report) -> dict:
        project_id = job.get("project_id")
        project = store.project(project_id) if project_id and _valid_id(project_id) else None
        if not project or not project.get("timeline"):
            raise ValueError("This project has no picture to edit.")
        source = project.get("video_path")
        if not source or not os.path.isfile(source):
            raise ValueError("The original video was moved or deleted.")
        folder = data_dir / "captions" / project_id

        def looking(_, progress: float) -> None:
            report("Looking at the colors of each camera", progress)

        caption_plan.studied(folder, source, project["timeline"], looking)
        return {"project_id": project_id}

    def handle_caption_preview(job: dict, report) -> dict:
        project_id = job.get("project_id")
        project = store.project(project_id) if project_id and _valid_id(project_id) else None
        if not project or not project.get("timeline"):
            raise ValueError("This project has no picture to edit.")
        lines = (project.get("result") or {}).get("segments", [])
        timeline = project["timeline"]
        rate = Fraction(timeline["rate"])
        at = job["payload"]["at"]
        # Start where someone speaks. A preview without words shows nothing.
        words = output_words(timeline, lines)
        if not words:
            raise RuntimeError("There is no speech in this edit, so there is nothing to show.")
        spoken = [frame for word in words if (frame := round(word["start"] * rate)) >= at]
        first = min(spoken) if spoken else round(words[0]["start"] * rate)
        part = part_of(timeline, first - round(rate / 5), round(PREVIEW_SECONDS * rate))
        part |= {"captions": True, "caption_style": job["payload"]["style"]}
        if job["payload"].get("color"):
            part["caption_color"] = job["payload"]["color"]
        else:
            # The usual color of this style, not the one that the edit has for another style.
            part.pop("caption_color", None)
        lines = lines_in(timeline, part, lines)
        source, crops = project.get("video_path"), None
        if part["shape"] != "source" and part.get("crop_x") is None:
            crops = vision.follow_faces(source, part, report)
        report("Making the preview", 0.4)
        _delete_caption_previews(project_id)
        name = f"caption_preview_{project_id}_{uuid4().hex[:8]}.mp4"
        # The preview has the colors of the edit too, when they are known already.
        folder = data_dir / "captions" / project_id
        colors = caption_plan.colors_of(folder, source, timeline, report)
        render_timeline(
            source, part, lines, crops=crops, output_name=name, report=report, colors=colors
        )
        return {"project_id": project_id, "preview_url": f"/api/media/reels/{name}"}

    def find_speakers(source: str, segments: list[dict], report, at: float) -> bool:
        """Write "speaker" to each line. False when it did not work. The app also works without."""
        if not segments:
            return False
        report("Finding the speakers", at)
        try:
            found = voices.in_video(
                source, segments, lambda part: report("Finding the speakers", at)
            )
        except JobCancelled:
            raise
        except Exception as exc:
            print(f"Could not find the speakers: {exc}")
            return False
        for line, who in zip(segments, found, strict=True):
            line["speaker"] = who
        return True

    def with_speakers(project: dict, report, at: float) -> list[dict]:
        """The transcript lines. The first time, find out who says each line."""
        segments = (project.get("result") or {}).get("segments", [])
        source = project.get("video_path")
        if not segments or all("speaker" in line for line in segments):
            return segments
        if not source or not os.path.isfile(source):
            return segments
        if not find_speakers(source, segments, report, at):
            return segments

        def change(result: dict) -> None:
            for line, known in zip(result.get("segments", []), segments, strict=False):
                line["speaker"] = known["speaker"]

        saved = store.change_result(project["id"], change)
        project["result"] = saved or project["result"]
        return project["result"]["segments"]

    def save_answers(project_id: str, known: dict) -> None:
        def change(result: dict) -> None:
            saved = result.setdefault("meaning", {})
            answers = {**(saved.get("known") or {}), **known}
            saved["known"] = dict(list(answers.items())[-meaning.SAVED_ANSWERS :])

        store.change_result(project_id, change)

    def checking(report, at: float):
        return lambda done, total: report(f"Checking the meaning: {done + 1} of {total}", at)

    def check_meaning(project: dict, proposal: dict, report) -> None:
        model = meaning.service()
        if not model:
            return
        segments = with_speakers(project, report, 0.85)
        report("Checking the meaning", 0.9)
        known = _saved_answers(project)["known"]
        meaning.check(
            project["timeline"], segments, proposal, model, known, report=checking(report, 0.9)
        )
        save_answers(project["id"], known)

    def handle_meaning(job: dict, report) -> dict:
        project = store.project(job.get("project_id") or "")
        model = meaning.service()
        if not project or not project.get("timeline") or not model:
            raise ValueError("Project not found.")
        report("Checking the meaning", 0.1)
        segments = with_speakers(project, report, 0.1)
        known = _saved_answers(project)["known"]
        progress = checking(report, 0.5)
        try:
            if project.get("proposal"):
                draft = project["proposal"]
                meaning.check(
                    project["timeline"], segments, draft, model, known, MAX_QUESTIONS, progress
                )
                note = draft["meaning"]["note"]
            else:
                state = meaning.check_edit(
                    project["timeline"], segments, model, known, MAX_QUESTIONS, progress
                )
                note = state["note"]
        finally:
            save_answers(project["id"], known)

        def newest(proposal: dict) -> None:
            # The user may have changed the suggestion while the model was thinking.
            meaning.check(project["timeline"], segments, proposal, model, known, ask=0)
            proposal["meaning"]["note"] = note

        store.change_proposal(project["id"], newest)
        return {"project_id": project["id"], "note": note}

    def choose_zooms(project: dict, kind: str, strength: str, often: str, report) -> list[dict]:
        """The zooms that fit this edit best. What the pictures show is kept for captions too."""
        source, timeline = project.get("video_path"), project["timeline"]
        if not source or not os.path.isfile(source):
            raise ValueError("The original video was moved or deleted.")
        folder = data_dir / "captions" / project["id"]
        segments = (project.get("result") or {}).get("segments", [])
        crops = caption_plan.crops_of(folder, source, timeline, report)
        with caption_plan.open_looks(folder, source, timeline["rate"]) as looks:
            vision.look_at_pieces(source, timeline, looks, report)
            report("Choosing the words", 0.8)
            sound = read_sound(source, 0, timeline_seconds(timeline, timeline["length"]))
            boxes = Boxes(source, timeline, crops)
            # Where the captions stand, so that a zoom goes where there is room for it.
            styled = timeline["captions"] and timeline.get("caption_style", "clean") != "clean"
            words = plan_captions(source, timeline, segments, crops, looks) if styled else None
            captions = caption_boxes(timeline, segments, words)
            # A vertical video goes to the speaker already.
            wide = timeline["shape"] == "source"
            talks = (
                caption_plan.speakers_of(folder, source, timeline, looks, report) if wide else []
            )
            return zoom.plan(
                timeline, segments, looks, boxes, sound, kind, strength, often, captions, talks
            )

    def handle_zoom_auto(job: dict, report) -> dict:
        project_id, asked = job.get("project_id"), job["payload"]
        project = store.project(project_id) if project_id and _valid_id(project_id) else None
        if not project or not project.get("timeline"):
            raise ValueError("This project has no picture to edit.")
        zooms = choose_zooms(project, asked["kind"], asked["strength"], asked["often"], report)
        return {"project_id": project_id, "zooms": zooms, "revision": project["revision"]}

    def handle_word_check(job: dict, report) -> dict:
        project_id, asked = job.get("project_id"), job["payload"]
        project = store.project(project_id) if project_id and _valid_id(project_id) else None
        if not project or not os.path.isfile(project.get("video_path") or ""):
            raise ValueError("The original video was moved or deleted.")
        lines = (project.get("result") or {}).get("segments", [])
        report("Loading the speech model", 0.05)
        words = wordcheck.listen(
            project["video_path"], lines, asked["words"], project["name"], asked["second"], report
        )
        return {"project_id": project_id, "words": words}

    def handle_edit(job: dict, report) -> dict:
        project_id = job.get("project_id")
        if not project_id or not _valid_id(project_id):
            raise ValueError("Project not found.")
        project = store.project(project_id)
        if not project:
            raise ValueError("Project not found.")
        if not project.get("timeline"):
            raise ValueError("This project has no picture to edit.")
        user_request = job["payload"]["request"]
        result = dict(project.get("result") or {})
        segments = result.get("segments", [])
        about_color, left = color_chat.split_request(
            user_request,
            lambda part: is_command(part) or zoom_chat.wanted(part) or bool(cleanup.wanted(part)),
        )
        color_edits, color_reply = [], ""
        if about_color:
            color_edits, color_reply = color_chat.plan_color(about_color, project["timeline"])
        whole_request, user_request = user_request, left
        kinds = cleanup.wanted(user_request)
        others, zoom_edits, zoom_reply = user_request, [], ""
        if not kinds and zoom_chat.wanted(user_request):
            report("Planning zooms", 0.1)
            about_zooms, others = zoom_chat.split_request(user_request, is_command)
            zoom_edits, zoom_reply = zoom_chat.plan_zooms(
                about_zooms,
                project["timeline"],
                segments,
                lambda kind, often: choose_zooms(project, kind, "normal", often, report),
            )
        if not user_request:
            edits, reply, refused = [], "", []
        elif zoom_edits or zoom_reply:
            edits, reply, refused = [], "", []
            if others:
                report("Planning edits", 0.5)
                edits, reply, refused = plan_edits(
                    others,
                    project["timeline"],
                    segments,
                    seen=result.get("seen", []),
                    video=about(project["name"], result.get("summary", "")),
                )
            edits, reply = [*edits, *zoom_edits], " ".join(filter(None, [reply, zoom_reply]))
        elif kinds:
            source = project.get("video_path")
            if not source or not os.path.isfile(source):
                raise ValueError("The original video was moved or deleted.")
            report("Listening for pauses", 0.3)
            length = timeline_seconds(project["timeline"], project["timeline"]["length"])
            sound = read_sound(source, 0, length)
            edits, reply = cleanup.plan(kinds, project["timeline"], segments, sound)
            refused = []
        else:
            report("Planning edits", 0.3)
            edits, reply, refused = plan_edits(
                user_request,
                project["timeline"],
                segments,
                seen=result.get("seen", []),
                video=about(project["name"], result.get("summary", "")),
            )
        user_request = whole_request
        edits = [*edits, *color_edits]
        reply = " ".join(filter(None, [reply, color_reply]))
        report("Checking cuts", 0.8)
        proposal = make_proposal(
            project["timeline"],
            project["revision"],
            segments,
            edits,
            user_request,
            reply=reply,
        )
        if refused:
            proposal["problems"] = list(proposal.get("problems", [])) + list(refused)
        if not proposal["changes"]:
            message = reply.strip() or "I found nothing to change for that request."
            _remember_request(
                store,
                project_id,
                user_request,
                "nothing changed",
                reply=message,
                problems=proposal["problems"],
            )
            return {
                "project_id": project_id,
                "proposal_id": None,
                "reply": message,
                "problems": proposal["problems"],
            }
        check_meaning(project, proposal, report)
        store.set_proposal(project_id, proposal)
        return {"project_id": project_id, "proposal_id": proposal["id"], "reply": reply}

    def handle_editing_copy(job: dict, report) -> dict:
        project_id = job.get("project_id")
        if not project_id or not _valid_id(project_id):
            raise ValueError("Project not found.")
        project = store.project(project_id)
        if not project or not project.get("timeline"):
            raise ValueError("This project has no picture to edit.")
        source = project.get("video_path")
        if not source or not os.path.isfile(source):
            raise ValueError("The original video was moved or deleted.")
        timeline = project["timeline"]
        rate = Fraction(timeline["rate"])
        frames = timeline["length"]
        Path(DOWNLOAD_DIR).mkdir(parents=True, exist_ok=True)
        out_path = str(Path(DOWNLOAD_DIR) / f"editing_copy_{uuid4().hex}.mp4")
        report("Making editing copy", 0.3)
        run_ffmpeg_on_video(
            [
                "-i",
                source,
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-vf",
                f"fps={rate}:start_time=0,tpad=stop_mode=clone:stop=-1,trim=end_frame={frames}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                out_path,
            ],
            source,
            "Could not make an editing copy.",
        )
        store.change_result(
            project_id, lambda latest: latest.update({"editing_copy_path": out_path})
        )
        return {"project_id": project_id, "has_editing_copy": True}

    def handle_look(job: dict, report) -> dict:
        project_id = job.get("project_id")
        if not project_id or not _valid_id(project_id):
            raise ValueError("Project not found.")
        project = store.project(project_id)
        if not project or not project.get("timeline"):
            raise ValueError("This project has no picture to edit.")
        video_path = project.get("video_path")
        if not video_path or not os.path.isfile(video_path):
            raise ValueError("The original video was moved or deleted.")
        describe = bool(job["payload"].get("describe", False))
        length = timeline_seconds(project["timeline"], project["timeline"]["length"])
        seen = vision.look(video_path, length, report, describe=describe)
        shots_dir = data_dir / "shots" / project_id
        shots_dir.mkdir(parents=True, exist_ok=True)
        for index, entry in enumerate(seen):
            mid = (entry["start"] + entry["end"]) / 2
            thumb = shots_dir / f"{index}.jpg"
            try:
                vision.save_frame(video_path, mid, thumb)
                entry["thumb"] = f"/api/projects/{project_id}/shots/{index}.jpg"
            except Exception:
                entry["thumb"] = None
        store.change_result(project_id, lambda latest: latest.update({"seen": seen}))
        return {"project_id": project_id, "shots": len(seen)}

    return {
        "process": handle_process,
        "clip": handle_clip,
        "render": handle_render,
        "caption_preview": handle_caption_preview,
        "caption_plan": handle_caption_plan,
        "zoom_auto": handle_zoom_auto,
        "color_look": handle_color_look,
        "word_check": handle_word_check,
        "edit": handle_edit,
        "editing_copy": handle_editing_copy,
        "look": handle_look,
        "meaning": handle_meaning,
    }


def create_app(
    data_dir: str | os.PathLike | None = None,
    vector_dir: str | os.PathLike | None = None,
) -> Starlette:
    if vector_dir is not None:
        vector_store.DATABASE_DIR = Path(vector_dir)
    base_dir = (
        Path(data_dir) if data_dir is not None else Path(os.getenv("RELENT_DATA_DIR") or "data")
    )
    store = Store(base_dir / "relent.db")
    runner = JobRunner(store, _make_handlers(store, base_dir))

    routes = [
        Route("/api/health", api_health, methods=["GET"]),
        Route("/api/process", api_process, methods=["POST"]),
        Route("/api/jobs", api_list_jobs, methods=["GET"]),
        Route("/api/jobs/{id}", api_get_job, methods=["GET"]),
        Route("/api/jobs/{id}/cancel", api_cancel_job, methods=["POST"]),
        Route("/api/projects", api_list_projects, methods=["GET"]),
        Route("/api/projects/{id}", api_get_project, methods=["GET"]),
        Route("/api/projects/{id}", api_rename_project, methods=["PATCH"]),
        Route("/api/projects/{id}", api_delete_project, methods=["DELETE"]),
        Route("/api/projects/{id}/video", api_project_video, methods=["GET"]),
        Route("/api/projects/{id}/chat", api_project_chat, methods=["POST"]),
        Route("/api/projects/{id}/reel", api_project_reel, methods=["POST"]),
        Route("/api/projects/{id}/edit-request", api_project_edit_request, methods=["POST"]),
        Route("/api/projects/{id}/edits", api_project_edit, methods=["POST"]),
        Route("/api/projects/{id}/words", api_project_correct, methods=["POST"]),
        Route("/api/projects/{id}/word-check", api_project_word_check, methods=["GET", "POST"]),
        Route("/api/projects/{id}/undo", api_project_undo, methods=["POST"]),
        Route("/api/projects/{id}/redo", api_project_redo, methods=["POST"]),
        Route("/api/projects/{id}/versions", api_project_versions, methods=["GET"]),
        Route("/api/projects/{id}/versions", api_project_save_version, methods=["POST"]),
        Route(
            "/api/projects/{id}/versions/{version_id}/restore",
            api_project_restore_version,
            methods=["POST"],
        ),
        Route("/api/projects/{id}/proposal", api_project_patch_proposal, methods=["PATCH"]),
        Route("/api/projects/{id}/find-sheet", api_project_find_sheet, methods=["POST"]),
        Route("/api/projects/{id}/find-answer", api_project_find_answer, methods=["POST"]),
        Route("/api/projects/{id}/proposal/version", api_project_choose_version, methods=["POST"]),
        Route("/api/projects/{id}/proposal/preview", api_project_preview_proposal, methods=["GET"]),
        Route("/api/projects/{id}/proposal/apply", api_project_apply_proposal, methods=["POST"]),
        Route("/api/projects/{id}/proposal", api_project_delete_proposal, methods=["DELETE"]),
        Route("/api/projects/{id}/caption-plan", api_project_caption_plan, methods=["POST"]),
        Route("/api/projects/{id}/color-plan", api_project_color_plan, methods=["POST"]),
        Route("/api/projects/{id}/color-options", api_project_color_options, methods=["POST"]),
        Route("/api/projects/{id}/zoom-auto", api_project_zoom_auto, methods=["POST"]),
        Route("/api/caption-font", api_caption_font, methods=["GET"]),
        Route("/api/caption-font/{name}", api_caption_font, methods=["GET"]),
        Route("/api/projects/{id}/meaning", api_project_meaning, methods=["POST"]),
        Route("/api/projects/{id}/meaning/fine", api_project_meaning_fine, methods=["POST"]),
        Route("/api/projects/{id}/review-sheet", api_project_review_sheet, methods=["GET"]),
        Route("/api/projects/{id}/review-answer", api_project_review_answer, methods=["POST"]),
        Route("/api/projects/{id}/review-repair", api_project_review_repair, methods=["POST"]),
        Route("/api/projects/{id}/render", api_project_render, methods=["POST"]),
        Route("/api/projects/{id}/caption-preview", api_project_caption_preview, methods=["POST"]),
        Route("/api/projects/{id}/export/timeline.xml", api_export_xml, methods=["GET"]),
        Route("/api/projects/{id}/export/timeline.fcpxml", api_export_xml, methods=["GET"]),
        Route("/api/projects/{id}/export/captions.srt", api_export_srt, methods=["GET"]),
        Route("/api/projects/{id}/export/check", api_export_check, methods=["GET"]),
        Route("/api/projects/{id}/export/editing-copy", api_export_editing_copy, methods=["POST"]),
        Route("/api/projects/{id}/look", api_project_look, methods=["POST"]),
        Route("/api/projects/{id}/shots/{index}.jpg", api_project_shot_image, methods=["GET"]),
        Route("/api/projects/{id}/download/{format}", api_project_download, methods=["GET"]),
        Route("/api/media/{folder}/{filename}", api_serve_media, methods=["GET"]),
    ]

    if (FRONTEND_DIST / "assets").is_dir():
        routes.extend(
            [
                *(Route(path, frontend_file) for path in FRONTEND_FILES),
                Mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets")),
            ]
        )

    debug = os.getenv("DEBUG", "false").lower() in ("true", "1")
    application = Starlette(
        debug=debug,
        routes=routes,
        middleware=[Middleware(LocalOnlyMiddleware)],
    )
    application.state.store = store
    application.state.runner = runner
    application.state.data_dir = base_dir
    return application


app = create_app()


# Windows gives this error when Hyper-V, WSL or Docker reserved the ports that Python needs.
PORTS_ARE_BLOCKED = 10013
# Windows gives the ports in order and reserves them in blocks of 100, often several in a row.
PORT_TRIES = 600


def _try_other_ports() -> None:
    """The event loop of Python needs two connected sockets. Take new ones when a port is blocked."""
    pair = socket.socketpair

    def again(*args, **options):
        for _ in range(PORT_TRIES):
            try:
                return pair(*args, **options)
            except OSError as exc:
                if getattr(exc, "winerror", None) != PORTS_ARE_BLOCKED:
                    raise
        return pair(*args, **options)

    socket.socketpair = again


def main():
    """Launch the Relent AI API server."""
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    reload = os.getenv("RELOAD", "false").lower() in ("true", "1")

    print(f"🚀 Relent AI Backend Server starting on http://{host}:{port}")
    if sys.platform == "win32":
        _try_other_ports()
    try:
        uvicorn.run("server:app", host=host, port=port, reload=reload)
    except OSError as exc:
        if getattr(exc, "winerror", None) != PORTS_ARE_BLOCKED:
            raise
        raise SystemExit(
            "Windows does not let Relent open a connection (error 10013). Restart the computer.\n"
            "If that does not help, open PowerShell as administrator and run:\n"
            "  net stop winnat\n"
            "  net start winnat"
        ) from exc


if __name__ == "__main__":
    main()
