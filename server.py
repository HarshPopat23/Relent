import asyncio
import os
import re
import sys
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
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

from core import vector_store
from core.llm import LLM_BASE_URL, LLM_FALLBACK_MODEL, LLM_MODEL
from core.projects import JobRunner, Store, now
from core.rag_engine import TranscriptChat, ask_question
from core.timeline import new_timeline
from core.transcriber import SPEECH_MODEL
from core.video_clipper import REEL_DIR
from main import run_pipeline, run_reel_pipeline
from utils.audio_processor import AUDIO_ONLY_EXTS, DOWNLOAD_DIR
from utils.ffmpeg import frame_rate, media_info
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


def _serialize_project(project: dict) -> dict:
    """Return everything the UI needs for a project without exposing disk paths."""
    result = project.get("result") or {}
    video_path = project.get("video_path")
    has_video = bool(video_path and os.path.isfile(video_path))
    segments = [
        {"start": item["start"], "end": item["end"], "text": item["text"]}
        for item in result.get("segments", [])
    ]
    clips = [
        {
            "script": clip.get("script", ""),
            "reel_url": clip.get("reel_url"),
            "selected_segments": clip.get("selected_segments", []),
            "created_at": clip.get("created_at"),
        }
        for clip in result.get("clips", [])
    ]
    return {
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
        "clips": clips,
        "media": result.get("media"),
    }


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
    return JSONResponse(_serialize_project(project))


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
    vector_store.delete_vector_store(project_id)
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

    history = list(result.get("chat_history", []))
    history.append({"question": question, "answer": answer})
    result["chat_history"] = history
    store.save_result(project_id, result)
    return JSONResponse({"question": question, "answer": answer, "history": history})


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
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not user_request:
        return JSONResponse({"error": "Reel prompt description is required."}, status_code=400)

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


def _make_handlers(store: Store) -> dict:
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
                {"start": s["start"], "end": s["end"], "text": s["text"]}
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

    def handle_clip(job: dict, report) -> dict:
        project_id = job.get("project_id")
        if not project_id or not _valid_id(project_id):
            raise ValueError("Project not found.")
        project = store.project(project_id)
        if not project:
            raise ValueError("Project not found.")
        user_request = job["payload"]["request"]
        report("Choosing moments", 0.2)
        reel_result = run_reel_pipeline(
            {**(project.get("result") or {}), "video_path": project.get("video_path")},
            user_request,
        )
        if reel_result.get("error"):
            raise RuntimeError(reel_result["error"])
        reel_path = reel_result.get("reel_path")
        reel_url = None
        if reel_path and os.path.exists(reel_path):
            filename = os.path.basename(reel_path)
            reel_url = f"/api/media/reels/{filename}"
        report("Saving clip", 0.9)
        result = dict(project.get("result") or {})
        clips = list(result.get("clips", []))
        clips.append(
            {
                "script": reel_result.get("script", ""),
                "reel_url": reel_url,
                "selected_segments": reel_result.get("selected_segments", []),
                "path": reel_path,
                "created_at": now(),
            }
        )
        result["clips"] = clips
        store.save_result(project_id, result)
        return {"project_id": project_id, "reel_url": reel_url}

    return {"process": handle_process, "clip": handle_clip}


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
    runner = JobRunner(store, _make_handlers(store))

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
    return application


app = create_app()


def main():
    """Launch the Relent AI API server."""
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    reload = os.getenv("RELOAD", "false").lower() in ("true", "1")

    print(f"🚀 Relent AI Backend Server starting on http://{host}:{port}")
    uvicorn.run("server:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    main()
