import asyncio
import os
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

from core.llm import LLM_BASE_URL, LLM_FALLBACK_MODEL, LLM_MODEL
from core.rag_engine import ask_question
from core.transcriber import SPEECH_MODEL
from main import run_pipeline, run_reel_pipeline
from utils.audio_processor import AUDIO_ONLY_EXTS, DOWNLOAD_DIR
from utils.youtube import youtube_url

# In-memory storage for active video session
session_state = {
    "result": None,
    "chat_history": [],
    "last_reel": None,
    "source_media": None,
}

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


# ----------------------------------------------------
# API Route Handlers
# ----------------------------------------------------


async def api_health(request):
    return JSONResponse(
        {
            "status": "online",
            "model": LLM_MODEL,
            "fallback_model": LLM_FALLBACK_MODEL,
            "speech_model": SPEECH_MODEL,
            "base_url": LLM_BASE_URL,
            "has_active_video": session_state["result"] is not None,
        }
    )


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
    path = Path(DOWNLOAD_DIR) / f"upload_{uuid4().hex}{suffix}"
    try:
        with path.open("wb") as target:
            while chunk := await uploaded_file.read(UPLOAD_CHUNK_BYTES):
                await asyncio.to_thread(target.write, chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def publish_source(video_path: str | None) -> str | None:
    """Expose only the active source video, under an unguessable URL."""
    session_state["source_media"] = None
    if not video_path or not os.path.isfile(video_path):
        return None
    media_id = uuid4().hex
    session_state["source_media"] = {"id": media_id, "path": os.path.abspath(video_path)}
    return f"/api/media/source/{media_id}"


async def api_source_media(request):
    media = session_state.get("source_media")
    if not media or request.path_params["media_id"] != media["id"]:
        return JSONResponse({"error": "File not found"}, status_code=404)
    if not os.path.isfile(media["path"]):
        return JSONResponse({"error": "File not found"}, status_code=404)
    suffix = Path(media["path"]).suffix.lower()
    return FileResponse(media["path"], media_type=VIDEO_MEDIA_TYPES.get(suffix, "video/mp4"))


async def api_process(request):
    """Process YouTube URL, local file, or multipart file upload."""
    content_type = request.headers.get("content-type", "")
    source = ""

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

    try:
        # Run blocking video pipeline in worker thread
        result = await asyncio.to_thread(run_pipeline, source)
        session_state["result"] = result
        session_state["chat_history"] = []
        session_state["last_reel"] = None

        # Build media URL if video file exists
        video_url = publish_source(result.get("video_path"))

        return JSONResponse(
            {
                "success": True,
                "title": result.get("title", ""),
                "subtitle": result.get("subtitle", ""),
                "summary": result.get("summary", ""),
                "action_items": result.get("action_items", ""),
                "key_decisions": result.get("key_decisions", ""),
                "open_questions": result.get("open_questions", ""),
                "transcript": result.get("transcript", ""),
                "video_url": video_url,
                "segments": [
                    {"start": item["start"], "end": item["end"], "text": item["text"]}
                    for item in result.get("segments", [])
                ],
                "segments_count": len(result.get("segments", [])),
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


async def api_chat(request):
    if not session_state.get("result") or not session_state["result"].get("rag_chain"):
        return JSONResponse(
            {"error": "No video has been processed yet. Please process a video first."},
            status_code=400,
        )

    try:
        body = await request.json()
        question = body.get("question", "").strip()
        if not question:
            return JSONResponse({"error": "Question cannot be empty"}, status_code=400)

        rag_chain = session_state["result"]["rag_chain"]
        answer = await asyncio.to_thread(ask_question, rag_chain, question)

        session_state["chat_history"].append(
            {
                "question": question,
                "answer": answer,
            }
        )

        return JSONResponse(
            {
                "question": question,
                "answer": answer,
                "history": session_state["chat_history"],
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


async def api_reel(request):
    if not session_state.get("result"):
        return JSONResponse(
            {"error": "No video available. Process a video first."}, status_code=400
        )

    try:
        body = await request.json()
        user_request = body.get("request", "").strip()
        if not user_request:
            return JSONResponse({"error": "Reel prompt description is required."}, status_code=400)

        reel_result = await asyncio.to_thread(
            run_reel_pipeline, session_state["result"], user_request
        )

        reel_url = None
        if reel_result.get("reel_path") and os.path.exists(reel_result["reel_path"]):
            filename = os.path.basename(reel_result["reel_path"])
            reel_url = f"/api/media/reels/{filename}"

        session_state["last_reel"] = reel_result

        return JSONResponse(
            {
                "script": reel_result.get("script", ""),
                "reel_url": reel_url,
                "selected_segments": reel_result.get("selected_segments", []),
                "error": reel_result.get("error"),
            },
            status_code=422 if reel_result.get("error") else 200,
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


async def api_download(request):
    format_type = request.path_params.get("format", "summary")
    result = session_state.get("result")

    if not result:
        return JSONResponse({"error": "No processed video found."}, status_code=404)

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
        md = f"""# {result.get("title", "Video Report")}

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
        pdf_bytes = build_meeting_pdf(result, session_state.get("chat_history", []))
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="video_intelligence_report.pdf"'},
        )
    else:
        return JSONResponse({"error": f"Unknown format {format_type}"}, status_code=400)


async def api_serve_media(request):
    folder = request.path_params.get("folder")
    filename = request.path_params.get("filename")

    allowed_folders = {"downloads": "downloads", "reels": "reels", "clips": "clips"}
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


middleware = [Middleware(LocalOnlyMiddleware)]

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


async def frontend_file(request):
    file = FRONTEND_DIST / FRONTEND_FILES[request.url.path]
    if not file.is_file():
        return Response(
            "Not found. Build the frontend with npm ci and npm run build.", status_code=404
        )
    return FileResponse(file)


routes = [
    Route("/api/health", api_health, methods=["GET"]),
    Route("/api/process", api_process, methods=["POST"]),
    Route("/api/chat", api_chat, methods=["POST"]),
    Route("/api/reel", api_reel, methods=["POST"]),
    Route("/api/download/{format}", api_download, methods=["GET"]),
    Route("/api/media/source/{media_id}", api_source_media, methods=["GET"]),
    Route("/api/media/{folder}/{filename}", api_serve_media, methods=["GET"]),
]

if (FRONTEND_DIST / "assets").is_dir():
    routes.extend(
        [
            *(Route(path, frontend_file) for path in FRONTEND_FILES),
            Mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets")),
        ]
    )

DEBUG = os.getenv("DEBUG", "false").lower() in ("true", "1")

app = Starlette(debug=DEBUG, routes=routes, middleware=middleware)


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
