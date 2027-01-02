# Relent AI Architecture Deep Dive

This document provides a technical overview of **Relent AI**'s modular architecture, data flow, and underlying processing mechanisms.

---

## 1. High-Level Architecture Diagram

```mermaid
graph TB
    subgraph Client["Client Layer"]
        React["Modern React 19 Frontend (Vite)"]
        Streamlit["Streamlit Dashboard"]
        CLI["CLI Tool (main.py)"]
    end

    subgraph API["Backend Service Layer (Starlette / Uvicorn)"]
        HealthEndpoint["/api/health"]
        ProcessEndpoint["/api/process"]
        ChatEndpoint["/api/chat"]
        ReelEndpoint["/api/reel"]
        ExportEndpoint["/api/download/{format}"]
        MediaEndpoint["/api/media/source/{media_id} & /api/media/{folder}/{filename}"]
    end

    subgraph AudioEngine["Audio Ingestion & Chunking"]
        YTDLP["yt-dlp Downloader"]
        Converter["FFmpeg 16kHz Mono Converter"]
        Chunker["Offset-Preserving Chunker (10 min)"]
    end

    subgraph Speech["Speech-To-Text Engine"]
        Whisper["Parakeet TDT 0.6B v2 + Silero VAD"]
        TranscriptMerge["Segment Assembler & Cache"]
    end

    subgraph LLM["LLM Intelligence & Search Layer"]
        Summarizer["Map-Reduce Summarizer"]
        Extractor["Action Items, Decisions & Questions"]
        SegmentSelector["Constraint-Aware Segment Filter"]
        RAG["sqlite-vec Vector Store + RAG Q&A"]
    end

    subgraph VideoEngine["Video Synthesis Engine"]
        SubclipCutter["FFmpeg Stream Cutter"]
        ConcatEngine["FFmpeg Concat Demuxer"]
    end

    Client --> API
    ProcessEndpoint --> AudioEngine
    AudioEngine --> Speech
    Speech --> LLM
    LLM --> RAG
    ReelEndpoint --> SegmentSelector
    SegmentSelector --> VideoEngine
```

---

## 2. Core Subsystems

### A. Ingestion & Audio Normalization (`utils/audio_processor.py`)
1. **Source Parsing**: Accepts a single YouTube URL (via `youtube_url`) or a local audio/video file inside `RELENT_MEDIA_ROOT` on the API, while streaming uploads into `downloads/` under a server-generated filename.
2. **Download & Extraction**: Uses `yt-dlp` to download the combined MP4 container and saves it into `downloads/`.
3. **Format Standardization**: Uses FFmpeg (via `utils/ffmpeg.py` and `static_ffmpeg`) to resample the audio track to **mono 16 kHz WAV** (`_converted.wav`), which is optimal for Whisper's acoustic feature extractor.
4. **Time-Preserving Audio Chunking**: Splits large files into 10-minute blocks (`_converted.wav_chunk_i.wav`) while recording each chunk's absolute `start_offset` in seconds. This ensures long videos (hours long) do not exceed memory limits while allowing sub-second segment timestamp remapping.

---

### B. Transcription & Multi-Engine Routing (`core/transcriber.py`)
1. **Model Cache**: Loads Parakeet TDT 0.6B v2 and Silero VAD once via `onnx-asr` (`@lru_cache`).
2. **Timestamp Normalization**: For each detected speech segment, converts chunk-relative timestamps into global video timestamps:
   $$\text{global\_start} = \text{chunk\_offset} + \text{segment\_start}$$
   $$\text{global\_end} = \text{chunk\_offset} + \text{segment\_end}$$
3. **English Transcription**:
   - Uses `nemo-parakeet-tdt-0.6b-v2` with Silero VAD (`int8` on CPU, full precision on CUDA) and groups tokens into sentence-sized segments.
4. **Segment Caching**: Produces structured segment objects:
   ```json
   {
     "id": 1,
     "start": 0.0,
     "end": 14.8,
     "text": "Welcome to our product showcase...",
     "duration": 14.8
   }
   ```

---

### C. Hierarchical Map-Reduce Summarization (`core/summarizer.py`)
1. **Chunk Splitting**: Splits long transcripts using LangChain's `RecursiveCharacterTextSplitter` into manageable windows (4000 characters with 400 overlap).
2. **Map Phase**: Runs a focused prompt on each segment to extract key takeaways, discussion points, and critical milestones.
3. **Reduce Phase**: Aggregates all partial summaries into a unified executive summary with dynamic section headers tailored to the video's nature (e.g. Tutorials, Keynotes, Meetings, or Product Demos).

---

### D. Structured Information Extraction (`core/extractor.py`)
- **Action Items**: Extracts actionable tasks, assigning ownership and deadlines where available.
- **Key Decisions**: Isolates confirmed conclusions, strategic choices, and agreements.
- **Open Questions**: Flags unresolved queries, follow-ups, and open topics.

---

### E. Semantic RAG Knowledge Graph (`core/rag_engine.py` & `core/vector_store.py`)
1. **Vector Store**: Splits the transcript into 500-character chunks (50-character overlap), embeds them locally with `qwen3-embedding:0.6b` via Ollama, and stores them per project in `vector_db/<project_id>.sqlite3` using `sqlite-vec` (defaulting to `cli.sqlite3` for command-line runs).
2. **Retrieval**: Uses cosine similarity retrieval ($k=4$) sorted back into video order and grounded in system prompts to prevent hallucination. If a project's vector file is missing, `TranscriptChat` rebuilds it from the saved transcript.
3. **Scaling note**: When the app adds user accounts and multi-user concurrency, migrating the vector store to `pgvector` is the planned next step.

---

### F. Intelligent Reel Generation (`core/script_generator.py` & `core/video_clipper.py`)
1. **Passage Scoring**: The LLM scores every passage of the transcript from 0 to 10 for the request, so all parts of the video are compared. The best passages are then put in order against each other. It then marks lines inside the best passages only. `core/passages.py` finds the whole passages worth most that fit the requested length, with few cuts. A reel can be shorter than requested when the video has too little on the topic. No text is generated.
2. **Verbatim Validation**: Validates that selected segment IDs exist in the transcript and preserves chronological order.
3. **Lossless FFmpeg Trimming**: Extracts each segment losslessly using `-ss` and `-to` parameters:
   ```bash
   ffmpeg -y -ss {start} -to {end} -i {video} -c:v libx264 -c:a aac {clip_out}
   ```
4. **Concatenation**: Merges individual subclips into a final polished reel in `reels/`.

### Pauses and filler words (`core/cleanup.py`)
A request such as "remove pauses and ums" needs no LLM. Pauses of 0.7 seconds or more are found in the sound; 0.15 seconds stay on both sides. Filler words are found with the word times of the transcript. The speech model does not write down every "um", so some stay. All cuts are one `remove_parts` edit that the user reviews.

### G. Frame-Accurate Editable Timeline (`core/timeline.py`, `core/review.py`, `frontend/src/components/Timeline.jsx`)
1. Every manual edit (trim, split, delete, reorder, cut/bring back lines) and every AI clip (`keep_only`) goes through `apply_op()` and is stored as an undoable revision in SQLite (`Store.commit`).
2. `frontend/src/timelineMath.js` holds pure frame/time/zoom/trim/playback math tested with `node --test`.
3. `Viewer.jsx` previews `"Your edit"` directly from the source video using `requestVideoFrameCallback` (falling back to `requestAnimationFrame`), jumping seamlessly across cuts including out-of-order pieces.
4. `POST /api/projects/{id}/render` runs `render_timeline()` on the saved timeline and records the revision that produced each finished file.
5. Color (`core/color.py`): `vision.look_at_pieces` also measures each picture (small colors, lightness, skin of the found face). `study()` groups the shots by camera and decides what to repair, `plan()` adds the look, checks skin and details again and makes the look softer where needed. Each camera becomes one table of 33³ colors. FFmpeg uses it with `lut3d` after crop and zoom and before the captions, and `frontend/src/color.js` uses the same table with WebGL2 in the player.

### H. Vision Analysis & Smart Vertical Crop (`core/vision.py`)
1. `POST /api/projects/{id}/look` runs shot detection and YuNet local face detection (always local). Optional shot descriptions require a vision-capable LLM and explicit user permission when `LLM_BASE_URL` is not local.
2. Shot thumbnails live under `data/shots/<project_id>/`, are served only via `/api/projects/{id}/shots/{index}.jpg`, and are deleted with the project.
3. Smart vertical/square rendering uses `vision.follow_faces()`, one crop position for each camera shot, unless the user sets an explicit `crop_x`.
4. Chat edits receive `seen` context, and transcript search also returns matching `"Picture: ..."` hits.

---

## 3. Directory Layout & File Organization

| Path | Purpose |
| :--- | :--- |
| `core/` | AI processing algorithms, RAG pipelines, and LLM chains |
| `utils/` | Media downloaders, format converters, and chunking |
| `frontend/` | React 19 + Vite web interface with Tailwind/CSS design system |
| `docs/` | Architectural guides, API specs, and configuration docs |
| `tests/` | Automated test suite with mock fixtures |
| `downloads/` | Working storage for source video and WAV files |
| `clips/` | Intermediate extracted video segments |
| `reels/` | Generated highlight reel videos |
| `vector_db/` | `sqlite-vec` transcript index (`transcripts.sqlite3`) |
