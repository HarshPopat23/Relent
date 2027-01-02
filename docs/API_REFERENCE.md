# Relent AI REST API Reference

The backend exposes an asynchronous REST API powered by **Starlette** and **Uvicorn** on `http://127.0.0.1:8000`. All endpoints are guarded by `LocalOnlyMiddleware` (loopback host and origin only).

---

## 1. Health & Status

### `GET /api/health`
Checks backend status and configured models.

#### Response `200 OK`
```json
{
  "status": "online",
  "model": "qwen2.5:3b-instruct",
  "fallback_model": "",
  "speech_model": "nemo-parakeet-tdt-0.6b-v2",
  "base_url": "http://localhost:11434"
}
```

---

## 2. Background Jobs

### `POST /api/process`
Validates a YouTube URL, a file inside `RELENT_MEDIA_ROOT`, or a multipart file upload, and queues a background `process` job.

#### Response `202 Accepted`
```json
{
  "job_id": "0123456789abcdef0123456789abcdef"
}
```

### `GET /api/jobs`
Lists recent background jobs (`id`, `project_id`, `kind`, `status`, `stage`, `progress`, `result`, `error`, `created_at`, `updated_at`). Internal job payloads and disk paths are not returned.

### `GET /api/jobs/{id}`
Returns the current state of one job (`waiting`, `running`, `cancelling`, `cancelled`, `done`, or `failed`).

### `POST /api/jobs/{id}/cancel`
Cancels a waiting job immediately, or marks a running job as `cancelling` so it stops at the next progress report.

---

## 3. Projects

### `GET /api/projects`
Lists saved projects (`id`, `name`, `created_at`, `updated_at`).

### `GET /api/projects/{id}`
Returns a saved project's notes, transcript, timed segments, chat history, clips, media info, and video URL (`/api/projects/{id}/video`). Disk paths are never returned.

### `PATCH /api/projects/{id}`
Renames a project (`1`–`120` characters).

```json
{
  "name": "Keynote summary"
}
```

### `DELETE /api/projects/{id}`
Deletes a project's database rows, per-project vector store (`vector_db/<id>.sqlite3`), and any unreferenced media files inside Relent's own `downloads/` or `reels/` folders. Files outside those folders (for example inside `RELENT_MEDIA_ROOT`) are never deleted. Returns `409` if a job is active for the project.

### `GET /api/projects/{id}/video`
Streams the project's source video with HTTP Range support.

---

## 4. Per-Project Chat, Clips & Downloads

### `POST /api/projects/{id}/chat`
Asks a question against the project's own vector index (`vector_db/<id>.sqlite3`), rebuilding the index from the saved transcript if the file is missing. Saves the Q&A turn in the project's `chat_history`.

### `POST /api/projects/{id}/edit-request`
Queues a background `edit` job (`{"request": "..."}`, `1`–`500` chars) that calls `core.edit_chat.plan_edits` and saves a waiting suggestion (`proposal`) without modifying the timeline. If there are no changes, no proposal is saved and the request is logged as `"nothing changed"`. Returns `409` if a suggestion is already waiting unless `{"replace": true}` is passed.

### `POST /api/projects/{id}/reel`
Queues a background `clip` job that creates a **waiting suggestion (proposal)** without modifying the timeline or rendering. Each passage carries a factual reason from the selector (ranking or score). Pass `{"replace": true}` to overwrite an existing waiting suggestion. Returns `202 Accepted` with `{"job_id": "..."}`.

### `PATCH /api/projects/{id}/proposal`
Updates which proposed changes are accepted (`{"id", "accepted": {"1": true, "2": false}}`). To move the first or last line of one change, send `{"id", "edges": {"change": 1, "start": -1, "end": 0}}`. Returns updated `proposal`, `seconds`, `warnings`, and `stale`. Unknown change IDs return `422`.

### `GET /api/projects/{id}/proposal/preview`
Returns the preview timeline (`timeline`, `seconds`, `failed`) for the currently accepted choices without saving anything.

### `POST /api/projects/{id}/proposal/apply`
Applies the accepted choices as one undoable edit (`actor="ai"`) after saving a version named `"Before: <title>"`, then clears the proposal. Returns `409` if the proposal is stale and keeps it waiting; returns `422` if nothing is accepted.

### `DELETE /api/projects/{id}/proposal`
Discards the waiting suggestion.

### `POST /api/projects/{id}/edits`
Applies one timeline edit (`{"revision", "op"}`) or line range edit (`{"revision", "lines": {"action": "remove" | "add", "first", "last"}}`). Returns `timeline`, `revision`, `can_undo`, `can_redo`, `undo_label`, `seconds`, and `heard`. Returns `422` for `EditError`, `409` for `StaleEdit` or projects without a picture.

### `GET /api/projects/{id}/word-check`
The words of the edit that are in no word list and not in the title, so they are probably wrong: `{"words": [{"line": 0, "word": 7, "was": "Morganen?"}]}`. Empty when there are more than 25, because then the subject or the language is special.

### `POST /api/projects/{id}/word-check`
Hears these words again. Send `{"words": [...], "second": false}` with words from the `GET`. Returns `202` with a `job_id`. In the result of the job each word has `result` (`"other"`, `"same"` or `"unsure"`) and `text`, the new word with its signs, or `null`. Nothing changes until you send `line`, `word`, `was` and `text` as `changes` to `/words`. With `"second": true` another speech model listens. The first time it downloads about 1 GB.

### `POST /api/projects/{id}/words`
Corrects a word of the transcript. Body: `{"line": 0, "word": 4, "was": "Kane", "text": "Caine", "everywhere": true}`. `word` counts the words of the line from 0, and `was` is the word as it is now, with its signs. `everywhere` also changes the same word in other lines, and "Kane's". The answer has the new `segments`, `changed` (number of places) and `undo`. Send `{"changes": undo}` to take it back. `409`: the transcript changed in the meantime.

### `POST /api/projects/{id}/undo` & `POST /api/projects/{id}/redo`
Steps backward or forward one edit in the project's undo history and returns the updated timeline state.

### `GET /api/projects/{id}/versions`, `POST /api/projects/{id}/versions`, `POST /api/projects/{id}/versions/{version_id}/restore`
Lists, saves, or restores named timeline versions. Restoring is a normal undoable edit.

### `POST /api/projects/{id}/render`
Queues a background `render` job that calls `render_timeline` with the saved timeline and appends the finished video (with its `revision`) to the project's `clips`.

### `GET /api/projects/{id}/export/timeline.xml`
Downloads FCP7 XML (`xmeml` v4) for Premiere Pro using the project's saved timeline and absolute media path (or editing copy if created). Returns `409` if the source video is missing.

### `GET /api/projects/{id}/export/timeline.fcpxml`
Downloads the same edit as FCPXML 1.9 for DaVinci Resolve. Resolve 21 does not find the sound of an FCP7 XML.

### `POST /api/projects/{id}/caption-preview`
Body: `{"style": "big_small" | "spotlight" | "signature" | "magazine" | "marker" | "script" | "clean", "color": "yellow" | "red" | "green" | "white", "at": 0}` (without a color, the style uses its own; `big_small` and `clean` have none). Starts a job that shows a caption style on 5 seconds of the edit, from the first word after frame `at`. The result of the job has `preview_url`. The edit does not change. To use a style, send the edit `{"type": "set", "captions": true, "caption_style": "big_small"}`, and for the styles with a color also `"caption_color"`.

### `POST /api/projects/{id}/caption-plan`
The size, place and time of every caption word in the edit, for the player: `{"plan": {"words": [...], "size": [width, height], "crops": [...]}}`. In `signature`, `magazine`, `marker` and `script` a word also has `font` (see `GET /api/caption-font/{font}`), `ink` (its color at the top and at the bottom), and a drawn line has `path`. When the plan is not there yet, it starts a job and returns `{"job_id": "..."}`. Ask again when the job is done. `{"plan": null}`: this edit has no captions of this kind.

The plan also has `"moves"`: what each zoom does in the edit. Each move has `in` and `out` (frames of the source), `size`, `x` and `y` (the point that stays in its place, as a part of the picture that is seen), and its curve. `words` is empty when only zooms need the plan.

### `POST /api/projects/{id}/zoom-auto`
Body: `{"kind": "auto" | "punch" | "smooth" | "push" | "angle" | "pull", "strength": "soft" | "normal" | "strong", "often": "few" | "normal" | "many"}`. Starts a job that chooses zooms for the whole edit. The result of the job has `zooms`. The edit does not change until you send them as an edit.

Edits for zooms, in frames of the source video: `{"type": "zoom_add", "in": 100, "out": 160, "kind": "punch", "size": 1.18}`, `{"type": "zoom_edit", "zoom": 7, ...}`, `{"type": "zoom_remove", "zoom": 7}`, and `{"type": "zoom_all", "zooms": [...]}` for all of them at once. `size` is from 1.05 to 1.8. `who` is for a zoom on one person in a picture of several: the place from left (0) to right (1), or null for everybody. Two zooms cannot be at the same place.

### `POST /api/projects/{id}/color-options`
Body: `{"at": 0, "strength": 75, "warmth": 0, "light": 0}`. One picture of the edit, at frame `at` of the finished edit, in every look: `{"before": "data:image/jpeg...", "looks": [{"look", "picture", "softer"}], "clip": 2, "why": [...], "cameras": [{"why": [...]}]}`. `why` says what is wrong with a camera, `softer` that the look does much less here with skin, or with very light, dark or full colors, to keep them natural, and `clip` is the piece of this picture. The first time in an edit it starts a job and returns `{"job_id": "..."}`. Ask again when the job is done. The edit does not change.

### `POST /api/projects/{id}/color-plan`
The colors of the edit for the player: `{"plan": {"points": 33, "tables": [...], "cameras": [{"spans": [[first, end]], "table": 0}]}}`. `spans` are frames of the source video. A table is base64 of `points`³ colors with 3 bytes each, red first. `"table": null`: this camera stays as it is. `{"plan": null}`: the edit has no color. Like above, it can return a job first.

Edits for color: `{"type": "color", "look": "clean" | "warm" | "cinema" | "bright" | "moody" | "mono" | null, "strength": 75, "warmth": 0, "light": 0}`, with `"clip"` for one piece. `strength` is from 0 to 100, `warmth` and `light` from -50 to 50. `null` takes the color away. HDR videos cannot have a color yet, and the files for other editors do not have the color.

### `GET /api/projects/{id}/export/captions.srt`
Downloads UTF-8 SRT captions aligned to the saved timeline.

### `GET /api/projects/{id}/export/check`
Returns pre-export warnings (e.g., WebM/MKV/VP9/AV1 or variable frame rate) without exposing disk paths.

### `POST /api/projects/{id}/export/editing-copy`
Queues a background `editing_copy` job that creates a constant-frame-rate H.264/AAC MP4 in `downloads/` (never modifying the original) and links it to the project for XML export.

### `GET /api/projects/{id}/download/{format}`
Exports the project report as `pdf`, `markdown`, `summary`, or `transcript`.

---

## 5. Media Streaming

### `GET /api/media/{folder}/{filename}`
Streams clip and media files inside `downloads`, `reels`, or `clips`.
