# Relent AI Configuration & Tuning Guide

This document details hardware acceleration, model selection, and performance optimization for **Relent AI**.

---

## 1. AI Service & Model Configuration

Relent AI works with any OpenAI-compatible chat completions API. **Video and audio always stay on this computer.** Only transcript text is sent to the configured AI service; using local Ollama keeps transcript text on this computer too. Shot descriptions (`Look at the picture` with `describe=true`) require explicit permission before sending any frame to a non-local `LLM_BASE_URL`. Face detection (YuNet), speaker detection (LR-ASD), voice comparison (CAM++) and attention detection (UNISAL) always stay on this computer.

| Setup | LLM_BASE_URL | LLM_MODEL | Key |
|---|---|---|---|
| OpenRouter (default) | `https://openrouter.ai/api/v1` | `openai/gpt-oss-20b` | yes |
| Groq | `https://api.groq.com/openai/v1` | `openai/gpt-oss-20b` | yes |
| Local Ollama | `http://localhost:11434/v1` | `gpt-oss:20b` or `qwen2.5:3b-instruct` | no |

When using a hosted service (OpenRouter or Groq), **set a spending limit on your API key**. An optional second model on the same service can be configured via `LLM_FALLBACK_MODEL`.

Configure in `.env`:
```ini
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=
LLM_MODEL=openai/gpt-oss-20b
LLM_FALLBACK_MODEL=
```

### Meaning check (optional)

Set `MEANING_MODEL` to let a model compare every cut with the original words: suggestions, edits by hand and the finished video. Without `MEANING_BASE_URL` it uses Ollama on this computer. With an online service (`MEANING_BASE_URL`, `MEANING_API_KEY`), the lines around each cut are sent there. The same model as `LLM_MODEL` is the fastest choice for a small GPU, because Ollama does not have to change models.

`MEANING_MODE` is `one` (one question for each cut), `confirm` (default, one short question more before a warning: would the speaker agree?), `guided` (word checks find the risky lines, and the model gets a question about each one) or `claims` (first reads the edit without knowing what is missing, then compares). `MEANING_THINK=true` lets a local model think first; set `OLLAMA_CONTEXT_LENGTH=8192` for it. The rules are in `core/meaning_rules.md`. The check can miss a problem, so it only warns. Test a model with `scripts/check_meaning.py` before you rely on it. `scripts/make_real_cuts.py` makes test cuts from your own projects.

`MEANING_SECOND_MODEL` lets another model on the same address answer the last question, for example a bigger one or `bespoke-minicheck`.

`EDGE_MODEL` is another model on the address of `LLM_BASE_URL` that chooses where a clip starts and stops, for example a larger one in Ollama. Empty means `LLM_MODEL`. `EDGE_MODE=off` uses only simple rules. `scripts/edges_test.py` compares the ways.

`SECOND_READING=true` lets the models read the whole transcript again after the search, and the clip then says "Sure" or "Please check". When every reading agrees on another place than the search, the clip moves there. It takes about 1 minute per clip on a small PC. With `SECOND_READING=one` only `READ_MODEL` reads it: that is faster, but "Sure" is right less often. With an online service, the whole transcript is sent there one more time. `READ_MODEL` is the model for it, and empty means `EDGE_MODEL`. A local model reads up to 8192 tokens. Of a longer video it reads the part around the clip, and such a clip is never called sure.

`SAVE_CHOICES=true` keeps the versions you pick and the lines you move in the database on this computer. `docs/TRAINING.md` explains how a small model can learn from them. Nothing is sent anywhere, and deleting a project deletes its choices.

"Find with Claude" in the Clip tab needs no setting and no key. It copies the transcript and your request, and you paste them in a chat yourself. `scripts/find_test.py` gives the same text to a local model and counts how often it is right.

"Copy for Claude" needs no setting. It copies the words around every cut. Paste them in a chat with Claude, then paste the answer in Relent. The transcript text goes to that chat, so do not use it for private videos. `scripts/make_clip_test.py` measures how often real clips change the meaning. `scripts/score_clip_test.py` gives the score, for Claude or for any other judge. You can ask Claude before "Apply" (then the repairs change the clip suggestion) or after it.

No model finds every changed meaning. Use "Listen to every cut" before you post: it plays a few seconds around each cut and shows the words that are missing.

Relent also finds out who says each line when a video is added, so the model can tell a question of the host from the answer of the guest. This voice model (CAM++) always runs on this computer and knows no names. For older projects, use `scripts/find_speakers.py`.

For local Ollama, set `LLM_BASE_URL=http://localhost:11434/v1`, leave `LLM_API_KEY` empty, and set `LLM_MODEL` to a model you pulled locally (for example `qwen2.5:3b-instruct`, `llama3.2:3b`, `llama3.1:8b`, or `mistral:7b`).

| Local Ollama Model | Size | Recommended RAM/VRAM | Strengths | Speed |
| :--- | :--- | :--- | :--- | :--- |
| **`qwen2.5:3b-instruct`** | ~1.9 GB | 4 GB | Lightweight default for local laptops, fast summaries and extraction | ⚡⚡⚡⚡⚡ (Fast) |
| **`qwen2.5:7b-instruct`** | 4.7 GB | 8 GB | Superior reasoning, detailed meeting summaries, nuanced question answering | ⚡⚡⚡⚡ |
| **`llama3.2:3b`** | 2.0 GB | 4 GB | Lightweight, concise summaries, 128k context support | ⚡⚡⚡⚡⚡ |
| **`llama3.1:8b`** | 4.9 GB | 8 GB | Robust semantic understanding and complex multi-turn RAG chat | ⚡⚡⚡ |
| **`mistral:7b`** | 4.1 GB | 8 GB | Strong general reasoning and action extraction | ⚡⚡⚡ |
| **`qwen2.5:72b-instruct-q4_K_M`** *(Optional)* | ~42 GB | 40-48 GB | Elite reasoning, deep tone-matching, rigorous structured extraction | ⚡ (Requires high RAM/VRAM) |

---

## 2. Faster-Whisper Speech-to-Text

Relent AI defaults to **Whisper Large-v3** (`language="en"`) with 8-bit `int8`/`float16` quantization for English transcription.

| Model Checkpoint | Parameters | Required VRAM / RAM | Relative Speed | Word Error Rate (WER) |
| :--- | :--- | :--- | :--- | :--- |
| **`large-v3`** *(Default)* | 1550 M | ~4.5 GB | **High Precision** | **Highest Accuracy** |
| `large-v3-turbo` | 808 M | ~2.0 GB | ~4x | Maximum Accuracy |
| `medium` | 769 M | ~2.5 GB | ~3x | High Accuracy |
| `small` | 244 M | ~1.0 GB | ~6x (int8) | Fast |
| `base` | 74 M | ~0.7 GB | ~10x | Good |
| `tiny` | 39 M | ~0.5 GB | ~15x | Moderate |

Configure backend and compute quantization in `.env`:
```ini
WHISPER_MODEL=large-v3
WHISPER_BACKEND=auto         # Options: auto, faster-whisper, whisper
WHISPER_COMPUTE_TYPE=int8    # Options: int8 (CPU default), float16 (CUDA default), int8_float16
```

---

## 3. Hardware Acceleration & Dynamic GPU Auto-Detection

### GPU Acceleration (NVIDIA CUDA)
If an NVIDIA GPU is present, Relent AI automatically detects CUDA and assigns:
- **Whisper**: Uses `device="cuda"` with `float16` or `int8_float16` compute type.
- **Ollama**: Automatically offloads 100% of LLM transformer layers to GPU VRAM.

### Long Videos & Context Length
Long videos produce larger prompts for summary and reel selection. The notes are made in small groups, so 4,096 tokens should be enough for them. `OLLAMA_CONTEXT_LENGTH=8192` is safer. If your memory allows, set `OLLAMA_CONTEXT_LENGTH=32768` before starting Ollama.

### CPU Fallback & Low-Memory Environments
If running on systems with shared GPU memory or limited VRAM, choose a smaller quantized model in `.env` (for example `OLLAMA_MODEL=qwen2.5:1.5b` or `qwen2.5:3b-instruct`).

---

## 4. Vector Store & Embedding Tuning

Relent AI defaults to `sentence-transformers/all-MiniLM-L6-v2` for generating embeddings.

- **Chunk Size**: 500 characters
- **Chunk Overlap**: 50 characters
- **Top-k Retrieval**: 4 documents
- **Distance Metric**: Cosine similarity

The `sqlite-vec` index is stored in `vector_db/transcripts.sqlite3`.

---

## 5. Reel Rendering & Video Encoder

Set `VIDEO_ENCODER` in `.env` to control how highlight reels are encoded with FFmpeg:

| Value | Behavior |
| :--- | :--- |
| **`auto`** *(Default)* | Runs a tiny test encode with `h264_nvenc`. Uses your NVIDIA GPU when it works; otherwise falls back safely to CPU (`libx264`). |
| **`cpu`** | Always encodes on CPU (`libx264`, `-preset veryfast`, `-crf 20`). |
| **`nvenc`** | Requires `h264_nvenc` and fails with an error if NVENC is unavailable. |

If your bundled static FFmpeg build does not include NVENC, install a full FFmpeg build with NVENC support and point `FFMPEG_PATH` in `.env` to that `ffmpeg` executable. The Docker setup uses the CPU encoder (`libx264`).
