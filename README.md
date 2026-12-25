<div align="center">

# 🎬 Relent AI

### **Open-Source Neural Video Intelligence & AI Highlight Reel Studio**
*Transform YouTube videos or local recordings into executive summaries, action items, semantic RAG search, and automated highlight reels with Parakeet, FFmpeg, and any OpenAI-compatible LLM (defaults to `openai/gpt-oss-20b` via OpenRouter).*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![React: 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev)
[![Starlette](https://img.shields.io/badge/Backend-Starlette-009688?logo=python&logoColor=white)](https://www.starlette.io)
[![Ollama: Local AI](https://img.shields.io/badge/Ollama-Local%20LLM-black?logo=ollama)](https://ollama.com)
[![Parakeet STT](https://img.shields.io/badge/Parakeet-Speech%20to%20Text-76B900?logo=nvidia&logoColor=white)](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-Video%20Clipping-007808?logo=ffmpeg)](https://ffmpeg.org)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[Quickstart](#-quickstart) • [Architecture](#-architecture) • [Features](#-key-features) • [CLI Reference](docs/CLI_REFERENCE.md) • [API Reference](docs/API_REFERENCE.md) • [Documentation](docs/) • [Contributing](CONTRIBUTING.md)

</div>

---

## 🌟 Overview

**Relent AI** is an end-to-end AI video intelligence platform designed for developers, creators, researchers, and enterprise teams. It ingests English video from YouTube URLs or local media, transcribes the speech locally with Parakeet, summarizes and extracts structured intelligence using any OpenAI-compatible LLM (OpenRouter by default, or Groq / local Ollama), indexes the content into SQLite (`sqlite-vec`) for semantic RAG Q&A, and automatically clips targeted video reels using FFmpeg based on plain natural language instructions.

Relent supports English speech only. Other languages will give unreliable transcripts.

---

## ⚡ Key Features

| Capability | Description |
| :--- | :--- |
| 📥 **Universal Ingestion** | One-click processing for **YouTube links**, local audio/video files inside `RELENT_MEDIA_ROOT` (`.mp4`, `.mov`, `.mkv`, `.mp3`, `.wav`), or drag-and-drop web uploads. |
| 🎙️ **Parakeet Transcription** | English speech-to-text powered by **NVIDIA Parakeet TDT 0.6B v2** with **Silero VAD** via ONNX Runtime. |
| 🧠 **Hierarchical Intelligence** | Defaults to **`openai/gpt-oss-20b`** via OpenRouter (with Groq or local Ollama configurable through `.env`). |
| 💬 **Interactive RAG Terminal** | Ask questions and chat directly with your video using semantic vector retrieval without hallucination. |
| 🎬 **AI Reel Studio** | Automatically cuts, trims, and concatenates exact video segments matching user prompt duration (e.g. *"2-minute product summary reel"*). |
| 📄 **Multi-Format Export** | Download intelligence reports in **PDF**, **Markdown**, or plain text formats. |
| 🎨 **Dual User Interfaces** | **React + Vite Web UI** (landing page at `/` and editor at `/app` on `http://127.0.0.1:8000`, or Vite dev server at `http://127.0.0.1:5173`) and a standalone **Streamlit Dashboard** (`http://127.0.0.1:8501`). |
| 💻 **Scriptable CLI** | Fully scriptable command-line interface (`relent-ai`) with JSON export for CI/CD and automation pipelines. |
| 🔒 **Private by Design** | Video and audio stay on this computer. Only transcript text is sent to your chosen AI service (set a spending limit on your API key); using local Ollama keeps transcript text on this computer too. Local file paths sent to the API must be inside `RELENT_MEDIA_ROOT` (default: `media/`). |

---

## 🏗️ Architecture

```mermaid
flowchart TD
    subgraph INGESTION["1. Ingestion Layer"]
        A[YouTube URL / Local Video / File Upload] --> B[yt-dlp Video Downloader]
        B --> C[static_ffmpeg Audio Converter]
        C --> D[10-min Audio Chunker with Time Offsets]
    end

    subgraph TRANSCRIPTION["2. Speech-to-Text Engine"]
        D --> E[Parakeet TDT 0.6B v2 + Silero VAD]
        E --> H[Timestamped Segments JSON]
    end

    subgraph INTELLIGENCE["3. LLM Intelligence & Map-Reduce"]
        H --> I[Map-Reduce Summarizer]
        H --> J[Action Items & Decision Extractor]
        H --> K[sqlite-vec Search Indexer]
        I --> L[Executive Summary]
        J --> M[Tasks & Decisions]
    end

    subgraph CREATIVE["4. Reel Studio & Delivery"]
        H --> N[LLM Segment Selector]
        N --> O[FFmpeg Subclip Cutter]
        O --> P[Seamless Video Reel Assembly]
        K --> Q[RAG Q&A Chat Terminal]
    end

    subgraph UI["5. Presentation Layer"]
        L --> R[React 19 Frontend / & /app / Streamlit App :8501 / CLI :relent-ai]
        M --> R
        P --> R
        Q --> R
        R --> S[PDF / Markdown / TXT Exporter]
    end
```

---

## 🚀 Quickstart

### Prerequisites
- **Python 3.11+**
- **Node.js 22.12+** & **npm** (for the React UI and yt-dlp's YouTube downloads)
- **Ollama**: [Download & Install Ollama](https://ollama.com)

Speech recognition uses NVIDIA Parakeet TDT 0.6B v2, licensed under CC-BY-4.0. The first run downloads the speech models; later runs work offline. For optional NVIDIA GPU acceleration, uninstall `onnxruntime` and install `onnxruntime-gpu` (do not install both).

### 1. Clone & Setup Environment
```bash
git clone https://github.com/HarshPopat23/Relent.git
cd Relent

# Create and activate Python virtual environment
python -m venv .venv
# On Windows:
.\.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies in editable mode
pip install -r requirements.txt
pip install -e ".[dev]"
```

### 2. Configure Search Model (Ollama) & Environment
Ollama must be running locally for transcript search even when your main AI model is hosted (OpenRouter or Groq):
```bash
# Pull the search embedding model in Ollama
ollama pull qwen3-embedding:0.6b

# Copy the environment file template
cp .env.example .env
```

### 3. Launch Development Stack
#### On Windows:
```cmd
scripts\run_dev.bat
```
#### On Linux / macOS:
```bash
chmod +x scripts/run_dev.sh
./scripts/run_dev.sh
```

Open your browser at:
- 🌐 **Landing Page**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- 🎬 **Editor**: [http://127.0.0.1:8000/app](http://127.0.0.1:8000/app)
- 📊 **Streamlit Dashboard**: [http://127.0.0.1:8501](http://127.0.0.1:8501)
- 🔌 **API Health Check**: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)

---

## 💻 CLI Usage

Relent AI includes a powerful command-line interface:

```bash
# Process a local video file and save markdown intelligence report
python main.py --source "video.mp4" --output "report.md"

# Process a YouTube video (only use videos you own or have permission to edit)
python main.py --source "https://youtu.be/11Y3B33oCLE" --output "report.md"

# Generate a 2-minute highlight reel directly from terminal
python main.py --source "video.mp4" --reel "2 minute product summary"

# Output structured JSON for automation scripts
python main.py --source "https://youtu.be/11Y3B33oCLE" --json

# Launch interactive Q&A terminal
python main.py
```

👉 See the complete [CLI Reference Guide](docs/CLI_REFERENCE.md) for all options and flags.

---

## 🧪 Running Automated Tests

Run the test suite locally using `pytest`:

```bash
# Run all unit tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=core --cov=utils

# Run standalone test runner
python run_tests.py
```

---

## 🐳 Docker Deployment

Run the complete stack inside Docker containers:

```bash
docker-compose up --build
```

---

## 📖 In-Depth Guides & Documentation

- 📘 [System Architecture & Pipeline Flow](docs/ARCHITECTURE.md)
- 🔌 [REST API Reference](docs/API_REFERENCE.md)
- 💻 [Command-Line Interface (CLI) Manual](docs/CLI_REFERENCE.md)
- ⚙️ [Hardware & Model Configuration Guide](docs/CONFIGURATION.md)
- 💡 [Real-World Use Cases & Practical Workflows](docs/USE_CASES.md)
- 🛠️ [Developer Guide & Architecture Extension](docs/DEVELOPMENT.md)
- 🔧 [Troubleshooting & Common Errors](docs/TROUBLESHOOTING.md)

---

## 🤝 Contributing

Contributions are what make the open-source community an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

Please review our [Contributing Guidelines](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before submitting a pull request.

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.

---

<div align="center">
Built with ❤️ by the <b>Relent AI</b> Community
</div>
