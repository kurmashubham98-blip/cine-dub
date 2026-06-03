# 🎥 cine-dub

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](http://makeapullrequest.com)

**Real-time multi-character cinematic auto-dubbing for the browser.**  
Transform any video in your browser with local AI-powered TTS and cloud-based STT/Translation.

---

## 🆘 A Call to the Open Source Community

> "I have worked on this project for **10 months**, heavily utilizing AI assistance, yet critical synchronization and real-time playback issues persist. I am reaching out to the open-source community: this project has massive potential, but it needs experts in WebAudio, real-time streaming, and AI pipelines to cross the finish line."

**Current Status:** The pipeline successfully captures audio, detects speech, translates, and synthesizes. However, real-time playback synchronization in the browser is currently failing (audio is received but not playing correctly).

---

## ✨ Features (The Vision)
- **Multi-Character:** Uses diarization to assign unique voices to different speakers.
- **Low Latency:** Optimized pipeline for near real-time translation.
- **Privacy Focused:** Local TTS engines (Kokoro/CosyVoice2) for high-fidelity voice synthesis.
- **Browser Native:** Works on any site with a `<video>` element via a Chrome Extension.

## 🏗️ Architecture

```mermaid
graph LR
    A[Browser Extension] -- WebSocket (PCM Audio) --> B[FastAPI Backend]
    B --> C[Groq STT]
    C --> D[Llama 3.1 Translation]
    D --> E[Local TTS Engine]
    E --> F[DTW Alignment]
    F -- WebSocket (Opus/PCM) --> A
    A --> G[WebAudio Scheduler]
```

- **Backend:** FastAPI, Groq (Whisper-v3), OpenRouter (Llama 3.1), Kokoro/CosyVoice2 (TTS).
- **Frontend:** Chrome Extension (MV3), AudioWorklets for high-performance capture.

## 🚀 Quick Start

### 1. Backend Setup
```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Set your API keys
export GROQ_API_KEY="your_key"
export OPENROUTER_API_KEY="your_key"

uvicorn app.main:app --host 0.0.0.0 --port 8765
```

### 2. Extension Setup
1. Load `extension/` as an unpacked extension in Chrome.
2. Pin the extension and ensure the backend is running.
3. Open a video (e.g., YouTube) and watch the terminal for logs.

---

## 🛠️ The Challenge (Where we need you)
We are currently struggling with the **WebAudio Playback Queue**. 
- The backend is receiving and processing chunks (verified in logs).
- The frontend is receiving dubbed chunks but failing to play them in sync with the video.
- Need expertise in `AudioContext` scheduling and jitter buffer management.

## 🗺️ Roadmap
- [ ] Fix real-time playback synchronization.
- [ ] Support for more local TTS engines.
- [ ] Lip-sync (Wav2Lip) integration for browser-side overlay.
- [ ] Automatic language detection.

## 📜 License
MIT - See [LICENSE](LICENSE) for details.

---
*Created with ❤️ and a lot of persistence.*
