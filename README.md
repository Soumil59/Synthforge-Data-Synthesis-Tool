# SynthForge — AI Data Augmentation Studio

Enterprise-grade synthetic data generation powered by Python + Ollama.

## Stack
- **Backend**: Python / Flask
- **Image processing**: Pillow + OpenCV + Albumentations
- **AI**: Ollama (local LLM — gemma3, llava, etc.)
- **Frontend**: Vanilla HTML/CSS/JS (no framework)

## Quick Start (Windows)

### 1. Start Ollama with CORS enabled
```cmd
taskkill /F /IM ollama.exe /T
set OLLAMA_ORIGINS=*
ollama serve
```
Keep this CMD window open.

### 2. Run SynthForge
Double-click `start.bat` — or manually:
```cmd
pip install -r requirements.txt
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

## Manual Install
```cmd
pip install flask flask-cors requests Pillow opencv-python albumentations numpy
python app.py
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/status` | Backend + Ollama health check |
| GET | `/api/models` | List available Ollama models |
| POST | `/api/image/analyze` | Analyze image with vision model |
| POST | `/api/image/augment` | Augment batch of images |
| POST | `/api/text/augment` | Generate text variants |
| POST | `/api/export` | Download dataset as ZIP |

## Image Augmentation Modes
- **Similar** — Near-identical variants, minimal transform
- **Varied** — Broader color/style range
- **Domain** — Domain-appropriate realism
- **Edge Cases** — Challenging: blur, noise, shadows, distortion

## Text Augmentation Modes
- **Paraphrase** — Rewrite preserving meaning
- **Expand** — Add context and detail
- **Contract** — Summarize/compress
- **Style Shift** — Change tone/register

## Export Formats
- **JSON** — Full dataset with metadata
- **JSONL** — One record per line (OpenAI fine-tuning)
- **CSV** — Spreadsheet-compatible
- **Plain Text** — Raw text variants
- **HuggingFace** — `datasets.load_from_disk()` compatible

## Environment Variables
```cmd
set OLLAMA_URL=http://localhost:11434   # default
set PORT=5000                           # default
```

## Project Structure
```
synthforge/
├── app.py              ← Flask backend
├── requirements.txt    ← Python deps
├── start.bat           ← Windows launcher
├── static/
│   └── index.html      ← Frontend UI
├── uploads/            ← Temp uploads (auto-created)
└── exports/            ← Temp exports (auto-created)
```
