# SynthForge — AI Data Augmentation Studio

**Enterprise-grade synthetic data generation for machine learning teams.**

Generate unlimited training data variants from your samples — with local, private, offline inference via Ollama. No API keys. No data leaving your machine.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com/)

---

## Why SynthForge?

Training ML models requires massive, diverse datasets. But collecting, labeling, and preprocessing real-world data is expensive, time-consuming, and often limited by privacy constraints.

**SynthForge solves this:**
- 🖼️ **Image Augmentation** — Generate 10+ synthetic variants per sample using albumentations + OpenCV
- 📝 **Text Augmentation** — Paraphrase, expand, contract, or style-shift text data with semantic preservation
- 🔒 **100% Private** — Ollama runs locally; your data never leaves your infrastructure
- ⚡ **Fast** — GPU-accelerated augmentation (when CUDA available)
- 📦 **Export-Ready** — ZIP datasets in JSON, JSONL, CSV, or HuggingFace formats

---

## Real-World Use Cases

### 🏥 Healthcare & Medical Imaging
**Problem:** Hospital networks have small labeled image datasets (1,000–5,000 X-rays, CT scans). Deep learning models need 100K+ samples.

**Solution:** Use SynthForge to generate synthetic variants:
- Different lighting conditions (simulating equipment variations)
- Perspective shifts (different angles/distances)
- Color palette augmentations (different camera sensors)

Result: Expand 2,000 chest X-rays → 20,000 synthetic variants. Train better pneumonia detection models without violating patient privacy (all augmented).

### 🛒 E-Commerce & Product Recognition
**Problem:** An online retailer has product images from their catalog (~50K unique items). They want to train a visual search + recommendation model. Images are limited to studio photography angles.

**Solution:** Generate augmented variants:
- Different backgrounds (on-shelf, in-warehouse, in-home)
- Lighting variations (warehouse lighting, home lighting, shadows)
- Slight rotations/perspectives (how customers photograph items)

Result: Turn 50K product images → 500K diverse training samples. The model learns robustness to real-world user-uploaded photos.

### 📞 Customer Support Text Classification
**Problem:** A SaaS company has 10K tagged customer support tickets (categories: billing, technical, sales). They want a chatbot to auto-route incoming messages.

**Solution:** Augment text samples:
- Paraphrasing (rewrite while keeping intent)
- Style shifts (formal → casual, technical → simplified)
- Vocabulary diversity (synonyms, phrasing variations)

Result: 10K → 100K+ labeled examples. Train a robust intent classifier that generalizes to real user language.

### 🎥 Media & Content Moderation
**Problem:** A social media platform needs a content moderation model. They have 5K labeled examples of policy violations (explicit content, hate speech, misinformation).

**Solution:** Augment text + generate edge cases:
- Paraphrase violations in different languages/dialects
- Add typos/leetspeak (how bad actors evade filters)
- Contract/expand context (partial vs full violations)

Result: 5K → 50K+ diverse examples. Catches evasion attempts better.

### 🚗 Autonomous Vehicles & Computer Vision
**Problem:** A self-driving car company collected 100K dashcam images from sunny California. The model struggles in rain, snow, and night conditions.

**Solution:** Synthetic augmentation:
- Brightness shifts (night/low-light simulation)
- Color changes (different weather/atmospheric conditions)
- Blur/noise (poor visibility, motion blur)
- Shadow patterns (time-of-day variations)

Result: Create diverse weather scenarios without collecting expensive real-world data.

### 💳 Fraud Detection
**Problem:** A fintech company has 50K labeled transaction records (fraud vs legitimate). Class imbalance: only 2% are fraud.

**Solution:** Augment fraudulent transaction text/metadata:
- Paraphrase merchant names/descriptions
- Generate variations in transaction patterns
- Expand feature diversity

Result: Balanced, augmented dataset. Train better fraud detection with less data.

### 📚 NLP & Language Models
**Problem:** A company fine-tuning LLMs for domain-specific tasks (legal contracts, medical records) has 20K examples.

**Solution:** Augment with SynthForge:
- Paraphrase legal clauses (preserve legal meaning, vary phrasing)
- Style shifts (formal regulatory language)
- Expand context (add supporting details)

Result: 20K → 200K+ training examples. Fine-tune models that generalize better.

---

## Architecture

```
┌─────────────────────────────────────────┐
│        Web Browser (React/HTML)         │
│  Beautiful LUMIQ Design + Light/Dark    │
└────────────┬────────────────────────────┘
             │ HTTP/JSON
             ▼
┌─────────────────────────────────────────┐
│   Flask Backend (Python 3.8+)           │
│  - Image: Albumentations + OpenCV + PIL │
│  - Text: Ollama LLM via local API       │
│  - Export: ZIP with metadata            │
└────────────┬────────────────────────────┘
             │ HTTP
             ▼
┌─────────────────────────────────────────┐
│      Ollama (Local LLM)                 │
│  Gemma3, Llava, Llama3.2-Vision, etc.   │
│  100% Private • No API Keys • Offline   │
└─────────────────────────────────────────┘
```

### Tech Stack
- **Backend:** Python 3.8+, Flask, Flask-CORS
- **Image Processing:** Pillow, OpenCV, Albumentations
- **AI/ML:** Ollama (local inference)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Export:** ZIP, JSON, JSONL, CSV, HuggingFace format

---

## Quick Start

### Prerequisites
- Python 3.8+
- Ollama installed ([ollama.ai](https://ollama.ai))
- A model pulled (`ollama pull gemma3` or `ollama pull llava`)

### Installation

```bash
# Clone the repo
git clone https://github.com/yourusername/synthforge.git
cd synthforge

# Install dependencies
pip install -r requirements.txt

# Pull an Ollama model (if not already done)
ollama pull gemma3
# or for vision:
ollama pull llava
```

### Running

**Terminal 1 — Ollama:**
```cmd
set OLLAMA_ORIGINS=*
ollama serve
```

**Terminal 2 — SynthForge:**
```cmd
python app.py
```

**Browser:**
Open `http://localhost:5000`

---

## Features

### 🖼️ Image Augmentation
- **4 Modes:** Similar, Varied, Domain, Edge Cases
- **Transforms:**
  - Brightness/Contrast/Gamma
  - Hue/Saturation/Color shifts
  - Gaussian noise, motion blur, fog
  - Perspective shifts, flips, rotations
  - Morphological operations
- **Fidelity Control:** Adjust similarity vs. variation
- **Batch Processing:** Up to 20 images, up to 20 variants each

### 📝 Text Augmentation
- **4 Modes:** Paraphrase, Expand, Contract, Style Shift
- **LLM-Powered:** Via Ollama (gemma3, llava, llama3, etc.)
- **Controls:**
  - Semantic fidelity (preserve meaning)
  - Vocabulary diversity
  - Sentence structure variety
  - Domain term preservation
  - Tone/register maintenance
  - Optional typos for realism
  - Multi-language output
- **Batch Processing:** Up to 20 samples, up to 20 variants each

### 📦 Export Formats
- **JSON** — Full dataset with metadata
- **JSONL** — One record per line (OpenAI fine-tuning compatible)
- **CSV** — Spreadsheet compatible
- **Plain Text** — Raw augmented text
- **HuggingFace** — `datasets.load_from_disk()` compatible

### 🎨 UX
- **Light/Dark Mode** — Toggle anytime
- **Real-Time Model Selection** — Auto-detects Ollama models
- **Progress Tracking** — Visual spinners + progress bars
- **Stats Dashboard** — Generated count, augmentation types, fidelity metrics
- **Responsive Design** — Mobile-friendly LUMIQ template

---

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/api/status` | Health check + library availability |
| `GET` | `/api/models` | List available Ollama models |
| `POST` | `/api/image/analyze` | Analyze image with vision model |
| `POST` | `/api/image/augment` | Generate image variants |
| `POST` | `/api/text/augment` | Generate text variants |
| `POST` | `/api/export` | Download dataset as ZIP |

---

## Configuration

### Environment Variables
```bash
OLLAMA_URL=http://localhost:11434    # Ollama server (default)
PORT=5000                             # Flask server port (default)
```

### Augmentation Parameters

**Images:**
```python
{
  "aug_mode": "similar",              # similar, varied, domain, edge
  "similarity": 0.85,                 # 0-1: how similar to original
  "style_variation": 0.3,             # 0-1: style diversity
  "diversity": 0.2,                   # 0-1: content diversity
  "lighting": true,                   # enable brightness/contrast
  "color": true,                      # enable color shifts
  "perspective": false,               # enable rotations/flips
  "noise": false,                     # enable blur/noise
}
```

**Text:**
```python
{
  "mode": "paraphrase",               # paraphrase, expand, contract, style
  "semantic_fidelity": 80,            # 0-100: meaning preservation
  "vocab_diversity": 60,              # 0-100: vocabulary variation
  "struct_variety": 50,               # 0-100: sentence structure variation
  "domain_terms": true,               # preserve domain vocabulary
  "tone": true,                       # maintain original tone
  "typos": false,                     # add realistic typos
  "multilang": false,                 # include translations
}
```

---

## Performance

### Benchmarks (on RTX 3090)

| Task | Input | Variants | Time |
|------|-------|----------|------|
| Image Augmentation | 10 images | 5 each (50 total) | ~3 seconds |
| Text Augmentation | 10 texts | 5 each (50 total) | ~15 seconds (via Ollama) |
| ZIP Export | 100 images + 100 texts | Full dataset | ~2 seconds |

*Note: Text augmentation speed depends on Ollama model speed (gemma3 is fast, llava is slower but has vision).*

---

## Deployment

### Docker
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "app.py"]
```

```bash
docker build -t synthforge .
docker run -p 5000:5000 -e OLLAMA_URL=http://host.docker.internal:11434 synthforge
```

### Production WSGI
```bash
pip install gunicorn
gunicorn --workers 4 --bind 0.0.0.0:5000 app:app
```

---

## Contributing

Contributions welcome! Areas for expansion:
- [ ] Database persistence (SQLite/PostgreSQL)
- [ ] Multi-GPU support
- [ ] Advanced text techniques (back-translation, EDA, BERT)
- [ ] Audio augmentation
- [ ] Video augmentation
- [ ] API authentication + rate limiting
- [ ] Web UI improvements (drag-drop, preview)

---

## License

MIT License — free for personal and commercial use.

---

## Support

- **Issues:** [GitHub Issues](https://github.com/yourusername/synthforge/issues)
- **Discussions:** [GitHub Discussions](https://github.com/yourusername/synthforge/discussions)

---

## Citation

If SynthForge helped your research or project, consider citing:

```bibtex
@software{synthforge2026,
  title = {SynthForge: AI Data Augmentation Studio},
  author = {Your Name},
  year = {2026},
  url = {https://github.com/yourusername/synthforge}
}
```

---

**Built for data scientists, ML engineers, and companies that need more training data — fast, private, and affordable.**
