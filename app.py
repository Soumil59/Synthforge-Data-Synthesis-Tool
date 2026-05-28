"""
SynthForge — AI Data Augmentation Studio
Python/Flask backend with Ollama + PIL/OpenCV/Albumentations
"""

import os, io, uuid, json, base64, zipfile, time, logging
from pathlib import Path
from datetime import datetime

from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import requests

# ── Optional heavy deps (graceful fallback if not installed) ──────────────────
try:
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import albumentations as A
    ALB_AVAILABLE = True
except ImportError:
    ALB_AVAILABLE = False

# ── App setup ─────────────────────────────────────────────────────────────────
import sys
from pathlib import Path

# Get the directory where app.py is located
BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")
CORS(app)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger("synthforge")

UPLOAD_DIR  = Path("uploads")
EXPORT_DIR  = Path("exports")
UPLOAD_DIR.mkdir(exist_ok=True)
EXPORT_DIR.mkdir(exist_ok=True)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# ── In-memory session store (replace with Redis for production) ───────────────
sessions: dict = {}   # session_id -> { images: [...], texts: [...] }


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def pil_to_b64(img: "Image.Image", fmt="JPEG", quality=92) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def b64_to_pil(b64: str) -> "Image.Image":
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data)).convert("RGB")


def ollama_chat(model: str, prompt: str, image_b64: str = None) -> str:
    payload = {
        "model": model,
        "stream": False,
        "messages": [{"role": "user", "content": prompt}],
    }
    if image_b64:
        payload["messages"][0]["images"] = [image_b64]
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        raise RuntimeError("Cannot connect to Ollama. Make sure it is running with OLLAMA_ORIGINS=*")
    except Exception as e:
        raise RuntimeError(f"Ollama error: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE AUGMENTATION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def build_albumentations_pipeline(params: dict) -> list:
    """Build an albumentations transform list from frontend params."""
    transforms = []
    strength   = 1.0 - params.get("similarity", 0.85)
    mode       = params.get("aug_mode", "similar")

    if params.get("lighting", True):
        brt = 0.15 * strength * (2 if mode != "similar" else 0.5)
        ctr = 0.15 * strength * (2 if mode != "similar" else 0.5)
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=brt, contrast_limit=ctr, p=0.9))

    if params.get("color", True):
        sat = 0.3 * params.get("style_variation", 0.3)
        transforms.append(A.HueSaturationValue(
            hue_shift_limit=int(20 * params.get("style_variation", 0.3)),
            sat_shift_limit=int(30 * sat),
            val_shift_limit=10, p=0.8))

    if params.get("perspective", False) or mode == "edge":
        transforms.append(A.Perspective(scale=(0.02, 0.08), p=0.5))
        transforms.append(A.HorizontalFlip(p=0.4))

    if params.get("noise", False) or mode == "edge":
        transforms.append(A.GaussNoise(std_range=(5, 25), p=0.5))
        transforms.append(A.ISONoise(p=0.3))

    if params.get("bg_swap", False):
        transforms.append(A.RandomFog(fog_coef_lower=0.05, fog_coef_upper=0.2, p=0.3))

    if mode == "varied":
        transforms.append(A.RandomGamma(gamma_limit=(80, 120), p=0.6))
        transforms.append(A.CLAHE(p=0.3))
        transforms.append(A.Sharpen(p=0.3))

    if mode == "edge":
        transforms.append(A.MotionBlur(blur_limit=5, p=0.3))
        transforms.append(A.Downscale(scale_range=(0.6, 0.9), p=0.3))
        transforms.append(A.RandomShadow(p=0.4))

    if mode == "domain":
        transforms.append(A.RandomBrightnessContrast(p=0.7))
        transforms.append(A.ColorJitter(p=0.5))
        transforms.append(A.ToGray(p=0.1))

    transforms.append(A.RandomRotate90(p=0.2))

    return transforms


def augment_image_pil(img: "Image.Image", params: dict, variant_idx: int) -> tuple["Image.Image", list]:
    """PIL-only augmentation fallback when albumentations not available."""
    applied = []
    strength = 1.0 - params.get("similarity", 0.85)
    rng = lambda off=0: abs(((variant_idx * 137.508 + 1.618 + off) % 7) / 7)

    if params.get("lighting", True):
        factor = 0.8 + rng(1) * 0.5 * (1 + strength)
        img = ImageEnhance.Brightness(img).enhance(factor)
        img = ImageEnhance.Contrast(img).enhance(0.85 + rng(2) * 0.35)
        applied.append("Lighting")

    if params.get("color", True):
        img = ImageEnhance.Color(img).enhance(0.6 + rng(3) * 0.9)
        applied.append("Color")

    if params.get("noise", False):
        img = img.filter(ImageFilter.GaussianBlur(radius=rng(4) * 1.5 * strength))
        applied.append("Blur/Noise")

    if params.get("perspective", False) and rng(5) > 0.5:
        img = ImageOps.mirror(img)
        applied.append("Flip")

    img = ImageEnhance.Sharpness(img).enhance(0.8 + rng(6) * 0.6)
    applied.append("Sharpness")
    return img, applied


def augment_image_cv2(img_np: "np.ndarray", params: dict, variant_idx: int) -> tuple["np.ndarray", list]:
    """OpenCV augmentation when albumentations not available but cv2 is."""
    applied = []
    strength = 1.0 - params.get("similarity", 0.85)
    seed = int(variant_idx * 137 + 42)
    rng = np.random.default_rng(seed)

    # Brightness / contrast
    if params.get("lighting", True):
        alpha = 0.7 + rng.random() * 0.7 * (1 + strength)
        beta  = int((rng.random() - 0.5) * 40 * strength)
        img_np = cv2.convertScaleAbs(img_np, alpha=alpha, beta=beta)
        applied.append("Lighting")

    # Color
    if params.get("color", True):
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.integers(-15, 15)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * (0.6 + rng.random() * 0.8), 0, 255)
        img_np = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        applied.append("Color")

    # Gaussian noise
    if params.get("noise", False) or params.get("aug_mode") == "edge":
        noise = rng.normal(0, 8 * strength, img_np.shape).astype(np.float32)
        img_np = np.clip(img_np.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        applied.append("Noise")

    # Flip
    if params.get("perspective", False) and rng.random() > 0.5:
        img_np = cv2.flip(img_np, 1)
        applied.append("Flip")

    # Blur for edge case
    if params.get("aug_mode") == "edge" and rng.random() > 0.6:
        k = int(rng.integers(1, 3)) * 2 + 1
        img_np = cv2.GaussianBlur(img_np, (k, k), 0)
        applied.append("Blur")

    applied.append("CV2")
    return img_np, applied


def augment_single(b64_image: str, params: dict, variant_idx: int) -> dict:
    """Run the best available augmentation pipeline on one image."""
    applied = []

    if ALB_AVAILABLE and CV2_AVAILABLE:
        # Best path: albumentations
        data    = base64.b64decode(b64_image)
        np_arr  = np.frombuffer(data, np.uint8)
        img_np  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        img_np  = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)

        transform_list = build_albumentations_pipeline(params)
        if transform_list:
            transform = A.Compose(transform_list)
            result    = transform(image=img_np)
            img_np    = result["image"]
            applied   = [t.__class__.__name__ for t in transform_list]

        out_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        _, buf  = cv2.imencode(".jpg", out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out_b64 = base64.b64encode(buf).decode()

    elif CV2_AVAILABLE:
        data   = base64.b64decode(b64_image)
        np_arr = np.frombuffer(data, np.uint8)
        img_np = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        img_np = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
        img_np, applied = augment_image_cv2(img_np, params, variant_idx)
        out_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        _, buf  = cv2.imencode(".jpg", out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out_b64 = base64.b64encode(buf).decode()

    elif PIL_AVAILABLE:
        pil_img = b64_to_pil(b64_image)
        pil_img, applied = augment_image_pil(pil_img, params, variant_idx)
        out_b64 = pil_to_b64(pil_img)

    else:
        raise RuntimeError("No image processing library available. Install: pip install Pillow")

    return {"dataUrl": f"data:image/jpeg;base64,{out_b64}", "augTypes": applied}


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTES — STATUS
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_file(STATIC_DIR / "index.html")


@app.route("/api/status")
def status():
    libs = {
        "PIL":            PIL_AVAILABLE,
        "OpenCV":         CV2_AVAILABLE,
        "Albumentations": ALB_AVAILABLE,
    }
    # Check Ollama
    ollama_ok = False
    ollama_models = []
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        if r.ok:
            ollama_ok     = True
            ollama_models = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass

    return jsonify({
        "status":       "ok",
        "libs":         libs,
        "ollama":       ollama_ok,
        "ollama_url":   OLLAMA_URL,
        "models":       ollama_models,
        "python":       True,
    })


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTES — MODELS
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/models")
def get_models():
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        return jsonify({"models": models})
    except Exception as e:
        return jsonify({"error": str(e), "models": []}), 503


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTES — IMAGE AUGMENTATION
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/image/analyze", methods=["POST"])
def analyze_image():
    """Ask Ollama to describe an image for augmentation context."""
    body  = request.json or {}
    model = body.get("model", "gemma3")
    b64   = body.get("image", "")
    name  = body.get("name", "image")

    if not b64:
        return jsonify({"error": "No image provided"}), 400

    # Strip data URL prefix if present
    if "," in b64:
        b64 = b64.split(",", 1)[1]

    prompt = (
        "Analyze this image for data augmentation. Describe concisely:\n"
        "1. Subject/content\n2. Color palette\n3. Lighting style\n"
        "4. Composition & framing\n5. Textures & materials\n6. Background\n7. Mood/aesthetic\n"
        "Be technical and specific. 150 words max."
    )
    try:
        description = ollama_chat(model, prompt, b64)
        return jsonify({"description": description, "name": name})
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503


@app.route("/api/image/augment", methods=["POST"])
def augment_images():
    """
    Receive a batch of images + params, return augmented variants.
    Body: { images: [{name, b64}], params: {...}, count: int, model: str }
    """
    body   = request.json or {}
    images = body.get("images", [])
    params = body.get("params", {})
    count  = min(int(body.get("count", 4)), 20)
    model  = body.get("model", "gemma3")

    if not images:
        return jsonify({"error": "No images provided"}), 400
    if not PIL_AVAILABLE and not CV2_AVAILABLE:
        return jsonify({"error": "No image library. Run: pip install Pillow opencv-python"}), 500

    results = []
    for img_data in images:
        raw_b64 = img_data.get("b64", "")
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        name = img_data.get("name", "image")

        # Analyze with Ollama if vision model
        description = ""
        vision_models = {"llava", "llama3.2-vision", "gemma3", "bakllava", "minicpm", "moondream"}
        is_vision = any(v in model.lower() for v in vision_models)
        if is_vision:
            try:
                r = requests.post(
                    f"{OLLAMA_URL}/api/chat",
                    json={
                        "model": model, "stream": False,
                        "messages": [{"role": "user",
                                      "content": "Describe this image briefly for augmentation context.",
                                      "images": [raw_b64]}]
                    }, timeout=60)
                if r.ok:
                    description = r.json()["message"]["content"]
            except Exception:
                pass  # continue without description

        # Generate variants
        variants = []
        for v in range(count):
            try:
                aug = augment_single(raw_b64, params, v)
                aug["sourceName"] = name
                aug["variantIdx"] = v
                aug["description"] = description
                variants.append(aug)
            except Exception as e:
                log.warning(f"Variant {v} failed for {name}: {e}")

        results.append({"name": name, "variants": variants})

    return jsonify({"results": results, "total": sum(len(r["variants"]) for r in results)})


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTES — TEXT AUGMENTATION
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/text/augment", methods=["POST"])
def augment_text():
    """
    Augment text samples via Ollama.
    Body: { samples: [str], mode, count, params, model }
    """
    body    = request.json or {}
    samples = body.get("samples", [])
    mode    = body.get("mode", "paraphrase")
    count   = min(int(body.get("count", 5)), 20)
    params  = body.get("params", {})
    model   = body.get("model", "gemma3")

    if not samples:
        return jsonify({"error": "No text samples provided"}), 400

    mode_instructions = {
        "paraphrase": f"Rewrite the text in {count} different ways, preserving exact meaning but varying structure, vocabulary, and phrasing.",
        "expand":     f"Create {count} expanded versions, adding relevant details and context while keeping the core message.",
        "contract":   f"Create {count} shortened/compressed versions, maintaining essential meaning in fewer words.",
        "style":      f"Rewrite in {count} different tones/registers (formal, casual, technical, simplified, persuasive) while keeping content.",
    }

    all_variants = []
    for sample in samples:
        constraints = []
        if params.get("domain_terms"):  constraints.append("PRESERVE domain-specific terminology, proper nouns, and technical terms exactly.")
        if params.get("tone"):          constraints.append("MAINTAIN the original tone, register, and formality level.")
        if params.get("typos"):         constraints.append("Add occasional realistic typos and informal language naturally (5% of words max).")
        if params.get("multilang"):     constraints.append("Make one variant in the most contextually relevant alternative language.")

        sem   = params.get("semantic_fidelity", 80)
        vocab = params.get("vocab_diversity", 60)
        struct = params.get("struct_variety", 50)

        prompt = f"""You are a data augmentation engine for ML training datasets.

ORIGINAL SAMPLE:
\"\"\"
{sample}
\"\"\"

TASK: {mode_instructions.get(mode, mode_instructions['paraphrase'])}

PARAMETERS:
- Semantic fidelity: {sem}% (how closely variants must preserve meaning)
- Vocabulary diversity: {vocab}% (lexical variation allowed)
- Sentence structure variety: {struct}% (syntactic variation allowed)
{chr(10).join('- ' + c for c in constraints)}

CRITICAL: Return ONLY a valid JSON array of exactly {count} strings.
No explanation, no markdown fences, no preamble. Start with [ and end with ].
Example: ["variant one", "variant two"]"""

        try:
            raw   = ollama_chat(model, prompt)
            clean = raw.strip().replace("```json", "").replace("```", "").strip()
            # Extract JSON array robustly
            start = clean.find("[")
            end   = clean.rfind("]") + 1
            if start == -1 or end == 0:
                raise ValueError("Model did not return a JSON array")
            parsed = json.loads(clean[start:end])
            variants = parsed if isinstance(parsed, list) else [parsed]
            all_variants.extend([
                {"text": str(v), "mode": mode, "source": sample[:80]} for v in variants
            ])
        except json.JSONDecodeError as e:
            log.error(f"JSON parse error: {e}\nRaw: {raw[:200]}")
            return jsonify({"error": f"Model output could not be parsed as JSON. Try a different model or reduce count. Detail: {e}"}), 422
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 503

    return jsonify({"variants": all_variants, "total": len(all_variants)})


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTES — EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/api/export", methods=["POST"])
def export_dataset():
    """
    Bundle images + texts into a downloadable ZIP.
    Body: { images: [...], texts: [...], format, metadata }
    """
    body     = request.json or {}
    images   = body.get("images", [])
    texts    = body.get("texts", [])
    fmt      = body.get("format", "json")
    metadata = body.get("metadata", {})
    inc_ts   = body.get("include_timestamps", True)

    dataset_id  = uuid.uuid4().hex[:8]
    export_time = datetime.utcnow().isoformat() + "Z"

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:

        # ── Dataset manifest ──────────────────────────────────────────────────
        manifest = {
            "synthforge_version": "1.0",
            "dataset_id":         dataset_id,
            "created":            export_time if inc_ts else None,
            "format":             fmt,
            "augmentation_mode":  metadata.get("aug_mode", ""),
            "text_mode":          metadata.get("text_mode", ""),
            "image_count":        len(images),
            "text_count":         len(texts),
            "total_items":        len(images) + len(texts),
            "libs_used":          {
                "PIL":            PIL_AVAILABLE,
                "OpenCV":         CV2_AVAILABLE,
                "Albumentations": ALB_AVAILABLE,
            },
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))

        # ── Images ────────────────────────────────────────────────────────────
        img_records = []
        for i, img in enumerate(images):
            fname = f"images/synth_{i:04d}_{img.get('sourceName','img').replace(' ','_')}.jpg"
            b64   = img.get("dataUrl", "")
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            if b64:
                zf.writestr(fname, base64.b64decode(b64))
            img_records.append({
                "id":           f"img_{i:04d}",
                "file":         fname,
                "label":        "synthetic",
                "source":       img.get("sourceName", ""),
                "augmentations":img.get("augTypes", []),
                "variant_idx":  img.get("variantIdx", i),
                "description":  img.get("description", ""),
                "created":      export_time if inc_ts else None,
            })

        # ── Texts ─────────────────────────────────────────────────────────────
        txt_records = []
        for i, txt in enumerate(texts):
            txt_records.append({
                "id":      f"txt_{i:04d}",
                "label":   "synthetic",
                "mode":    txt.get("mode", ""),
                "source":  txt.get("source", ""),
                "text":    txt.get("text", ""),
                "created": export_time if inc_ts else None,
            })

        # ── Format-specific outputs ───────────────────────────────────────────
        if fmt in ("json", "hf"):
            full = {"manifest": manifest, "images": img_records, "texts": txt_records}
            zf.writestr("dataset.json", json.dumps(full, indent=2))

            if fmt == "hf":
                # HuggingFace datasets-compatible splits
                hf = {
                    "train": txt_records,
                    "features": {"id": "string", "label": "string", "text": "string", "source": "string"},
                }
                zf.writestr("dataset_dict.json", json.dumps(hf, indent=2))

        elif fmt == "jsonl":
            lines = [json.dumps(r) for r in img_records + txt_records]
            zf.writestr("dataset.jsonl", "\n".join(lines))

        elif fmt == "csv":
            rows = ["id,label,type,source,content,augmentations"]
            for r in img_records:
                rows.append(f"{r['id']},synthetic,image,\"{r['source']}\",\"{r['file']}\",\"{';'.join(r['augmentations'])}\"")
            for r in txt_records:
                text_escaped = r["text"].replace('"', '""')
                rows.append(f"{r['id']},synthetic,text,\"{r['source']}\",\"{text_escaped}\",{r['mode']}")
            zf.writestr("dataset.csv", "\n".join(rows))

        elif fmt == "txt":
            plain = "\n\n---\n\n".join(r["text"] for r in txt_records)
            zf.writestr("texts.txt", plain)

        # Always include a README
        readme = f"""# SynthForge Dataset — {dataset_id}

Generated: {export_time}
Format: {fmt}
Images: {len(images)}
Texts:  {len(texts)}
Total:  {len(images) + len(texts)}

## Structure
- manifest.json     — dataset metadata
- dataset.{fmt if fmt != 'hf' else 'json'}  — all records
- images/           — synthetic image files (JPEG)
- texts.txt         — plain text variants (if txt format)

## Usage
```python
import json
with open("dataset.json") as f:
    ds = json.load(f)
print(ds["manifest"])
```
"""
        zf.writestr("README.md", readme)

    zip_buf.seek(0)
    filename = f"synthforge_{dataset_id}_{fmt}.zip"
    return send_file(zip_buf, mimetype="application/zip",
                     as_attachment=True, download_name=filename)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    log.info(f"SynthForge starting on http://localhost:{port}")
    log.info(f"Ollama URL: {OLLAMA_URL}")
    log.info(f"PIL: {PIL_AVAILABLE}  |  OpenCV: {CV2_AVAILABLE}  |  Albumentations: {ALB_AVAILABLE}")
    app.run(host="0.0.0.0", port=port, debug=False)
