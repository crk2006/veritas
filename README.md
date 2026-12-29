# VERITAS Labs — Optical Forensics & Digital Identity Verification (PS-02)

Full-stack, multi-modal deepfake and AI-generated content verification platform combining **pretrained Hugging Face neural models**, **deterministic signal forensics**, **open-source benchmark datasets**, and a high-precision **Obsidian Liquid Glass** darkroom UI.

---

## Features

- **4-Modality Interactive Analyzer Studio**
  - **Image Forensics:** Multi-model pretrained neural ensemble (`dima806/deepfake_vs_real_image_detection` ViT-B/16 + `Ateeqq/ai-vs-human-image-detector` + `Organika/sdxl-detector`), multi-scale FFT **Gemini / Imagen visible sparkle watermark detector** (with clickable bounding-box highlight), real pixel **ELA heatmap**, **2D FFT spectrum**, **2.6× optical magnifier loupe**, split-screen wipe compare, and EXIF/C2PA/AI-tag byte inspection.
  - **Audio Forensics:** Native PyAV decoding for `.ogg` Opus (WhatsApp voice notes), `.mp3`, `.wav`, `.m4a` + **`MelodyMachine/Deepfake-audio-detection-V2`** (Wav2Vec2), real waveform RMS & STFT spectrogram canvases, dead-zero silence & roll-off analysis, and clickable anomaly markers.
  - **Video Forensics:** Frame-by-frame scrubber, color-coded authenticity strip, blink-rate naturalness, lip-sync drift (ms), and head-pose jitter sparklines with clickable timestamp jumps.
  - **Text Forensics:** **`VSAsteroid/ai-text-detector-hc3`** (DistilBERT trained on HC3) fused with sentence burstiness (CV), lexical diversity (TTR), LLM marker phrases, zero-width Unicode watermark scan, and sentence-level attribution heatmaps.
- **Resilient Hybrid Engine:** Automatically connects to the local Python FastAPI ML backend (`http://127.0.0.1:8000`) when running, and gracefully falls back to deterministic browser-side signal forensics (real Canvas ELA, texture sharpness, Web Audio PCM decode, NLP burstiness/markers) when offline — never random mock scores.
- **Sample Lab & Datasets Hub:** 14 curated benchmark specimens spanning authentic media, deepfakes, voice clones, AI text, and borderline compression edge cases, plus live batch evaluation and side-by-side comparison.
- **Performance & Benchmarking:** Clickable Confusion Matrix, ROC curve with AUC and live moving operating-point reticle, Decision Threshold Slider (`τ = 0.15–0.85`), score distribution histogram, and per-modality breakdown.
- **Assessment Report & Export Center:** Executive dossiers with genuine Web Crypto / SHA-256 fingerprints, visual snapshots, evidence ledger, JSON export, clipboard summary, and clean `@media print` Save-as-PDF layout.

---

## Integrated Benchmark Datasets

| Modality | Dataset | Paired Model / Repo |
| --- | --- | --- |
| Image | CIFAKE (120k real vs SD) | `dima806/deepfake_vs_real_image_detection` |
| Image | Deepfake vs Real Faces (190k+) | `Ateeqq/ai-vs-human-image-detector` & `Organika/sdxl-detector` |
| Video | FaceForensics++ (c23 / c40) | Spatial CNN + Temporal Lip-Sync Engine |
| Audio | ASVspoof 2019 LA & 2021 DF | `MelodyMachine/Deepfake-audio-detection-V2` |
| Text | Hello-SimpleAI/HC3 (85k+) | `VSAsteroid/ai-text-detector-hc3` |
| Text | Defactify Multi-LLM (73k+) | DistilBERT HC3 + Burstiness/Entropy Fusion |

---

## Quick Start (Local)

### Prerequisites
- **Node.js 18+** and `npm`
- **Python 3.12** (recommended for PyTorch CPU + Transformers)

### 1. Install Frontend Dependencies
```bash
npm install
```

### 2. Set Up Python ML Backend
```powershell
python -m venv backend\.venv
backend\.venv\Scripts\pip.exe install "torch==2.6.0+cpu" --index-url https://download.pytorch.org/whl/cpu
backend\.venv\Scripts\pip.exe install -r backend\requirements.txt
```

### 3. Run Both Servers
**Windows one-click:**
```powershell
.\start.ps1
```
**Or manually in two terminals:**
```powershell
# Terminal 1 — FastAPI ML Backend (http://127.0.0.1:8000)
backend\.venv\Scripts\python.exe -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000

# Terminal 2 — Vite Frontend (http://localhost:5173)
npm run dev
```

First backend startup downloads and caches the Hugging Face model weights locally. Subsequent startups load from local cache.

---

## API Endpoints

- `GET /api/health` — Live model load status and engine label
- `GET /api/datasets` — Benchmark dataset catalog
- `GET /api/local-media` — Discovers optional test media in workspace folders
- `POST /api/analyze/image` — Multipart image upload → 3-model ensemble + Gemini watermark CV + ELA/FFT/EXIF
- `POST /api/analyze/audio` — Multipart audio upload → PyAV decode + Wav2Vec2 + STFT acoustics
- `POST /api/analyze/text` — JSON `{ text, title }` → HC3 DistilBERT + burstiness/entropy/watermark NLP

---

## Architecture

```text
defendx/
├── backend/
│   ├── app.py                # FastAPI server + 3× Image ensemble + Audio Wav2Vec2 + Text HC3 + Watermark CV
│   ├── datasets_catalog.py   # Open-source dataset manifest
│   ├── evaluate_datasets.py  # Reproducible benchmark manifest CLI
│   └── requirements.txt      # Tested Python dependencies (PyTorch 2.6 CPU + Transformers 4.49 + NumPy <2.2)
├── src/
│   ├── components/           # Obsidian Liquid Glass UI, viewports, ConfidenceGauge, CompareModal, ToastProvider
│   │   └── views/            # Overview, Analyzer Studio, Sample Lab, Performance, Report Center
│   ├── data/samples.ts       # Curated 14-sample suite, datasets metadata, team profile
│   ├── services/
│   │   ├── inferenceAdapter.ts # Hybrid backend-first + local fallback adapter & metrics engine
│   │   └── realForensics.ts    # Deterministic browser pixel ELA, texture, PCM audio & NLP engines
│   ├── types/forensics.ts    # Shared TypeScript interfaces
│   └── utils/visualGenerators.ts # Canvas renderers for portraits, real ELA/FFT maps, waveforms & spectrograms
├── start.ps1                 # Windows launcher for both backend & frontend
├── index.html
├── vite.config.ts
└── tsconfig.json
```

---

## Responsible Use Notice

Automated deepfake detectors exhibit concept drift across newly released generative models and lossy social-media recompression (such as WhatsApp JPEG/Opus). Always corroborate automated scores and explainable evidence cards with human review for high-stakes decisions. All analysis runs **locally** with zero cloud retention.
