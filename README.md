# TV Shopping Highlight Generator

AI-powered pipeline that automatically extracts highlight moments from TV shopping videos using OCR, ASR, and LLM analysis.

## Overview

This system analyzes German TV shopping content (e.g., QVC) to identify the most compelling product showcase moments based on:
- Price reveals and promotional offers
- Product demonstrations and features
- Visual overlays (prices, item numbers, urgency indicators)
- Speech content (product descriptions, benefits)

The pipeline generates a highlight reel (150-180 seconds) from full-length videos (30-60+ minutes).

---

## Architecture

### Isolated Multi-Process Design

```text
                         main.py (System Python)
                              |
                    ┌─────────┴──────────┐
                    |                    |
                    | Ollama LLM Client  |
                    | Data Compression   |
                    | Video Processing   |
                    └─────────┬──────────┘
                              |
             ┌────────────────┼────────────────┐
             |                |                |
             v                v                v
      ocr_worker.py    asr_worker.py    Ollama Server
      (.venv_ocr)      (.venv_asr)      (External)
             |                |                |
       PaddleOCR         Qwen3-ASR        Qwen 3.5
       PP-OCRv6          1.7B + Aligner   27B (Q4_K_M)
             |                |                |
             └────── NVIDIA GPU (8GB) ────────┘
                    RTX 3060 / Equivalent
```

### Why Isolated Processes?

**Problem:** PaddlePaddle (CUDA 11.x) and PyTorch (CUDA 12.x) have conflicting CUDA/cuDNN dependencies.

**Solution:** Run OCR and ASR in separate Python subprocesses with isolated virtual environments. Main process never imports either framework.

**Benefits:**
- ✅ No dependency conflicts
- ✅ Memory efficient (workers load → run → exit → free VRAM)
- ✅ Fault tolerant (OCR crash doesn't kill ASR)
- ✅ Sequential execution prevents VRAM overflow

---

## Features

### 1. Intelligent OCR Capture
- **PP-OCRv6** (German/Latin script optimized)
- **Adaptive sampling**: Dense (6.7s) during speech, sparse (12.5s) during silence
- **Scene-change detection**: Extra samples around product transitions
- **Text-change detection**: Only captures when overlay content changes
- **Noise filtering**: Rejects non-text, single chars, wrong-language OCR
- **Page-dump compression**: Extracts structured fields from QVC overlays

### 2. Advanced Speech Recognition
- **Qwen3-ASR 1.7B** + **Forced Aligner 0.6B**
- **VAD-driven segmentation**: Silero VAD detects speech regions
- **Acoustic refinement**: Energy-based boundary detection
- **Smart sentence merging**: 1.8s pause threshold prevents fragmentation
- **Timestamp precision**: Word-level alignment via forced aligner
- **German language model**: Optimized for TV shopping vocabulary

### 3. LLM-Powered Analysis
- **Model**: Qwen 3.5 27B (Q4_K_M quantization)
- **Context**: 128K tokens (can handle 2-3 hour videos)
- **Task**: Semantic analysis of OCR + ASR to identify highlight moments
- **Output**: Timestamped clips with justification (price reveal, demo, offer)
- **Constraints**: 150-180s total, 4-15s per clip, no overlaps

### 4. Data Compression (35-58% Token Reduction)
- **OCR compression**: 1459 → 820 events
  - Exact duplicate removal (4s window)
  - Fuzzy duplicate removal (10s window, 70% similarity)
  - Brand name consolidation (30s window)
  - Page dump field extraction (200+ chars → ~80 char JSON)
  - 1 decimal timestamp precision

- **ASR compression**: 610 → 526 segments
  - Filler word removal ("ja", "äh", "genau")
  - Short low-content segment removal
  - Consecutive segment merging (<0.3s gap)
  - Language tag removal (mono-language files)
  - 1 decimal timestamp precision

---

## System Requirements

### Hardware
- **GPU**: NVIDIA 8GB+ VRAM (RTX 3060 or better)
  - OCR: ~1.5-2GB VRAM
  - ASR: ~4-5GB VRAM
  - Sequential execution prevents overflow
- **RAM**: 16GB+ recommended
- **Storage**: 10GB+ for models

### Software
- **OS**: Windows 10/11 x64
- **Python**: 3.11 x64
- **CUDA**: Compatible NVIDIA driver (525+)
- **FFmpeg**: Required for video/audio processing
- **Ollama**: Required for LLM inference

---

## Installation

### 1. Install Prerequisites

```powershell
# Install Ollama (if not installed)
# Download from: https://ollama.com/download

# Verify FFmpeg is available
ffmpeg -version
```

### 2. Pull LLM Model

```powershell
ollama pull qwen3.5:27b-q4_K_M
```

### 3. Create Virtual Environments

```powershell
# Run setup script (creates .venv_ocr, .venv_asr, .venv_llm)
Set-ExecutionPolicy -Scope Process Bypass
.\setup_windows.ps1
```

This creates:
- `.venv_ocr`: PaddlePaddle GPU + PaddleOCR
- `.venv_asr`: PyTorch CUDA + Qwen3-ASR + Silero VAD
- `.venv_llm`: (Optional) For future LLM isolation

### 4. Verify Installation

```powershell
# Check OCR environment
.\.venv_ocr\Scripts\python.exe -c "import paddle; print(f'CUDA: {paddle.device.is_compiled_with_cuda()}')"

# Check ASR environment
.\.venv_asr\Scripts\python.exe -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Check Ollama
ollama list
```

---

## Usage

### Basic Usage

```powershell
python main.py
```

**Pipeline steps:**
1. Select video file (GUI dialog)
2. Extract audio (16kHz mono WAV)
3. Run ASR (speech transcription)
4. Generate adaptive OCR schedule (based on ASR)
5. Run OCR (text extraction)
6. Compress OCR + ASR data
7. Analyze with LLM (identify highlights)
8. Cut clips from video
9. Concatenate into final highlight reel

**Output:**
- `processing/highlight_reel.mp4` - Final compilation
- `processing/highlight_plan.json` - LLM decisions
- `processing/asr_results.json` - Speech transcription
- `processing/ocr_results.json` - Text extraction

---

## Configuration

### Key Parameters (main.py)

```python
# LLM Context
LLM_CONTEXT = 131072  # 128K tokens (supports 2-3 hour videos)
LLM_MAX_OUTPUT = 8192  # Response length

# Highlight Duration
TARGET_HIGHLIGHT_DURATION = 150.0  # Target seconds
MAX_HIGHLIGHT_DURATION = 180.0     # Maximum seconds
MIN_HIGHLIGHT_DURATION = 4.0       # Min clip length
MAX_SINGLE_HIGHLIGHT_DURATION = 15.0  # Max clip length

# OCR Sampling
USE_ADAPTIVE_OCR_SAMPLING = True
ADAPTIVE_DENSE_FPS = 0.15   # 6.7s during speech
ADAPTIVE_SPARSE_FPS = 0.08  # 12.5s during silence

# Model
LLM_MODEL = "qwen3.5:27b-q4_K_M"
OLLAMA_URL = "http://127.0.0.1:11434"
```

### ASR Parameters (workers/asr_worker.py)

```python
# Sentence Segmentation
SENTENCE_PAUSE_SECONDS = 1.8  # Pause threshold
MIN_SENTENCE_SECONDS = 1.0    # Min sentence duration
MIN_REGION_SECONDS = 1.0      # Min acoustic region

# VAD
VAD_THRESHOLD = 0.45
MIN_SPEECH_DURATION_MS = 500
MIN_SILENCE_DURATION_MS = 1200
```

---

## Performance

### Processing Time (1-hour video, RTX 3060)

| **Stage** | **Time** | **Notes** |
|-----------|----------|-----------|
| Audio extraction | ~5s | FFmpeg |
| ASR transcription | ~8-12 min | Qwen3-ASR 1.7B |
| Scene detection | ~30-45s | FFprobe |
| OCR sampling | ~5-8 min | PP-OCRv6 (adaptive) |
| LLM analysis | ~2-4 min | Qwen 3.5 27B |
| Video cutting | ~30-60s | FFmpeg |
| **Total** | **~18-25 min** | |

### Token Efficiency

| **Metric** | **Before Compression** | **After Compression** | **Reduction** |
|------------|------------------------|----------------------|---------------|
| OCR events | 1459 | 820 | 44% |
| ASR segments | 610 | 526 | 14% |
| Total tokens | ~47,000 | ~36,800 | 22% |
| Context usage | 144% (overflow) | 30% (fits) | ✅ |

---

## Architecture Highlights

### 1. Isolated Dependencies
- **Main process**: Only Ollama client (lightweight)
- **OCR worker**: PaddlePaddle + PaddleOCR (separate process)
- **ASR worker**: PyTorch + Qwen3-ASR (separate process)
- **No conflicts**: Each has its own CUDA stack

### 2. Sequential GPU Usage
```
Timeline:
[====== ASR (4-5GB) ======]
                           [====== OCR (1.5-2GB) ======]
                                                        [== LLM (Ollama) ==]
```
Workers exit after completion → VRAM freed for next stage

### 3. Adaptive Sampling
- **Dense sampling**: Product presentations (speech)
- **Sparse sampling**: Transitions (silence)
- **Scene-based**: Extra samples at cuts
- **Result**: 60-70% fewer OCR frames, same quality

### 4. Data Compression
- **Deduplication**: Exact + fuzzy matching
- **Field extraction**: Structured data from overlays
- **Token optimization**: 1 decimal precision, tag removal
- **Result**: 35-58% token reduction

---

## File Structure

```text
Prototype/
├── main.py                    # Main orchestrator
├── workers/
│   ├── ocr_worker.py          # PaddleOCR subprocess
│   └── asr_worker.py          # Qwen3-ASR subprocess
├── processing/                # Temporary files (gitignored)
│   ├── audio.wav
│   ├── asr_results.json
│   ├── ocr_results.json
│   ├── adaptive_schedule.json
│   ├── highlight_plan.json
│   ├── clips/                 # Individual clips
│   └── highlight_reel.mp4     # Final output
├── .venv_ocr/                 # OCR virtual environment
├── .venv_asr/                 # ASR virtual environment
├── .venv_llm/                 # (Optional) LLM environment
├── setup_windows.ps1          # Environment setup script
├── .gitignore
└── README.md
```

---

## Troubleshooting

### "CUDA not available" in ASR
```powershell
# Reinstall PyTorch with CUDA
.\.venv_asr\Scripts\pip.exe uninstall -y torch
.\.venv_asr\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu121
```

### "CUDA not available" in OCR
```powershell
# Verify PaddlePaddle GPU build
.\.venv_ocr\Scripts\pip.exe uninstall -y paddlepaddle
.\.venv_ocr\Scripts\pip.exe install paddlepaddle-gpu
```

### "Model not found" error
```powershell
# Pull Qwen model
ollama pull qwen3.5:27b-q4_K_M
```

### VRAM overflow
- Reduce OCR sampling: `ADAPTIVE_DENSE_FPS = 0.1` (every 10s)
- Use smaller LLM: `ollama pull qwen3.5:14b-q4_K_M`
- Check GPU isn't being used by other apps

### Token budget exceeded
- Increase context: `LLM_CONTEXT = 196608` (192K)
- Reduce video length: Process in chunks
- Decrease OCR sampling density

---

## Future Enhancements

- [ ] Multi-language support (English, French)
- [ ] Custom LLM fine-tuning for TV shopping domain
- [ ] Real-time streaming processing
- [ ] Web UI for batch processing
- [ ] Highlight customization (duration, theme, product type)
- [ ] Export for social media (Instagram, TikTok formats)

---

## License

[Add your license here]

## Credits

**Models:**
- Qwen3-ASR (Alibaba Cloud)
- PP-OCRv6 (PaddlePaddle)
- Qwen 3.5 (Alibaba Cloud)
- Silero VAD (Silero)

**Frameworks:**
- PaddlePaddle, PyTorch, Ollama, FFmpeg
