# Advertisement Video AI Pipeline

## Architecture

The application is deliberately split into three Python runtimes:

```text
                         Windows host
                              |
                         main.py
                   (no Paddle / no Torch)
                              |
             +----------------+----------------+
             |                                 |
             v                                 v
      .venv_ocr process                  .venv_asr process
      ocr_worker.py                      asr_worker.py
             |                                 |
       PaddlePaddle GPU                  PyTorch GPU
       + PaddleOCR                      + Transformers
             |                                 |
             +------------ GPU 0 -------------+
```

The important part is **process + virtual-environment isolation**.

The parent process never imports PaddlePaddle or PyTorch. Therefore their CUDA/cuDNN DLL stacks are not loaded into the same Python process.

Both workers can run at the same time on the same NVIDIA GPU. They still share the physical VRAM, so VRAM usage must be monitored.

## Why this is different from the original code

The original script imports PaddleOCR first and later imports PyTorch/Transformers in the same process. PaddleOCR is loaded at lines 173-184 and PyTorch/Transformers are loaded at lines 297-300, then the Whisper model is moved to CUDA at lines 401-405. That is exactly the architecture we are removing.

The original file also contains a syntax error at the final execution-time print (`...2f}s"a`).

This version preserves the functional flow:

1. Select video.
2. Read video information.
3. Extract 16 kHz mono WAV.
4. Run German PaddleOCR on sampled video frames.
5. Run German Whisper ASR.
6. Run OCR and ASR concurrently.
7. Save both result sets as JSON.
8. Print ASR results.

## Install

### 1. Prerequisites

- Windows 10/11 x64
- Python 3.11 x64
- NVIDIA driver compatible with the selected CUDA builds
- FFmpeg available on PATH

### 2. Create environments

Open PowerShell in this directory:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup_windows.ps1
```

### 3. PyTorch CUDA

For the ASR environment, install the CUDA-enabled PyTorch build recommended by the official PyTorch installation selector for your machine.

Example workflow:

```powershell
.\.venv_asr\Scripts\python.exe -m pip uninstall -y torch
# Install the CUDA build selected from the official PyTorch installation page.
```

Do not install PaddlePaddle into `.venv_asr`.
Do not install torch into `.venv_ocr`.

### 4. Run

```powershell
.\.venv_main\Scripts\python.exe main.py
```

## Important

The GPU is shared physically, not duplicated.

If both workers together exceed the RTX 3060's available VRAM, the solution is to reduce model size / precision, reduce OCR workload, or schedule the two GPU workers sequentially. That is a VRAM constraint, not the original CUDA DLL conflict.

## Result files

```text
processing/
  audio.wav
  ocr_results.json
  asr_results.json
```
