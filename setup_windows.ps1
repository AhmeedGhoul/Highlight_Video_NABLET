$ErrorActionPreference = "Stop"

# ============================================================
# CONFIGURATION
# ============================================================

$MainVenv = ".\.venv_main"
$OCRVenv  = ".\.venv_ocr"
$ASRVenv  = ".\.venv_asr"
$LLMVenv  = ".\.venv_llm"

$MainPython = "$MainVenv\Scripts\python.exe"
$OCRPython  = "$OCRVenv\Scripts\python.exe"
$ASRPython  = "$ASRVenv\Scripts\python.exe"
$LLMPython  = "$LLMVenv\Scripts\python.exe"

$PaddleIndex = "https://www.paddlepaddle.org.cn/packages/stable/cu126"
$TorchIndex  = "https://download.pytorch.org/whl/cu126"

$OllamaURL = "http://127.0.0.1:11434"
$OllamaModel = "mistral-small3.2:24b"


# ============================================================
# FIND PYTHON
# ============================================================

if (Get-Command py -ErrorAction SilentlyContinue) {
    $Python = "py"
    Write-Host "[OK] Python Launcher found: py" -ForegroundColor Green
}
elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $Python = "python"
    Write-Host "[OK] Python found: python" -ForegroundColor Green
}
else {
    throw "Python 3.11 x64 was not found. Install Python and add it to PATH."
}


# ============================================================
# VERIFY PYTHON
# ============================================================

$DetectedVersion = & $Python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
$VersionParts = $DetectedVersion.Split(".")

if ($VersionParts[0] -ne "3" -or $VersionParts[1] -ne "11") {
    throw "Python 3.11 is required. Detected Python $DetectedVersion"
}

Write-Host "[OK] Python $DetectedVersion" -ForegroundColor Green


# ============================================================
# 1. MAIN ENVIRONMENT
# ============================================================

Write-Host ""
Write-Host "[1/5] MAIN environment" -ForegroundColor Yellow
Write-Host "------------------------------------------------------------"

if (-not (Test-Path $MainVenv)) {
    & $Python -m venv $MainVenv
}

& $MainPython -m pip install --upgrade pip

if (Test-Path "requirements-main.txt") {
    & $MainPython -m pip install -r requirements-main.txt
}

Write-Host "[OK] Main environment ready." -ForegroundColor Green


# ============================================================
# 2. OCR ENVIRONMENT
# ============================================================

Write-Host ""
Write-Host "[2/5] OCR environment" -ForegroundColor Yellow
Write-Host "------------------------------------------------------------"

if (-not (Test-Path $OCRVenv)) {
    & $Python -m venv $OCRVenv
}

& $OCRPython -m pip install --upgrade pip

Write-Host "Installing PaddlePaddle GPU 3.3.1..." -ForegroundColor DarkCyan

& $OCRPython -m pip install `
    "paddlepaddle-gpu==3.3.1" `
    -i $PaddleIndex

if (Test-Path "requirements-ocr.txt") {
    & $OCRPython -m pip install -r requirements-ocr.txt
}

Write-Host "[OK] OCR environment ready." -ForegroundColor Green


# ============================================================
# 3. ASR ENVIRONMENT
# ============================================================

Write-Host ""
Write-Host "[3/5] ASR environment" -ForegroundColor Yellow
Write-Host "------------------------------------------------------------"

if (-not (Test-Path $ASRVenv)) {
    & $Python -m venv $ASRVenv
}

& $ASRPython -m pip install --upgrade pip

Write-Host "Installing PyTorch 2.7.1 + CUDA 12.6..." -ForegroundColor DarkCyan

& $ASRPython -m pip install `
    "torch==2.7.1" `
    --index-url $TorchIndex

if (Test-Path "requirements-asr.txt") {
    & $ASRPython -m pip install -r requirements-asr.txt
}

Write-Host "[OK] ASR environment ready." -ForegroundColor Green


# ============================================================
# 4. LLM ENVIRONMENT
# ============================================================

Write-Host ""
Write-Host "[4/5] LLM environment" -ForegroundColor Yellow
Write-Host "------------------------------------------------------------"

if (-not (Test-Path $LLMVenv)) {
    & $Python -m venv $LLMVenv
}

& $LLMPython -m pip install --upgrade pip

Write-Host "Installing Ollama Python client..." -ForegroundColor DarkCyan

& $LLMPython -m pip install ollama

Write-Host "[OK] LLM environment ready." -ForegroundColor Green


# ============================================================
# 5. VERIFY GPU + OLLAMA
# ============================================================

Write-Host ""
Write-Host "[5/5] VERIFYING ENVIRONMENTS" -ForegroundColor Yellow
Write-Host "------------------------------------------------------------"


# ------------------------------------------------------------
# Paddle
# ------------------------------------------------------------

Write-Host ""
Write-Host "PaddleOCR / PaddlePaddle" -ForegroundColor Cyan

& $OCRPython -c @"
import paddle

print('Paddle version:', paddle.__version__)
print('CUDA compiled:', paddle.device.is_compiled_with_cuda())
print('Device:', paddle.device.get_device())
"@

if ($LASTEXITCODE -ne 0) {
    throw "PaddlePaddle verification failed."
}


# ------------------------------------------------------------
# PyTorch
# ------------------------------------------------------------

Write-Host ""
Write-Host "Whisper / PyTorch" -ForegroundColor Cyan

& $ASRPython -c @"
import torch

print('Torch version:', torch.__version__)
print('CUDA version:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())

if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
"@

if ($LASTEXITCODE -ne 0) {
    throw "PyTorch verification failed."
}


# ------------------------------------------------------------
# Ollama
# ------------------------------------------------------------

Write-Host ""
Write-Host "Ollama / Mistral" -ForegroundColor Cyan

try {
    $ollamaResponse = Invoke-RestMethod `
        -Uri "$OllamaURL/api/tags" `
        -Method Get `
        -TimeoutSec 5

    $modelFound = $ollamaResponse.models |
        Where-Object { $_.name -eq $OllamaModel }

    if ($null -eq $modelFound) {
        Write-Host "[WARNING] Ollama is running, but $OllamaModel was not found." -ForegroundColor Yellow
        Write-Host "Run: ollama pull $OllamaModel"
    }
    else {
        Write-Host "[OK] Ollama connected." -ForegroundColor Green
        Write-Host "[OK] Model found: $OllamaModel" -ForegroundColor Green
    }
}
catch {
    Write-Host "[WARNING] Could not connect to Ollama at $OllamaURL" -ForegroundColor Yellow
    Write-Host "Make sure Ollama is running."
}


# ============================================================
# COMPLETE
# ============================================================

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host " SETUP COMPLETE" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green

Write-Host ""
Write-Host "Environments:"
Write-Host "  MAIN : .venv_main"
Write-Host "  OCR  : .venv_ocr"
Write-Host "  ASR  : .venv_asr"
Write-Host "  LLM  : .venv_llm"

Write-Host ""
Write-Host "Architecture:"
Write-Host "  MAIN -> orchestration / OpenCV"
Write-Host "  OCR  -> PaddlePaddle GPU"
Write-Host "  ASR  -> PyTorch GPU"
Write-Host "  LLM  -> Ollama HTTP API"
Write-Host ""
Write-Host "Ollama:"
Write-Host "  URL   : $OllamaURL"
Write-Host "  Model : $OllamaModel"

Write-Host ""
Write-Host "Run the application with:"
Write-Host "  .\.venv_main\Scripts\python.exe main.py"

Write-Host ""
Write-Host "IMPORTANT:"
Write-Host "  FFmpeg must be installed separately and available in PATH."

Write-Host ""