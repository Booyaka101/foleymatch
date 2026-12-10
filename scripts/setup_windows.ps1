<#
.SYNOPSIS
    Sets up the FoleyMatch Python virtual environment on Windows 11 with CUDA PyTorch.
.DESCRIPTION
    Creates .venv, installs CUDA-enabled PyTorch (cu128 with cu126 fallback) when an NVIDIA GPU
    is detected, installs torchcodec and FoleyMatch editable dependencies (including the exact
    transformers==5.11.0 pin required by Tencent WeMM-Embedding-Omni), and verifies the GPU stack.
#>
[CmdletBinding()]
param(
    [switch]$CpuOnly,
    [switch]$ForceRecreate
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== FoleyMatch Windows 11 Setup ===" -ForegroundColor Cyan
Write-Host "Repo: $RepoRoot"

# 1. Locate Python 3.11+
$PythonExe = $null
$PythonArgs = @()

if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($ver in @("-3.11", "-3.12")) {
        $null = & py $ver --version 2>$null
        if ($LASTEXITCODE -eq 0) {
            $PythonExe = "py"
            $PythonArgs = @($ver)
            break
        }
    }
}

if (-not $PythonExe -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $verOut = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if ($LASTEXITCODE -eq 0 -and ([version]$verOut -ge [version]"3.11")) {
        $PythonExe = "python"
    }
}

if (-not $PythonExe) {
    Write-Error "Python 3.11 or 3.12 was not found. Install Python 3.11 from https://www.python.org/downloads/ and re-run."
    exit 1
}

$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

if ($ForceRecreate -and (Test-Path $VenvDir)) {
    Write-Host "Removing existing .venv..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $VenvDir
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating virtual environment in .venv..." -ForegroundColor Cyan
    & $PythonExe @PythonArgs -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to create .venv."
        exit 1
    }
}

Write-Host "Upgrading pip, wheel, and setuptools..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip wheel setuptools
if ($LASTEXITCODE -ne 0) { exit 1 }

# 2. Install PyTorch (CUDA by default if NVIDIA GPU detected)
$HasNvidia = (-not $CpuOnly) -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($HasNvidia) {
    Write-Host "NVIDIA GPU detected. Installing CUDA-enabled PyTorch (cu128)..." -ForegroundColor Cyan
    & $VenvPython -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) {
        Write-Host "cu128 index unavailable; falling back to cu126..." -ForegroundColor Yellow
        & $VenvPython -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
        if ($LASTEXITCODE -ne 0) {
            Write-Error "Failed to install CUDA PyTorch."
            exit 1
        }
    }
} else {
    Write-Host "Installing CPU PyTorch..." -ForegroundColor Yellow
    & $VenvPython -m pip install torch torchvision torchaudio
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

# 3. Install torchcodec and FoleyMatch package (editable + dev tools)
Write-Host "Installing FoleyMatch dependencies (transformers==5.11.0, sentence-transformers==5.7.0)..." -ForegroundColor Cyan
& $VenvPython -m pip install torchcodec
& $VenvPython -m pip install -e ".[dev]"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to install FoleyMatch package dependencies."
    exit 1
}

# 4. Verify environment
Write-Host "`nVerifying installation..." -ForegroundColor Cyan
& $VenvPython -c "import torch, transformers, duckdb, usearch, av, soundfile; from foleymatch.config import AppConfig; cfg = AppConfig(); print(f'PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"} | Transformers: {transformers.__version__} | Auto model: {cfg.resolved_model_variant} ({cfg.resolved_model_id})')"
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "`nSetup complete. Double-click launch_foleymatch.bat or run: .\.venv\Scripts\foleymatch.exe serve" -ForegroundColor Green
