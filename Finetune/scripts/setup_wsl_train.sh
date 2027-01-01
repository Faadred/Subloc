#!/usr/bin/env bash
# ==============================================================================
# Subloc-Gemma4-E4B — WSL2 Ubuntu Fine-Tuning Environment Setup
# ==============================================================================
# Idempotent setup script for NVIDIA RTX 4090 (24 GB VRAM, Ada sm_89) on WSL2.
#
# Creates / updates:
#   1. ~/venvs/subloc-ft   — Isolated Python venv (PyTorch CUDA + Unsloth/TRL
#                            + transformers>=5.0.0 + heretic-llm + protobuf)
#   2. ~/tools/llama.cpp   — Standalone full llama.cpp checkout & build with
#                            convert_hf_to_gguf.py, llama-imatrix, llama-quantize
#
# Usage (from repository root inside WSL2 Ubuntu):
#   bash Finetune/scripts/setup_wsl_train.sh
#   bash Finetune/scripts/setup_wsl_train.sh --skip-llama-cpp
#   bash Finetune/scripts/setup_wsl_train.sh --venv ~/venvs/subloc-ft --cuda-arch 89
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REQUIREMENTS_FILE="${REPO_ROOT}/Finetune/requirements.txt"

VENV_DIR="${HOME}/venvs/subloc-ft"
LLAMA_DIR="${HOME}/tools/llama.cpp"
CUDA_ARCH="89"
PYTORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
SKIP_LLAMA_CPP=0
SKIP_HERETIC=0
CPU_LLAMA_CPP=0

usage() {
    cat <<EOF
Usage: bash Finetune/scripts/setup_wsl_train.sh [OPTIONS]

Options:
  --venv PATH            Venv directory (default: ~/venvs/subloc-ft)
  --llama-dir PATH       Standalone llama.cpp path (default: ~/tools/llama.cpp)
  --cuda-arch ARCH       CMake CUDA architecture (default: 89 for RTX 4090)
  --torch-index URL      PyTorch wheel index URL (default: ${PYTORCH_INDEX_URL})
  --skip-heretic         Skip installing p-e-w/heretic
  --skip-llama-cpp       Skip cloning/building standalone llama.cpp
  --cpu-llama-cpp        Build llama.cpp without CUDA (-DGGML_CUDA=OFF)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv)
            VENV_DIR="$2"
            shift 2
            ;;
        --llama-dir)
            LLAMA_DIR="$2"
            shift 2
            ;;
        --cuda-arch)
            CUDA_ARCH="$2"
            shift 2
            ;;
        --torch-index)
            PYTORCH_INDEX_URL="$2"
            shift 2
            ;;
        --skip-heretic)
            SKIP_HERETIC=1
            shift
            ;;
        --skip-llama-cpp)
            SKIP_LLAMA_CPP=1
            shift
            ;;
        --cpu-llama-cpp)
            CPU_LLAMA_CPP=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

echo "==> [1/6] Checking WSL2 host & GPU environment..."
if [[ "$(uname -s)" != "Linux" ]]; then
    echo "ERROR: This script must be run inside WSL2 Ubuntu (Linux)." >&2
    exit 1
fi

if ! grep -qiE "microsoft|wsl" /proc/version 2>/dev/null; then
    echo "WARNING: /proc/version does not look like WSL2; continuing on standard Linux."
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. Update your Windows host NVIDIA driver (570+/580+)" >&2
    echo "       and confirm WSL2 GPU passthrough is enabled." >&2
    exit 1
fi

GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1 || true)"
if [[ -z "${GPU_INFO}" ]]; then
    echo "ERROR: nvidia-smi returned no GPU. Check Windows host NVIDIA driver." >&2
    exit 1
fi
echo "    Detected GPU: ${GPU_INFO}"
if ! echo "${GPU_INFO}" | grep -qi "4090"; then
    echo "WARNING: Expected RTX 4090 (sm_${CUDA_ARCH}); verify --cuda-arch matches your GPU."
fi

# Check for mistakenly installed Linux NVIDIA display drivers or system CUDA Toolkit in WSL2.
if dpkg -l 2>/dev/null | grep -qE '^ii\s+nvidia-driver-'; then
    echo "WARNING: Linux package nvidia-driver-* is installed inside WSL2!" >&2
    echo "         WSL2 uses the Windows host driver; Linux display drivers break libcuda.so." >&2
fi
if command -v nvcc >/dev/null 2>&1 || [[ -d /usr/local/cuda ]]; then
    NVCC_VER="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -n 1 || echo 'present')"
    echo "WARNING: CUDA Toolkit (${NVCC_VER}) detected inside WSL2."
    echo "         Note: PyTorch/Unsloth do NOT need a system CUDA Toolkit in WSL2"
    echo "         (PyTorch bundles its own CUDA wheels and uses the Windows host driver)."
    echo "         If you intentionally installed cuda-toolkit *without* Linux display drivers"
    echo "         solely to compile llama.cpp with -DGGML_CUDA=ON, that is fine."
fi

echo "==> [2/6] Selecting Python 3.12 (or 3.11) and creating venv: ${VENV_DIR}"
PYTHON_BIN=""
for candidate in python3.12 python3.11; do
    if command -v "${candidate}" >/dev/null 2>&1; then
        PYTHON_BIN="${candidate}"
        break
    fi
done
if [[ -z "${PYTHON_BIN}" ]]; then
    echo "ERROR: Neither python3.12 nor python3.11 was found." >&2
    echo "       Install via: sudo apt update && sudo apt install -y python3.12 python3.12-venv" >&2
    exit 1
fi
echo "    Using Python: $("${PYTHON_BIN}" --version)"

if [[ ! -f "${REQUIREMENTS_FILE}" ]]; then
    echo "ERROR: Missing requirements file: ${REQUIREMENTS_FILE}" >&2
    exit 1
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    mkdir -p "$(dirname "${VENV_DIR}")"
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel

echo "==> [3/6] Installing PyTorch CUDA wheels first (so torch pins its own Triton ABI)..."
pip install torch torchvision torchaudio --index-url "${PYTORCH_INDEX_URL}"

# Pin torch's bundled triton version so subsequent pip installs NEVER upgrade triton independently.
TRITON_CONSTRAINT="$(mktemp)"
trap 'rm -f "${TRITON_CONSTRAINT}"' EXIT
python - <<'PY' > "${TRITON_CONSTRAINT}"
import importlib.metadata as md
for pkg in ("triton", "torch"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY
echo "    Pinned constraints to prevent Triton/PyTorch drift:"
sed 's/^/      /' "${TRITON_CONSTRAINT}"

echo "==> [4/6] Installing Finetune/requirements.txt (respecting pinned triton/torch)..."
pip install -c "${TRITON_CONSTRAINT}" -r "${REQUIREMENTS_FILE}"

if [[ "${SKIP_HERETIC}" -eq 0 ]]; then
    echo "==> Installing p-e-w/heretic + protobuf (for pre-SFT refusal suppression)..."
    pip install -c "${TRITON_CONSTRAINT}" "git+https://github.com/p-e-w/heretic" protobuf
else
    echo "==> Skipping p-e-w/heretic installation (--skip-heretic)."
fi

if [[ "${SKIP_LLAMA_CPP}" -eq 0 ]]; then
    echo "==> [5/6] Cloning & building standalone llama.cpp at ${LLAMA_DIR}..."
    for tool in git cmake; do
        if ! command -v "${tool}" >/dev/null 2>&1; then
            echo "ERROR: '${tool}' is required to build llama.cpp." >&2
            echo "       Install via: sudo apt update && sudo apt install -y git cmake build-essential" >&2
            exit 1
        fi
    done

    mkdir -p "$(dirname "${LLAMA_DIR}")"
    if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
        git clone https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
    else
        echo "    Existing repo found; updating with git pull --ff-only..."
        git -C "${LLAMA_DIR}" pull --ff-only
    fi

    CMAKE_FLAGS=(-DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON)
    if [[ "${CPU_LLAMA_CPP}" -eq 1 ]]; then
        CMAKE_FLAGS+=(-DGGML_CUDA=OFF)
    elif command -v nvcc >/dev/null 2>&1; then
        CMAKE_FLAGS+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}")
    else
        echo "WARNING: nvcc not found inside WSL2; cannot enable -DGGML_CUDA=ON." >&2
        echo "         Re-run with --cpu-llama-cpp for CPU build, OR install a toolkit" >&2
        echo "         WITHOUT Linux display drivers (e.g. cuda-toolkit-12-8) and re-run." >&2
        echo "         Skipping llama.cpp binary build for now."
        SKIP_LLAMA_CPP=1
    fi

    if [[ "${SKIP_LLAMA_CPP}" -eq 0 ]]; then
        cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" "${CMAKE_FLAGS[@]}"
        cmake --build "${LLAMA_DIR}/build" --config Release --target llama-imatrix llama-quantize -j "$(nproc)"
    fi
else
    echo "==> [5/6] Skipping standalone llama.cpp setup (--skip-llama-cpp)."
fi

echo "==> [6/6] Verifying installed Python stack..."
python - <<'PY'
import torch
print(f"    torch        : {torch.__version__} (cuda available={torch.cuda.is_available()})")
if torch.cuda.is_available():
    print(f"    cuda device  : {torch.cuda.get_device_name(0)}")
for mod in ("transformers", "trl", "peft", "unsloth", "yaml", "datasets", "heretic"):
    try:
        m = __import__(mod)
        print(f"    {mod:<12} : {getattr(m, '__version__', 'installed')}")
    except Exception as exc:
        print(f"    {mod:<12} : MISSING ({exc})")
PY

cat <<EOF

==============================================================================
Setup complete!

IMPORTANT — Windows .wslconfig reminder (prevents C++/CUDA compiler OOMs):
  Create/edit C:\\Users\\<YourWindowsUser>\\.wslconfig with:

    [wsl2]
    memory=48GB
    swap=16GB

  Then restart WSL2 from Windows PowerShell:  wsl --shutdown

Environment variable reminder if compiling extensions from source:
  export TORCH_CUDA_ARCH_LIST="8.9"

Next steps (inside WSL2, from repo root):
  1. source "${VENV_DIR}/bin/activate"
  2. (Optional, recommended BEFORE SFT) Refusal suppression with Heretic:
       bash Finetune/scripts/run_heretic.sh
  3. Dry-run config sanity check:
       python Finetune/scripts/train_sft.py --dry-run
  4. Train BF16 LoRA SFT & merge:
       python Finetune/scripts/train_sft.py
  5. Convert to BF16 GGUF, compute multilingual imatrix, quantize Q4_K_M & Q6_K:
       bash Finetune/scripts/export_gguf.sh
==============================================================================
EOF
