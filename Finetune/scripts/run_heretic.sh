#!/usr/bin/env bash
# ==============================================================================
# Subloc-Gemma4-E4B — Pre-SFT Abliteration with p-e-w/heretic
# ==============================================================================
# Runs p-e-w/heretic on google/gemma-4-E4B-it (Apache 2.0) BEFORE LoRA SFT.
#
# Why Heretic BEFORE SFT (not after)?
#   - Refusal-direction abliteration introduces a tiny KL-divergence shift.
#   - Running LoRA SFT *after* Heretic heals that tiny KL drift while teaching
#     Subloc's strict v3 JSON schema and natural MSA Arabic subtitle style,
#     keeping refusal suppression intact for mature/dramatic film dialogue.
#   - Running Heretic *after* SFT risks perturbing tuned JSON & Arabic weights.
#
# Usage (inside WSL2 Ubuntu, from repository root):
#   bash Finetune/scripts/run_heretic.sh
#   bash Finetune/scripts/run_heretic.sh --model google/gemma-4-E4B-it \
#     --out Finetune/models/gemma-4-E4B-it-heretic
#   bash Finetune/scripts/run_heretic.sh -- --batch-size 8
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODEL="google/gemma-4-E4B-it"
OUT_DIR="${REPO_ROOT}/Finetune/models/gemma-4-E4B-it-heretic"
VENV_DIR="${HOME}/venvs/subloc-ft"
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: bash Finetune/scripts/run_heretic.sh [OPTIONS] [-- HERETIC_ARGS...]

Options:
  --model ID_OR_PATH     Base HF model ID or local path (default: ${MODEL})
  --out DIR              Output directory for .safetensors (default: Finetune/models/gemma-4-E4B-it-heretic)
  --venv PATH            WSL2 training venv path (default: ~/venvs/subloc-ft)
  -h, --help             Show this help message

Any arguments after '--' are passed directly to the 'heretic' CLI
(e.g. '-- --reproduce path/to/reproduce.json').
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --out)
            OUT_DIR="$2"
            shift 2
            ;;
        --venv)
            VENV_DIR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            EXTRA_ARGS=("$@")
            break
            ;;
        *)
            echo "ERROR: Unknown option: $1 (use '--' to pass extra flags to heretic)" >&2
            usage >&2
            exit 2
            ;;
    esac
done

echo "==> [1/4] Verifying GPU availability..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. Run this script inside WSL2 Ubuntu with GPU passthrough." >&2
    exit 1
fi
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1 || true)"
if [[ -z "${GPU_INFO}" ]]; then
    echo "ERROR: nvidia-smi did not report any GPU." >&2
    exit 1
fi
echo "    GPU: ${GPU_INFO}"

echo "==> [2/4] Activating training environment & checking heretic..."
if ! command -v heretic >/dev/null 2>&1; then
    if [[ -f "${VENV_DIR}/bin/activate" ]]; then
        # shellcheck disable=SC1091
        source "${VENV_DIR}/bin/activate"
    fi
fi

if ! command -v heretic >/dev/null 2>&1; then
    echo "ERROR: 'heretic' CLI not found." >&2
    echo "       Run: bash Finetune/scripts/setup_wsl_train.sh" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

echo "==> [3/4] Running p-e-w/heretic BEFORE SFT..."
echo "    Base model : ${MODEL}"
echo "    Target out : ${OUT_DIR}"
cat <<EOF

    IMPORTANT (interactive save step):
    When Heretic finishes its optimization trials:
      1. Select the Pareto-best trial (low refusal count + minimal KL divergence).
      2. Choose to save the modified model locally.
      3. Enter this exact directory path:
           ${OUT_DIR}

    Subsequent BF16 LoRA SFT (train_sft.py) will auto-detect that directory
    and heal any tiny KL divergence while keeping refusal suppression intact.

EOF

heretic "${MODEL}" "${EXTRA_ARGS[@]}"

echo "==> [4/4] Verifying saved model artifacts in ${OUT_DIR}..."
SAFETENSORS_COUNT="$(find "${OUT_DIR}" -maxdepth 2 -type f -name '*.safetensors' | wc -l | tr -d ' ')"
if [[ "${SAFETENSORS_COUNT}" -eq 0 ]]; then
    echo "ERROR: No .safetensors files found in ${OUT_DIR}." >&2
    echo "       If you saved Heretic's output elsewhere, move/copy its files into:" >&2
    echo "         ${OUT_DIR}" >&2
    echo "       (required before running train_sft.py without --base-model)." >&2
    exit 1
fi

if [[ ! -f "${OUT_DIR}/config.json" ]]; then
    echo "ERROR: ${OUT_DIR}/config.json is missing; ensure the full HF checkpoint was saved." >&2
    exit 1
fi

echo "OK: Found ${SAFETENSORS_COUNT} .safetensors shard(s) and config.json in ${OUT_DIR}"
echo "    Next step: python Finetune/scripts/train_sft.py --dry-run"
echo "               python Finetune/scripts/train_sft.py"
