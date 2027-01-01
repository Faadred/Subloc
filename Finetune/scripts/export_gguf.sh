#!/usr/bin/env bash
# ==============================================================================
# Subloc-Gemma4-E4B — BF16 GGUF Conversion, Multilingual imatrix & Quantization
# ==============================================================================
# Pipeline:
#   1. Convert Finetune/outputs/sft_merged_bf16
#        -> Finetune/outputs/subloc-gemma4-e4b-bf16.gguf (via convert_hf_to_gguf.py)
#   2. Build balanced multilingual calibration file (AR/EN/JA/KO/TR/JSON)
#        -> Finetune/outputs/imatrix_calib.txt (from train_sft.jsonl)
#   3. Compute importance matrix via llama-imatrix (-ngl 99 --parse-special)
#        -> Finetune/outputs/subloc-gemma4-e4b.imatrix
#   4. Quantize Q4_K_M (~5.5 GB target) and Q6_K (~6.8 GB reference) with
#        --imatrix ... --token-embedding-type q8_0 --output-tensor-type q8_0
#        -> Finetune/models/subloc-gemma4-e4b-Q4_K_M.gguf
#        -> Finetune/models/subloc-gemma4-e4b-Q6_K.gguf
#   5. Print file sizes, SHA-256 checksums, and Subloc loading instructions.
#
# Usage (inside WSL2 Ubuntu, from repository root):
#   bash Finetune/scripts/export_gguf.sh
#   bash Finetune/scripts/export_gguf.sh --merged-dir Finetune/outputs/sft_merged_bf16
#   bash Finetune/scripts/export_gguf.sh --skip-q6k
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MERGED_DIR="${REPO_ROOT}/Finetune/outputs/sft_merged_bf16"
TRAIN_JSONL="${REPO_ROOT}/Finetune/data/processed/train_sft.jsonl"
OUT_DIR="${REPO_ROOT}/Finetune/outputs"
MODELS_DIR="${REPO_ROOT}/Finetune/models"
LLAMA_DIR="${HOME}/tools/llama.cpp"
VENV_DIR="${HOME}/venvs/subloc-ft"
CALIB_SAMPLES=1200
SKIP_Q6K=0

usage() {
    cat <<EOF
Usage: bash Finetune/scripts/export_gguf.sh [OPTIONS]

Options:
  --merged-dir PATH      Merged BF16 safetensors dir (default: Finetune/outputs/sft_merged_bf16)
  --train-jsonl PATH     SFT JSONL for imatrix sampling (default: Finetune/data/processed/train_sft.jsonl)
  --out-dir PATH         Intermediate output dir (default: Finetune/outputs)
  --models-dir PATH      Final quantized GGUF dir (default: Finetune/models)
  --llama-dir PATH       Standalone llama.cpp dir (default: ~/tools/llama.cpp)
  --venv PATH            WSL2 training venv with transformers>=5.0.0 (default: ~/venvs/subloc-ft)
  --calib-samples N      Approx. calibration blocks to sample (default: 1200)
  --skip-q6k             Only quantize Q4_K_M (skip Q6_K reference build)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --merged-dir)
            MERGED_DIR="$2"
            shift 2
            ;;
        --train-jsonl)
            TRAIN_JSONL="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --models-dir)
            MODELS_DIR="$2"
            shift 2
            ;;
        --llama-dir)
            LLAMA_DIR="$2"
            shift 2
            ;;
        --venv)
            VENV_DIR="$2"
            shift 2
            ;;
        --calib-samples)
            CALIB_SAMPLES="$2"
            shift 2
            ;;
        --skip-q6k)
            SKIP_Q6K=1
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

BF16_GGUF="${OUT_DIR}/subloc-gemma4-e4b-bf16.gguf"
CALIB_FILE="${OUT_DIR}/imatrix_calib.txt"
IMATRIX_FILE="${OUT_DIR}/subloc-gemma4-e4b.imatrix"
Q4_GGUF="${MODELS_DIR}/subloc-gemma4-e4b-Q4_K_M.gguf"
Q6_GGUF="${MODELS_DIR}/subloc-gemma4-e4b-Q6_K.gguf"

# Activate venv for convert_hf_to_gguf.py (requires transformers >= 5.0.0).
if [[ -f "${VENV_DIR}/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
fi

echo "==> [1/5] Checking inputs & standalone llama.cpp binaries..."
if [[ ! -f "${MERGED_DIR}/config.json" ]]; then
    echo "ERROR: Missing ${MERGED_DIR}/config.json. Run train_sft.py first." >&2
    exit 1
fi
SAFETENSORS_COUNT="$(find "${MERGED_DIR}" -maxdepth 1 -type f -name '*.safetensors' | wc -l | tr -d ' ')"
if [[ "${SAFETENSORS_COUNT}" -eq 0 ]]; then
    echo "ERROR: No .safetensors files found in ${MERGED_DIR}." >&2
    exit 1
fi
if [[ ! -f "${TRAIN_JSONL}" ]]; then
    echo "ERROR: Missing ${TRAIN_JSONL} (needed to build balanced multilingual imatrix corpus)." >&2
    exit 1
fi

CONVERT_PY="${LLAMA_DIR}/convert_hf_to_gguf.py"
if [[ ! -f "${CONVERT_PY}" ]]; then
    echo "ERROR: Missing ${CONVERT_PY}. Run setup_wsl_train.sh first." >&2
    exit 1
fi

find_llama_bin() {
    local name="$1"
    for candidate in \
        "${LLAMA_DIR}/build/bin/${name}" \
        "${LLAMA_DIR}/build/bin/Release/${name}" \
        "${LLAMA_DIR}/${name}"; do
        if [[ -x "${candidate}" ]]; then
            echo "${candidate}"
            return 0
        fi
    done
    return 1
}

LLAMA_IMATRIX="$(find_llama_bin llama-imatrix || true)"
LLAMA_QUANTIZE="$(find_llama_bin llama-quantize || true)"
if [[ -z "${LLAMA_IMATRIX}" || -z "${LLAMA_QUANTIZE}" ]]; then
    echo "ERROR: llama-imatrix or llama-quantize not found under ${LLAMA_DIR}." >&2
    echo "       Run: bash Finetune/scripts/setup_wsl_train.sh" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}" "${MODELS_DIR}"

echo "==> [2/5] Converting HF BF16 safetensors -> ${BF16_GGUF}"
python3 "${CONVERT_PY}" "${MERGED_DIR}" --outfile "${BF16_GGUF}" --outtype bf16

echo "==> [3/5] Building balanced multilingual imatrix corpus -> ${CALIB_FILE}"
python3 - "${TRAIN_JSONL}" "${CALIB_FILE}" "${CALIB_SAMPLES}" <<'PY'
import json
import random
import re
import sys
from pathlib import Path

train_path = Path(sys.argv[1])
calib_path = Path(sys.argv[2])
target_total = max(50, int(sys.argv[3]))

rng = random.Random(42)
arabic_re = re.compile(r"[\u0600-\u06ff]")
ja_re = re.compile(r"[\u3040-\u30ff]")
ko_re = re.compile(r"[\uac00-\ud7af]")

buckets: dict[str, list[str]] = {
    "ar": [],
    "en": [],
    "ja": [],
    "ko_tr": [],
    "json": [],
}

with train_path.open("r", encoding="utf-8") as fh:
    for raw in fh:
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except ValueError:
            continue

        messages = rec.get("messages") or []
        by_role = {m.get("role"): m.get("content", "") for m in messages if isinstance(m, dict)}
        user_text = by_role.get("user", "")
        asst_text = by_role.get("assistant", "")
        meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
        src_code = str(meta.get("src_code", "")).lower()

        # Full Subloc v3 Gemma 4 non-thinking JSON snippet
        if user_text and asst_text:
            snippet = f"<|turn>user\n{user_text[:1200]}<turn|>\n<|turn>model\n{asst_text}<turn|>"
            buckets["json"].append(snippet)

        # Assistant translated Arabic dialogue lines
        try:
            parsed = json.loads(asst_text)
            for item in parsed.get("lines", []):
                txt = str(item.get("text", "")).strip()
                if txt and arabic_re.search(txt):
                    buckets["ar"].append(txt)
        except (ValueError, AttributeError):
            pass

        # Source subtitle lines from user prompt JSON cues
        for line in user_text.splitlines():
            line = line.strip()
            if not (line.startswith("{") and line.endswith("}")):
                continue
            try:
                cue = json.loads(line)
            except ValueError:
                continue
            txt = str(cue.get("text", "")).strip()
            if not txt:
                continue
            if src_code == "ja" or ja_re.search(txt):
                buckets["ja"].append(txt)
            elif src_code in ("ko", "tr") or ko_re.search(txt):
                buckets["ko_tr"].append(txt)
            elif src_code == "en" or (src_code == "" and re.search(r"[A-Za-z]{3,}", txt)):
                buckets["en"].append(txt)
            elif src_code in ("it", "es", "fr", "de"):
                buckets["ko_tr"].append(txt)

# Target ratios: 40% AR / 25% EN / 15% JA / 10% KO+TR+EU / 10% Subloc v3 JSON
ratios = {
    "ar": 0.40,
    "en": 0.25,
    "ja": 0.15,
    "ko_tr": 0.10,
    "json": 0.10,
}

selected: list[str] = []
counts: dict[str, int] = {}
for name, ratio in ratios.items():
    pool = buckets[name]
    rng.shuffle(pool)
    quota = max(1, int(round(target_total * ratio)))
    chosen = pool[:quota]
    counts[name] = len(chosen)
    selected.extend(chosen)

if not selected:
    raise SystemExit("ERROR: Could not extract any calibration samples from train_sft.jsonl.")

rng.shuffle(selected)
calib_path.write_text("\n\n".join(selected) + "\n", encoding="utf-8")
print(f"    Wrote {len(selected)} blocks -> {calib_path} | breakdown={counts}")
PY

echo "==> [4/5] Computing importance matrix -> ${IMATRIX_FILE}"
"${LLAMA_IMATRIX}" \
    -m "${BF16_GGUF}" \
    -f "${CALIB_FILE}" \
    -o "${IMATRIX_FILE}" \
    -ngl 99 \
    --parse-special \
    --output-frequency 10

echo "==> [5/5] Quantizing GGUF outputs (protecting embeddings & output head at q8_0)..."
echo "    -> Q4_K_M (~5.5 GB target): ${Q4_GGUF}"
"${LLAMA_QUANTIZE}" \
    --imatrix "${IMATRIX_FILE}" \
    --token-embedding-type q8_0 \
    --output-tensor-type q8_0 \
    "${BF16_GGUF}" \
    "${Q4_GGUF}" \
    Q4_K_M

QUANT_FILES=("${Q4_GGUF}")
if [[ "${SKIP_Q6K}" -eq 0 ]]; then
    echo "    -> Q6_K (~6.8 GB reference): ${Q6_GGUF}"
    "${LLAMA_QUANTIZE}" \
        --imatrix "${IMATRIX_FILE}" \
        --token-embedding-type q8_0 \
        --output-tensor-type q8_0 \
        "${BF16_GGUF}" \
        "${Q6_GGUF}" \
        Q6_K
    QUANT_FILES+=("${Q6_GGUF}")
fi

echo ""
echo "=============================================================================="
echo "GGUF Export Complete — Sizes & SHA-256 Checksums"
echo "=============================================================================="
for f in "${BF16_GGUF}" "${IMATRIX_FILE}" "${QUANT_FILES[@]}"; do
    SIZE_H="$(du -h "${f}" | cut -f1)"
    SHA="$(sha256sum "${f}" | awk '{print $1}')"
    printf "  %-58s  %6s  %s\n" "${f}" "${SIZE_H}" "${SHA}"
done

cat <<EOF

How to load your fine-tuned model in Subloc (Windows):
  1. (Recommended) Update Subloc's llama.cpp engine first via:
       Settings -> Translator settings... -> Check for a newer version
     (ensures latest Gemma 4 PLE compatibility).
  2. Open:
       Settings -> Translator settings... -> Choose .gguf...
  3. Pick:
       ${Q4_GGUF}
     (or ${Q6_GGUF} as the near-lossless reference build).
  4. Verify startup and --jinja behavior in:
       <Subloc data dir>/logs/translator-engine.log
==============================================================================
EOF
