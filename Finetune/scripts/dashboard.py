"""Read-only local web dashboard for monitoring Subloc's live RTX 4090 distillation run.

Strictly read-only on all data/log files: never locks, modifies, or writes any dataset or log file,
and gracefully tolerates partially-written trailing JSONL lines while `distill_local.py` appends.

Usage (from the repository root, using Subloc's existing `.venv`):
    .venv\\Scripts\\python Finetune\\scripts\\dashboard.py
    .venv\\Scripts\\python Finetune\\scripts\\dashboard.py --port 8765 --open
    .venv\\Scripts\\python Finetune\\scripts\\dashboard.py --no-open
"""

from __future__ import annotations

import argparse
import http.server
import json
import math
import re
import sys
import threading
import time
import webbrowser
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# Allow running directly as `python Finetune/scripts/dashboard.py ...` without PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from subloc.proc import run as proc_run  # noqa: E402

DEFAULT_SOURCES_PATH = _REPO_ROOT / "Finetune" / "data" / "raw" / "pilot_sources.jsonl"
DEFAULT_TRAIN_PATH = _REPO_ROOT / "Finetune" / "data" / "processed" / "train_sft.jsonl"
DEFAULT_REJECTED_PATH = _REPO_ROOT / "Finetune" / "data" / "processed" / "rejected.jsonl"
DEFAULT_LOG_PATH = _REPO_ROOT / "Finetune" / "outputs" / "distill.log"
DEFAULT_STATS_PATH = _REPO_ROOT / "Finetune" / "outputs" / "distill_stats.json"
DEFAULT_OUTPUTS_DIR = _REPO_ROOT / "Finetune" / "outputs"
DEFAULT_PHASE2_STATUS_PATH = DEFAULT_OUTPUTS_DIR / "phase2_status.json"
DEFAULT_EVAL_REPORT_PATH = DEFAULT_OUTPUTS_DIR / "pilot_eval_report.md"

_PHASE2_STAGES: tuple[tuple[str, str, str, str], ...] = (
    ("setup", "إعداد WSL2 وllama.cpp", "setup_wsl.log", "بناء بيئة التدريب وllama.cpp"),
    ("heretic", "إزالة الرفض (Heretic)", "heretic.log", "p-e-w/heretic على Gemma 4 E4B"),
    ("sft", "تدريب BF16 LoRA SFT", "train_sft.log", "Unsloth + TRL مع Masking"),
    ("export", "تحويل GGUF + imatrix", "export_gguf.log", "تكميم Q4_K_M و Q6_K"),
    ("eval", "التقييم المقارن (Subloc)", "eval.log", "اختبار حيّ مقابل النموذج الأساسي"),
)
_PHASE2_STAGE_IDS = tuple(s[0] for s in _PHASE2_STAGES)
_PHASE2_STAGE_LOG_NAMES = {s[0]: s[2] for s in _PHASE2_STAGES}
_MAX_PHASE2_LOG_LINES = 35
_MAX_LOSS_POINTS = 200
_MAX_EVAL_REPORT_LINES = 40
_TRAIN_LOG_HEAD_BYTES = 16384
_TRAIN_LOG_TAIL_BYTES = 524288
_PHASE2_WARN_IDLE_SEC = 300.0
_PHASE2_STALL_IDLE_SEC = 900.0
_PHASE2_GPU_TEMP_WARN_C = 85.0

_HF_DICT_RE = re.compile(r"\{[^{}]*(?:'(?:eval_)?loss'|\"(?:eval_)?loss\")[^{}]*\}")
_HF_KV_RE = re.compile(
    r"""['"](?P<key>[a-zA-Z0-9_]+)['"]\s*:\s*(?:np\.float\d+\()?(?P<val>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|NaN|NAN|inf|Inf|INF|[-+]inf|['"](?:nan|NaN|NAN|inf|Inf)['"])\)?"""
)
_TQDM_RE = re.compile(
    r"(?P<step>\d+)\s*/\s*(?P<total>\d+)\s*\[(?P<elapsed>[\d:?]+)\s*<\s*(?P<eta>[\d:?]+)(?:,\s*[^\]]+)?\]"
)
_MASKING_BANNER_RE = re.compile(r"MANDATORY LABEL MASKING SANITY CHECK", re.IGNORECASE)
_MASKING_FAIL_PATTERNS = (
    "zero tokens masked",
    "zero tokens unmasked",
    "prompt masking is broken",
    "assistant target is completely masked",
    "leaked into unmasked labels",
    "do not contain expected json",
    "forbidden thinking marker",
    "masking sanity check failed",
    "missing 'input_ids' or 'labels'",
)
_OOM_PATTERNS = (
    "cuda out of memory",
    "torch.outofmemoryerror",
    "outofmemoryerror",
    "cuda error: out of memory",
    "out of memory",
)
_NAN_TEXT_PATTERNS = (
    "nan loss",
    "loss is nan",
    "loss: nan",
    "loss=nan",
    "loss became nan",
)
_PHASE2_ALERT_PATTERNS = (
    ("out of memory", "تم رصد نفاد ذاكرة (CUDA OOM) في سجل المرحلة النشطة."),
    ("outofmemoryerror", "تم رصد نفاد ذاكرة (OOM) في سجل المرحلة النشطة."),
    ("nan loss", "تم رصد NaN في قيمة الخسارة (loss)."),
    ("loss is nan", "تم رصد NaN في قيمة الخسارة (loss)."),
    ("traceback (most recent call last)", "تم رصد خطأ برمجي (Traceback) في سجل المرحلة النشطة."),
)
_GGUF_QUANT_RE = re.compile(r"(Q[2-8]_[A-Z0-9_]+|BF16|F16|F32|IQ[1-4]_[A-Z0-9_]+)", re.IGNORECASE)

_PROGRESS_RE = re.compile(
    r"\[(?P<done>\d+)/(?P<total>\d+)\]\s+"
    r"valid=(?P<valid>\d+)\s+\((?P<pct>[\d.]+)%\)\s+"
    r"rejected=(?P<rejected>\d+)\s+"
    r"speed=(?P<speed>[\d.]+)\s+batch/min\s+"
    r"ETA=(?P<eta>[\d.]+)\s+min"
)
_LOG_SPLIT_RE = re.compile(r"\r\n|\r|\n")
_ALERT_PATTERNS = (
    ("out of memory", "تم رصد نقص في الذاكرة (out of memory) في السجل."),
    ("cuda error", "تم رصد خطأ CUDA في السجل."),
    ("traceback (most recent call last)", "تم رصد خطأ برمجي (Traceback) في السجل."),
)
_PREFIX_CHECK_BYTES = 256
_LOG_TAIL_BYTES = 32768
_MAX_SAMPLES = 8
_MAX_REJECTED_PREVIEW = 3
_MAX_LOG_LINES = 30
_GROWTH_HISTORY_SIZE = 40

# Bilingual short labels for validator rejection codes (covers real schema_validator codes + common aliases).
ISSUE_LABELS_AR: dict[str, str] = {
    "duplicate_id": "معرّف مكرر",
    "missing_id": "سطر مفقود",
    "extra_id": "معرّف إضافي",
    "order_mismatch": "اختلاف الترتيب",
    "wrong_order": "اختلاف الترتيب",
    "unanchored_src": "عدم تطابق نص المصدر",
    "src_mismatch": "عدم تطابق نص المصدر",
    "empty_src_echo": "غياب مرجع المصدر",
    "empty_translation": "ترجمة فارغة",
    "persian_letter_leak": "أحرف فارسية/أردية",
    "persian_char": "أحرف فارسية/أردية",
    "latin_word_leak": "كلمات لاتينية متسرّبة",
    "latin_leak": "كلمات لاتينية متسرّبة",
    "suspicious_truncation": "اختصار أو بتر مريب",
    "truncation": "اختصار أو بتر مريب",
    "suspicious_expansion": "إطالة مبالغ فيها",
    "malformed_json": "تنسيق JSON غير صالح",
    "invalid_json": "تنسيق JSON غير صالح",
    "thinking_block_leak": "تسرّب وسم تفكير داخلي",
    "missing_to": "غياب المخاطَب",
    "self_addressed_to": "مخاطبة المتكلم لنفسه",
    "given_to_mismatch": "تغيير المخاطَب المحدد",
    "stale_max_chars_field": "حقل قديم غير مدعوم",
    "duplicate_input_ids": "تكرار معرّفات الإدخال",
    "no_input_cues": "لا توجد أسطر إدخال",
    "invalid_record_structure": "بنية سجل غير صالحة",
}

LANG_NAMES_AR: dict[str, str] = {
    "en": "الإنجليزية",
    "ja": "اليابانية",
    "ko": "الكورية",
    "fr": "الفرنسية",
    "es": "الإسبانية",
    "de": "الألمانية",
    "it": "الإيطالية",
    "tr": "التركية",
    "ar": "العربية",
    "zh": "الصينية",
    "ru": "الروسية",
    "pt": "البرتغالية",
}


@dataclass
class _SourceCacheEntry:
    mtime_ns: int
    size: int
    total_batches: int
    lang_counts: dict[str, int]
    pair_counts: dict[str, int]


@dataclass
class _TrainCacheEntry:
    offset: int = 0
    prefix_sig: bytes = b""
    mtime_ns: int = 0
    size: int = 0
    valid_batches: int = 0
    total_cues: int = 0
    asr_batches: int = 0
    pair_counts: Counter[str] = field(default_factory=Counter)
    src_lang_counts: Counter[str] = field(default_factory=Counter)
    teacher: str = ""
    latest_batch: dict[str, Any] | None = None
    sample_pairs: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _RejectedCacheEntry:
    offset: int = 0
    prefix_sig: bytes = b""
    mtime_ns: int = 0
    size: int = 0
    rejected_batches: int = 0
    issue_counts: Counter[str] = field(default_factory=Counter)
    pair_counts: Counter[str] = field(default_factory=Counter)
    src_lang_counts: Counter[str] = field(default_factory=Counter)
    latest_rejected: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=_MAX_REJECTED_PREVIEW))


_cache_lock = threading.Lock()
_source_cache: dict[str, _SourceCacheEntry] = {}
_train_cache: dict[str, _TrainCacheEntry] = {}
_rejected_cache: dict[str, _RejectedCacheEntry] = {}
_growth_history: dict[str, deque[tuple[float, int]]] = {}


def clear_caches() -> None:
    """Clear in-memory read caches (useful for tests or forcing a full rescan)."""
    with _cache_lock:
        _source_cache.clear()
        _train_cache.clear()
        _rejected_cache.clear()
        _growth_history.clear()


def _read_prefix(path: Path) -> bytes:
    with path.open("rb") as fh:
        return fh.read(_PREFIX_CHECK_BYTES)


def _pair_key(src_code: str, tgt_code: str) -> str:
    return f"{src_code}-{tgt_code}"


def _extract_issue_codes(meta: dict[str, Any]) -> list[str]:
    codes: list[str] = []
    raw_codes = meta.get("issue_codes")
    if isinstance(raw_codes, list):
        for code in raw_codes:
            if isinstance(code, str) and code.strip():
                codes.append(code.strip())
    raw_issues = meta.get("issues")
    if not codes and isinstance(raw_issues, list):
        for item in raw_issues:
            if isinstance(item, dict) and isinstance(item.get("code"), str) and item["code"].strip():
                codes.append(item["code"].strip())
    # Deduplicate per batch while preserving order.
    return list(dict.fromkeys(codes))


def _extract_issue_reasons(meta: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    raw_issues = meta.get("issues")
    if isinstance(raw_issues, list):
        for item in raw_issues:
            if isinstance(item, dict):
                msg = item.get("message")
                if isinstance(msg, str) and msg.strip():
                    reasons.append(msg.strip())
            elif isinstance(item, str) and item.strip():
                reasons.append(item.strip())
    return reasons[:5]


def _parse_assistant_lines(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract translated cue dicts from a ChatML `messages` record."""
    messages = record.get("messages")
    if not isinstance(messages, list):
        return []
    assistant_text = ""
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "assistant" and isinstance(msg.get("content"), str):
            assistant_text = msg["content"]
            break
    if not assistant_text:
        return []
    try:
        payload = json.loads(assistant_text)
    except ValueError:
        return []
    lines = payload.get("lines") if isinstance(payload, dict) else None
    if not isinstance(lines, list):
        return []
    return [item for item in lines if isinstance(item, dict)]


def _load_source_summary(path: Path) -> dict[str, Any]:
    """Read and cache total batch count and language distribution from `pilot_sources.jsonl`."""
    try:
        st = path.stat()
    except OSError:
        return {"exists": False, "total_batches": 0, "lang_counts": {}, "pair_counts": {}}

    key = str(path.resolve())
    with _cache_lock:
        cached = _source_cache.get(key)
        if cached is not None and cached.mtime_ns == st.st_mtime_ns and cached.size == st.st_size:
            return {
                "exists": True,
                "total_batches": cached.total_batches,
                "lang_counts": dict(cached.lang_counts),
                "pair_counts": dict(cached.pair_counts),
            }

    total = 0
    lang_counts: Counter[str] = Counter()
    pair_counts: Counter[str] = Counter()
    try:
        with path.open("rb") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                total += 1
                src_code = str(obj.get("src_code") or "unknown").strip().lower()
                tgt_code = str(obj.get("tgt_code") or "ar").strip().lower()
                lang_counts[src_code] += 1
                pair_counts[_pair_key(src_code, tgt_code)] += 1
    except OSError:
        return {"exists": False, "total_batches": 0, "lang_counts": {}, "pair_counts": {}}

    entry = _SourceCacheEntry(
        mtime_ns=st.st_mtime_ns,
        size=st.st_size,
        total_batches=total,
        lang_counts=dict(lang_counts),
        pair_counts=dict(pair_counts),
    )
    with _cache_lock:
        _source_cache[key] = entry
    return {
        "exists": True,
        "total_batches": total,
        "lang_counts": dict(lang_counts),
        "pair_counts": dict(pair_counts),
    }


def _scan_jsonl_incremental(
    path: Path,
    offset: int,
    prefix_sig: bytes,
    size: int,
) -> tuple[bool, int, bytes, list[dict[str, Any]], int]:
    """Read complete JSONL records added since `offset` without locking or failing on partial tail lines.

    Returns `(reset_needed, new_offset, new_prefix_sig, parsed_records, skipped_partial_count)`.
    """
    current_prefix = _read_prefix(path)
    can_resume = offset > 0 and size >= offset and current_prefix == prefix_sig
    start_offset = offset if can_resume else 0

    records: list[dict[str, Any]] = []
    skipped_partial = 0
    new_offset = start_offset

    with path.open("rb") as fh:
        fh.seek(start_offset)
        while True:
            line_start = fh.tell()
            raw_line = fh.readline()
            if not raw_line:
                break
            ends_with_nl = raw_line.endswith(b"\n")
            stripped = raw_line.strip()
            if not stripped:
                if ends_with_nl:
                    new_offset = fh.tell()
                continue
            try:
                obj = json.loads(stripped.decode("utf-8", errors="replace"))
            except ValueError:
                # Trailing incomplete JSONL line written mid-poll: stop advancing offset so next poll retries it.
                skipped_partial += 1
                if not ends_with_nl:
                    new_offset = line_start
                    break
                # Rare corrupt complete line: skip it but keep scanning remaining lines.
                new_offset = fh.tell()
                continue
            if isinstance(obj, dict):
                records.append(obj)
            if ends_with_nl:
                new_offset = fh.tell()
            else:
                # Complete JSON object without trailing newline yet; keep offset at line_start until newline lands
                # only if it could still be growing, otherwise we already parsed it cleanly so don't double-count.
                # Re-reading at line_start next time guarantees we won't miss appended bytes on a split line.
                # To avoid double-counting valid lines without a trailing newline, advance offset to EOF.
                new_offset = fh.tell()

    return (not can_resume), new_offset, current_prefix, records, skipped_partial


def _load_train_summary(path: Path) -> dict[str, Any]:
    """Incrementally scan `train_sft.jsonl` read-only for counts, languages, and sample translations."""
    try:
        st = path.stat()
    except OSError:
        return {
            "exists": False,
            "valid_batches": 0,
            "total_cues": 0,
            "asr_batches": 0,
            "pair_counts": {},
            "src_lang_counts": {},
            "teacher": "",
            "latest_batch": None,
            "sample_pairs": [],
            "mtime": None,
            "skipped_partial_lines": 0,
        }

    key = str(path.resolve())
    with _cache_lock:
        cached = _train_cache.get(key)
        if cached is not None and cached.mtime_ns == st.st_mtime_ns and cached.size == st.st_size:
            return {
                "exists": True,
                "valid_batches": cached.valid_batches,
                "total_cues": cached.total_cues,
                "asr_batches": cached.asr_batches,
                "pair_counts": dict(cached.pair_counts),
                "src_lang_counts": dict(cached.src_lang_counts),
                "teacher": cached.teacher,
                "latest_batch": dict(cached.latest_batch) if cached.latest_batch else None,
                "sample_pairs": list(cached.sample_pairs),
                "mtime": st.st_mtime,
                "skipped_partial_lines": 0,
            }
        prev_offset = cached.offset if cached else 0
        prev_sig = cached.prefix_sig if cached else b""

    try:
        reset_needed, new_offset, new_sig, records, skipped_partial = _scan_jsonl_incremental(
            path, prev_offset, prev_sig, st.st_size
        )
    except OSError:
        return {
            "exists": False,
            "valid_batches": 0,
            "total_cues": 0,
            "asr_batches": 0,
            "pair_counts": {},
            "src_lang_counts": {},
            "teacher": "",
            "latest_batch": None,
            "sample_pairs": [],
            "mtime": None,
            "skipped_partial_lines": 0,
        }

    with _cache_lock:
        entry = _TrainCacheEntry() if (reset_needed or key not in _train_cache) else _train_cache[key]
        for obj in records:
            entry.valid_batches += 1
            raw_meta = obj.get("meta")
            meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
            src_code = str(meta.get("src_code") or "unknown").strip().lower()
            tgt_code = str(meta.get("tgt_code") or "ar").strip().lower()
            pair = _pair_key(src_code, tgt_code)
            entry.pair_counts[pair] += 1
            entry.src_lang_counts[src_code] += 1
            if meta.get("has_asr"):
                entry.asr_batches += 1
            teacher = meta.get("teacher")
            if isinstance(teacher, str) and teacher.strip():
                entry.teacher = teacher.strip()

            lines = _parse_assistant_lines(obj)
            entry.total_cues += len(lines)
            batch_id = str(meta.get("batch_id") or f"batch-{entry.valid_batches}")
            entry.latest_batch = {
                "batch_id": batch_id,
                "src_code": src_code,
                "tgt_code": tgt_code,
                "has_asr": bool(meta.get("has_asr")),
                "attempts": meta.get("attempts"),
                "cue_count": len(lines),
            }
            if lines:
                samples: list[dict[str, Any]] = []
                for line_item in lines[:_MAX_SAMPLES]:
                    src_text = str(line_item.get("src") or "").strip()
                    ar_text = str(line_item.get("text") or "").strip()
                    if not src_text and not ar_text:
                        continue
                    samples.append(
                        {
                            "id": line_item.get("id"),
                            "src": src_text,
                            "ar": ar_text,
                            "src_code": src_code,
                            "tgt_code": tgt_code,
                            "batch_id": batch_id,
                        }
                    )
                if samples:
                    entry.sample_pairs = samples

        entry.offset = new_offset
        entry.prefix_sig = new_sig
        entry.mtime_ns = st.st_mtime_ns
        entry.size = st.st_size
        _train_cache[key] = entry
        result = {
            "exists": True,
            "valid_batches": entry.valid_batches,
            "total_cues": entry.total_cues,
            "asr_batches": entry.asr_batches,
            "pair_counts": dict(entry.pair_counts),
            "src_lang_counts": dict(entry.src_lang_counts),
            "teacher": entry.teacher,
            "latest_batch": dict(entry.latest_batch) if entry.latest_batch else None,
            "sample_pairs": list(entry.sample_pairs),
            "mtime": st.st_mtime,
            "skipped_partial_lines": skipped_partial,
        }
    return result


def _load_rejected_summary(path: Path) -> dict[str, Any]:
    """Incrementally scan `rejected.jsonl` read-only for rejection counts, issue codes, and latest items."""
    try:
        st = path.stat()
    except OSError:
        return {
            "exists": False,
            "rejected_batches": 0,
            "issue_counts": {},
            "pair_counts": {},
            "src_lang_counts": {},
            "latest_rejected": [],
            "mtime": None,
            "skipped_partial_lines": 0,
        }

    key = str(path.resolve())
    with _cache_lock:
        cached = _rejected_cache.get(key)
        if cached is not None and cached.mtime_ns == st.st_mtime_ns and cached.size == st.st_size:
            return {
                "exists": True,
                "rejected_batches": cached.rejected_batches,
                "issue_counts": dict(cached.issue_counts),
                "pair_counts": dict(cached.pair_counts),
                "src_lang_counts": dict(cached.src_lang_counts),
                "latest_rejected": list(reversed(cached.latest_rejected)),
                "mtime": st.st_mtime,
                "skipped_partial_lines": 0,
            }
        prev_offset = cached.offset if cached else 0
        prev_sig = cached.prefix_sig if cached else b""

    try:
        reset_needed, new_offset, new_sig, records, skipped_partial = _scan_jsonl_incremental(
            path, prev_offset, prev_sig, st.st_size
        )
    except OSError:
        return {
            "exists": False,
            "rejected_batches": 0,
            "issue_counts": {},
            "pair_counts": {},
            "src_lang_counts": {},
            "latest_rejected": [],
            "mtime": None,
            "skipped_partial_lines": 0,
        }

    with _cache_lock:
        entry = _RejectedCacheEntry() if (reset_needed or key not in _rejected_cache) else _rejected_cache[key]
        for obj in records:
            entry.rejected_batches += 1
            raw_meta = obj.get("meta")
            meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
            src_code = str(meta.get("src_code") or "unknown").strip().lower()
            tgt_code = str(meta.get("tgt_code") or "ar").strip().lower()
            entry.pair_counts[_pair_key(src_code, tgt_code)] += 1
            entry.src_lang_counts[src_code] += 1

            issue_codes = _extract_issue_codes(meta)
            for code in issue_codes:
                entry.issue_counts[code] += 1
            reasons = _extract_issue_reasons(meta)
            entry.latest_rejected.append(
                {
                    "batch_id": str(meta.get("batch_id") or f"rejected-{entry.rejected_batches}"),
                    "src_code": src_code,
                    "tgt_code": tgt_code,
                    "issue_codes": issue_codes,
                    "reasons": reasons,
                    "attempts": meta.get("attempts"),
                }
            )

        entry.offset = new_offset
        entry.prefix_sig = new_sig
        entry.mtime_ns = st.st_mtime_ns
        entry.size = st.st_size
        _rejected_cache[key] = entry
        result = {
            "exists": True,
            "rejected_batches": entry.rejected_batches,
            "issue_counts": dict(entry.issue_counts),
            "pair_counts": dict(entry.pair_counts),
            "src_lang_counts": dict(entry.src_lang_counts),
            "latest_rejected": list(reversed(entry.latest_rejected)),
            "mtime": st.st_mtime,
            "skipped_partial_lines": skipped_partial,
        }
    return result


def _decode_log_tail(path: Path, size: int, *, tail_bytes: int = _LOG_TAIL_BYTES) -> str:
    """Decode the tail of a log file, supporting UTF-8 and PowerShell UTF-16LE/BE output."""
    with path.open("rb") as fh:
        head = fh.read(min(4096, size))
        if head.startswith(b"\xff\xfe"):
            encoding = "utf-16-le"
            bom_len = 2
        elif head.startswith(b"\xfe\xff"):
            encoding = "utf-16-be"
            bom_len = 2
        elif b"\x00" in head:
            # Heuristic for BOM-less UTF-16: check whether odd or even indices carry most NUL bytes.
            odd_nuls = sum(1 for i in range(1, len(head), 2) if head[i] == 0)
            even_nuls = sum(1 for i in range(0, len(head), 2) if head[i] == 0)
            encoding = "utf-16-le" if odd_nuls >= even_nuls else "utf-16-be"
            bom_len = 0
        else:
            encoding = "utf-8"
            bom_len = 0

        if size > tail_bytes:
            seek_pos = max(bom_len, size - tail_bytes)
            if encoding.startswith("utf-16") and (seek_pos - bom_len) % 2 != 0:
                # Align to 2-byte UTF-16 code unit boundary.
                seek_pos += 1
            fh.seek(seek_pos)
            raw = fh.read()
        else:
            fh.seek(bom_len)
            raw = fh.read()

    if encoding == "utf-8":
        return raw.decode("utf-8-sig", errors="replace")
    return raw.decode(encoding, errors="replace").lstrip("\ufeff").replace("\x00", "")


def _decode_log_head(path: Path, size: int, *, head_bytes: int = _TRAIN_LOG_HEAD_BYTES) -> str:
    """Decode the beginning of a log file read-only (for headers like masking sanity checks)."""
    with path.open("rb") as fh:
        raw = fh.read(min(head_bytes, size))
    if raw.startswith(b"\xff\xfe"):
        return raw[2:].decode("utf-16-le", errors="replace").replace("\x00", "")
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace").replace("\x00", "")
    if b"\x00" in raw[:4096]:
        sample = raw[:4096]
        odd_nuls = sum(1 for i in range(1, len(sample), 2) if sample[i] == 0)
        even_nuls = sum(1 for i in range(0, len(sample), 2) if sample[i] == 0)
        enc = "utf-16-le" if odd_nuls >= even_nuls else "utf-16-be"
        return raw.decode(enc, errors="replace").lstrip("\ufeff").replace("\x00", "")
    return raw.decode("utf-8-sig", errors="replace")


def _load_log_summary(path: Path) -> dict[str, Any]:
    """Read the last 30 lines of `distill.log` and parse the latest progress line if present."""
    try:
        st = path.stat()
    except OSError:
        return {"exists": False, "lines": [], "latest_progress": None, "alert": None, "mtime": None}

    try:
        text = _decode_log_tail(path, st.st_size)
    except OSError:
        return {"exists": False, "lines": [], "latest_progress": None, "alert": None, "mtime": None}

    all_lines = [line.strip() for line in _LOG_SPLIT_RE.split(text) if line.strip()]
    tail = all_lines[-_MAX_LOG_LINES:]

    latest_progress: dict[str, Any] | None = None
    for line in reversed(all_lines):
        match = _PROGRESS_RE.search(line)
        if match:
            latest_progress = {
                "done": int(match.group("done")),
                "total": int(match.group("total")),
                "valid": int(match.group("valid")),
                "valid_rate_pct": float(match.group("pct")),
                "rejected": int(match.group("rejected")),
                "speed_bpm": float(match.group("speed")),
                "eta_min": float(match.group("eta")),
                "raw": line,
            }
            break

    alert: str | None = None
    lower_tail = "\n".join(tail).lower()
    for pattern, message in _ALERT_PATTERNS:
        if pattern in lower_tail:
            alert = message
            break

    return {"exists": True, "lines": tail, "latest_progress": latest_progress, "alert": alert, "mtime": st.st_mtime}


def _load_stats_fallback(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def is_llama_server_running() -> bool:
    """Return True if `llama-server.exe` appears in Windows tasklist; never raises."""
    try:
        res = proc_run(
            ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        out = (res.stdout or "").lower()
        return "llama-server.exe" in out
    except Exception:
        return False


def _compute_rolling_speed(cache_key: str, now_ts: float, done: int) -> float | None:
    """Estimate live batches/min from observed `(timestamp, done)` snapshots."""
    with _cache_lock:
        hist = _growth_history.setdefault(cache_key, deque(maxlen=_GROWTH_HISTORY_SIZE))
        if not hist or hist[-1][1] != done or (now_ts - hist[-1][0]) >= 15.0:
            hist.append((now_ts, done))
        if len(hist) < 2:
            return None
        oldest_ts, oldest_done = hist[0]
        newest_ts, newest_done = hist[-1]
    dt = newest_ts - oldest_ts
    dd = newest_done - oldest_done
    if dt >= 5.0 and dd > 0:
        return (dd / dt) * 60.0
    return None


def _build_language_breakdown(
    source_pair_counts: dict[str, int],
    valid_pair_counts: dict[str, int],
    rejected_pair_counts: dict[str, int],
) -> list[dict[str, Any]]:
    pairs = set(source_pair_counts) | set(valid_pair_counts) | set(rejected_pair_counts)
    rows: list[dict[str, Any]] = []
    for pair_key in pairs:
        if "-" in pair_key:
            src_code, tgt_code = pair_key.split("-", 1)
        else:
            src_code, tgt_code = pair_key, "ar"
        target = int(source_pair_counts.get(pair_key, 0))
        valid = int(valid_pair_counts.get(pair_key, 0))
        rejected = int(rejected_pair_counts.get(pair_key, 0))
        done = valid + rejected
        pct = round((done / target) * 100.0, 1) if target > 0 else 0.0
        src_ar = LANG_NAMES_AR.get(src_code, src_code.upper())
        tgt_ar = LANG_NAMES_AR.get(tgt_code, tgt_code.upper())
        rows.append(
            {
                "src_code": src_code,
                "tgt_code": tgt_code,
                "label_ar": f"{src_ar} ← {tgt_ar}",
                "pair": f"{src_code} → {tgt_code}",
                "target": target,
                "valid": valid,
                "rejected": rejected,
                "done": done,
                "progress_pct": pct,
            }
        )
    rows.sort(key=lambda r: (-r["target"], -r["done"], r["src_code"], r["tgt_code"]))
    return rows


def parse_gpu_csv(text: str) -> dict[str, Any] | None:
    """Parse one `nvidia-smi --format=csv,noheader,nounits` line into structured telemetry."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        name = parts[0]

        def _num(val: str) -> float | None:
            cleaned = val.strip()
            if not cleaned or cleaned.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]"):
                return None
            try:
                f = float(cleaned)
                return f if math.isfinite(f) else None
            except ValueError:
                return None

        util = _num(parts[1])
        used_mib = _num(parts[2])
        total_mib = _num(parts[3])
        temp_c = _num(parts[4])
        power_w = _num(parts[5])
        if used_mib is None or total_mib is None:
            continue
        vram_pct = round((used_mib / total_mib) * 100.0, 1) if total_mib > 0 else 0.0
        return {
            "name": name,
            "util_pct": round(util, 1) if util is not None else None,
            "vram_used_gb": round(used_mib / 1024.0, 2),
            "vram_total_gb": round(total_mib / 1024.0, 2),
            "vram_pct": vram_pct,
            "temp_c": round(temp_c, 1) if temp_c is not None else None,
            "power_w": round(power_w, 1) if power_w is not None else None,
        }
    return None


def collect_gpu_status() -> dict[str, Any] | None:
    """Query local GPU metrics via `nvidia-smi`; returns `None` cleanly if unavailable."""
    try:
        res = proc_run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode != 0:
            return None
        return parse_gpu_csv(res.stdout or "")
    except Exception:
        return None


def _downsample_points(points: list[dict[str, Any]], limit: int = _MAX_LOSS_POINTS) -> list[dict[str, Any]]:
    """Cap chart history cleanly to at most `limit` points while keeping first and last."""
    if len(points) <= limit or limit < 2:
        return points
    out: list[dict[str, Any]] = []
    denom = float(limit - 1)
    max_idx = len(points) - 1
    for i in range(limit):
        idx = round((i / denom) * max_idx)
        out.append(points[idx])
    return out


def _collapse_cr_lines(text: str, *, max_lines: int = _MAX_PHASE2_LOG_LINES) -> list[str]:
    """Normalize log lines with tqdm carriage returns (`\\r`) into crisp visible lines."""
    normalized: list[str] = []
    for raw_line in text.replace("\r\n", "\n").split("\n"):
        if "\r" in raw_line:
            segments = [seg.strip() for seg in raw_line.split("\r") if seg.strip()]
            if segments:
                normalized.append(segments[-1])
        else:
            stripped = raw_line.strip()
            if stripped:
                normalized.append(stripped)
    return normalized[-max_lines:]


def _guess_gguf_quant(filename: str) -> str:
    match = _GGUF_QUANT_RE.search(filename)
    return match.group(1).upper() if match else "GGUF"


def _parse_hf_dict(raw_dict: str) -> dict[str, float | str]:
    parsed: dict[str, float | str] = {}
    for match in _HF_KV_RE.finditer(raw_dict):
        key = match.group("key")
        raw_val = match.group("val").strip().strip("'\"")
        low = raw_val.lower()
        if low in ("nan", "inf", "+inf", "-inf"):
            parsed[key] = low
            continue
        try:
            num = float(raw_val)
            parsed[key] = num if math.isfinite(num) else "nan"
        except ValueError:
            continue
    return parsed


def parse_train_log(text: str) -> dict[str, Any]:
    """Parse Hugging Face / TRL / Unsloth SFT log text into live training metrics & loss curve."""
    lower_all = text.lower()
    has_oom = any(pat in lower_all for pat in _OOM_PATTERNS)
    has_nan = any(pat in lower_all for pat in _NAN_TEXT_PATTERNS)

    masking_verified: bool | None = None
    if _MASKING_BANNER_RE.search(text):
        banner_match = _MASKING_BANNER_RE.search(text)
        post_banner = text[banner_match.start() :] if banner_match else text
        post_low = post_banner.lower()
        if any(pat in post_low for pat in _MASKING_FAIL_PATTERNS):
            masking_verified = False
        elif "unmasked target" in post_low and "masked prompt" in post_low:
            masking_verified = True
    elif any(pat in lower_all for pat in _MASKING_FAIL_PATTERNS):
        masking_verified = False

    step: int | None = None
    total_steps: int | None = None
    epoch: float | None = None
    latest_loss: float | None = None
    latest_eval_loss: float | None = None
    learning_rate: float | None = None
    eta_text: str | None = None

    loss_history: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []
    seq_step = 0

    for segment in _LOG_SPLIT_RE.split(text):
        line = segment.strip()
        if not line:
            continue

        # Update tqdm progress first if present on this segment.
        tqdm_matches = list(_TQDM_RE.finditer(line))
        if tqdm_matches:
            tm = tqdm_matches[-1]
            cand_step = int(tm.group("step"))
            cand_total = int(tm.group("total"))
            if cand_total > 0 and cand_step <= cand_total * 2:
                step = cand_step
                total_steps = cand_total
                eta_raw = tm.group("eta").strip()
                eta_text = eta_raw if eta_raw and eta_raw != "?" else None

        # Parse HF/TRL dict metrics (supports multiple dicts on one line if any).
        for dm in _HF_DICT_RE.finditer(line):
            metrics = _parse_hf_dict(dm.group(0))
            if not metrics:
                continue

            raw_step = metrics.get("step")
            if isinstance(raw_step, float) and raw_step >= 0:
                point_step = int(raw_step)
                step = max(step, point_step) if step is not None else point_step
            elif step is not None and step > 0:
                point_step = step
            else:
                seq_step += 1
                point_step = seq_step

            raw_epoch = metrics.get("epoch")
            if isinstance(raw_epoch, float) and raw_epoch >= 0:
                epoch = round(raw_epoch, 4)

            raw_lr = metrics.get("learning_rate")
            if isinstance(raw_lr, float):
                learning_rate = raw_lr

            if "loss" in metrics:
                lv = metrics["loss"]
                if isinstance(lv, str):
                    has_nan = True
                else:
                    latest_loss = round(lv, 4)
                    if loss_history and loss_history[-1]["step"] == point_step:
                        loss_history[-1]["loss"] = latest_loss
                    else:
                        loss_history.append({"step": point_step, "loss": latest_loss})

            if "eval_loss" in metrics:
                ev = metrics["eval_loss"]
                if isinstance(ev, str):
                    has_nan = True
                else:
                    latest_eval_loss = round(ev, 4)
                    if eval_history and eval_history[-1]["step"] == point_step:
                        eval_history[-1]["loss"] = latest_eval_loss
                    else:
                        eval_history.append({"step": point_step, "loss": latest_eval_loss})

    progress_pct: float | None = None
    if step is not None and total_steps is not None and total_steps > 0:
        progress_pct = round(min(100.0, (step / total_steps) * 100.0), 1)

    return {
        "step": step,
        "total_steps": total_steps,
        "progress_pct": progress_pct,
        "epoch": epoch,
        "latest_loss": latest_loss,
        "latest_eval_loss": latest_eval_loss,
        "learning_rate": learning_rate,
        "eta_text": eta_text,
        "masking_verified": masking_verified,
        "has_nan": has_nan,
        "has_oom": has_oom,
        "loss_history": _downsample_points(loss_history),
        "eval_history": _downsample_points(eval_history),
    }


def _read_train_log_metrics(path: Path) -> dict[str, Any]:
    empty = parse_train_log("")
    try:
        st = path.stat()
    except OSError:
        return empty
    if st.st_size <= 0:
        return empty
    try:
        if st.st_size <= _TRAIN_LOG_HEAD_BYTES + _TRAIN_LOG_TAIL_BYTES:
            text = _decode_log_tail(path, st.st_size, tail_bytes=st.st_size)
        else:
            head = _decode_log_head(path, st.st_size, head_bytes=_TRAIN_LOG_HEAD_BYTES)
            tail = _decode_log_tail(path, st.st_size, tail_bytes=_TRAIN_LOG_TAIL_BYTES)
            text = head + "\n" + tail
    except OSError:
        return empty
    return parse_train_log(text)


def _load_phase2_log_tail(path: Path) -> tuple[bool, list[str], float | None, str | None]:
    """Read last 35 clean lines of a Phase 2 log, collapsing `\\r` tqdm redraws."""
    try:
        st = path.stat()
    except OSError:
        return False, [], None, None
    try:
        text = _decode_log_tail(path, st.st_size, tail_bytes=_LOG_TAIL_BYTES * 2)
    except OSError:
        return False, [], None, None
    lines = _collapse_cr_lines(text, max_lines=_MAX_PHASE2_LOG_LINES)
    alert: str | None = None
    lower_tail = "\n".join(lines).lower()
    for pat, msg in _PHASE2_ALERT_PATTERNS:
        if pat in lower_tail:
            alert = msg
            break
    return True, lines, st.st_mtime, alert


def _load_gguf_artifacts(outputs_dir: Path) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    try:
        if not outputs_dir.is_dir():
            return []
        paths = sorted(outputs_dir.glob("*.gguf"), key=lambda p: p.name.lower())
    except OSError:
        return []
    for path in paths:
        try:
            st = path.stat()
        except OSError:
            continue
        artifacts.append(
            {
                "name": path.name,
                "quant": _guess_gguf_quant(path.name),
                "size_gb": round(st.st_size / (1024**3), 2),
                "mtime": st.st_mtime,
            }
        )
    return artifacts


def _load_eval_report_snapshot(outputs_dir: Path) -> dict[str, Any]:
    report_path = outputs_dir / "pilot_eval_report.md"
    try:
        st = report_path.stat()
        raw = report_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"exists": False, "lines": [], "mtime": None}
    lines = raw.splitlines()[:_MAX_EVAL_REPORT_LINES]
    return {"exists": True, "lines": lines, "mtime": st.st_mtime}


def _collect_phase2_status(
    *,
    outputs_dir: Path,
    now_ts: float,
    gpu: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble live Phase 2 (WSL2 -> Heretic -> BF16 LoRA SFT -> GGUF+imatrix -> Eval) status."""
    status_path = outputs_dir / "phase2_status.json"
    status_json = _load_stats_fallback(status_path)
    status_mtime: float | None = None
    try:
        status_mtime = status_path.stat().st_mtime
    except OSError:
        status_mtime = None

    stage_log_info: dict[str, dict[str, Any]] = {}
    all_mtimes: list[float] = []
    if status_mtime is not None:
        all_mtimes.append(status_mtime)

    raw_updated_at = status_json.get("updated_at")
    if isinstance(raw_updated_at, (int, float)) and math.isfinite(raw_updated_at):
        all_mtimes.append(float(raw_updated_at))

    for stage_id, _label, log_name, _desc in _PHASE2_STAGES:
        p = outputs_dir / log_name
        try:
            st = p.stat()
            exists = True
            mtime: float | None = st.st_mtime
            size = st.st_size
            all_mtimes.append(st.st_mtime)
        except OSError:
            exists = False
            mtime = None
            size = 0
        stage_log_info[stage_id] = {"exists": exists, "path": p, "log_name": log_name, "mtime": mtime, "size": size}

    gguf_files = _load_gguf_artifacts(outputs_dir)
    for g in gguf_files:
        if isinstance(g.get("mtime"), (int, float)):
            all_mtimes.append(float(g["mtime"]))

    eval_report = _load_eval_report_snapshot(outputs_dir)
    if eval_report["exists"] and isinstance(eval_report["mtime"], (int, float)):
        all_mtimes.append(float(eval_report["mtime"]))

    has_any_log = any(info["exists"] for info in stage_log_info.values())
    active = bool(status_mtime is not None or has_any_log or gguf_files or eval_report["exists"])

    # Determine active stage from phase2_status.json + auto-detection from logs/artifacts.
    json_stage_raw = str(status_json.get("stage") or "").strip().lower()
    json_stage_valid = json_stage_raw in (*_PHASE2_STAGE_IDS, "done")
    json_stage_idx = status_json.get("stage_index")

    detected_idx = 0
    for idx, stage_id in enumerate(_PHASE2_STAGE_IDS, start=1):
        if stage_log_info[stage_id]["exists"]:
            detected_idx = max(detected_idx, idx)
    if gguf_files:
        detected_idx = max(detected_idx, 4)
    if eval_report["exists"]:
        detected_idx = max(detected_idx, 5)

    is_completed = json_stage_raw == "done"
    if is_completed:
        active_stage = "done"
        active_stage_idx = 5
    elif json_stage_valid:
        json_idx = _PHASE2_STAGE_IDS.index(json_stage_raw) + 1
        # Prefer the further-along stage if artifacts/logs show progression beyond stale status JSON.
        if detected_idx > json_idx:
            active_stage_idx = detected_idx
            active_stage = _PHASE2_STAGE_IDS[detected_idx - 1]
        else:
            active_stage_idx = json_idx
            active_stage = json_stage_raw
    elif isinstance(json_stage_idx, int) and 1 <= json_stage_idx <= 5:
        active_stage_idx = max(json_stage_idx, detected_idx)
        active_stage = _PHASE2_STAGE_IDS[active_stage_idx - 1]
    elif detected_idx > 0:
        active_stage_idx = detected_idx
        active_stage = _PHASE2_STAGE_IDS[detected_idx - 1]
    else:
        active_stage = "idle"
        active_stage_idx = 0

    stages: list[dict[str, Any]] = []
    for idx, (stage_id, label_ar, log_name, desc_ar) in enumerate(_PHASE2_STAGES, start=1):
        info = stage_log_info[stage_id]
        if is_completed:
            state = "done"
        elif active_stage_idx == 0:
            state = "waiting"
        elif idx < active_stage_idx:
            state = "done"
        elif idx == active_stage_idx:
            state = "active"
        else:
            state = "waiting"
        stages.append(
            {
                "id": stage_id,
                "index": idx,
                "label_ar": label_ar,
                "desc_ar": desc_ar,
                "log_name": log_name,
                "log_exists": info["exists"],
                "state": state,
            }
        )

    # Pick the active log file to tail (fallback to newest existing Phase 2 log).
    active_log_info: dict[str, Any] | None = None
    if active_stage in stage_log_info and stage_log_info[active_stage]["exists"]:
        active_log_info = stage_log_info[active_stage]
    else:
        existing_logs = [info for info in stage_log_info.values() if info["exists"] and info["mtime"] is not None]
        if existing_logs:
            active_log_info = max(existing_logs, key=lambda x: float(x["mtime"]))

    active_log_name = active_log_info["log_name"] if active_log_info else _PHASE2_STAGE_LOG_NAMES.get(active_stage, "")
    log_exists = False
    log_lines: list[str] = []
    active_log_mtime: float | None = None
    log_alert: str | None = None
    if active_log_info is not None:
        log_exists, log_lines, active_log_mtime, log_alert = _load_phase2_log_tail(active_log_info["path"])

    train_metrics = _read_train_log_metrics(stage_log_info["sft"]["path"])

    last_updated = max(all_mtimes) if all_mtimes else None
    seconds_since_update = max(0.0, now_ts - last_updated) if last_updated is not None else None
    active_log_age = max(0.0, now_ts - active_log_mtime) if active_log_mtime is not None else None

    # Overall Phase 2 health evaluation.
    gpu_util = gpu.get("util_pct") if isinstance(gpu, dict) else None
    gpu_temp = gpu.get("temp_c") if isinstance(gpu, dict) else None
    gpu_busy = isinstance(gpu_util, (int, float)) and gpu_util >= 5.0
    gpu_hot = isinstance(gpu_temp, (int, float)) and gpu_temp >= _PHASE2_GPU_TEMP_WARN_C

    detail = str(status_json.get("detail") or "").strip()
    if not active:
        health = "idle"
        health_label_ar = "في الانتظار"
        health_reason_ar = "لم تبدأ المرحلة 2 بعد. ستظهر السجلات والمنحنيات تلقائيًا عند البدء."
    elif is_completed:
        health = "completed"
        health_label_ar = "مكتمل"
        health_reason_ar = detail or "اكتملت جميع مراحل التدريب والتصدير والتقييم المقارن بنجاح."
    elif train_metrics["has_oom"] and active_stage == "sft":
        health = "warning"
        health_label_ar = "تحذير: OOM"
        health_reason_ar = "تم رصد CUDA Out of Memory في سجل التدريب (train_sft.log)."
    elif train_metrics["has_nan"] and active_stage == "sft":
        health = "warning"
        health_label_ar = "تحذير: NaN"
        health_reason_ar = "تم رصد NaN في قيمة خسارة التدريب (loss) — يُنصح بفحص معدل التعلّم."
    elif log_alert:
        health = "warning"
        health_label_ar = "تحذير"
        health_reason_ar = log_alert
    elif gpu_hot:
        health = "warning"
        health_label_ar = "تحذير حرارة"
        health_reason_ar = f"حرارة RTX 4090 مرتفعة ({gpu_temp:.0f}°C) — يُفضّل التحقق من التبريد."
    elif train_metrics["masking_verified"] is False and active_stage == "sft":
        health = "warning"
        health_label_ar = "تحذير: Masking"
        health_reason_ar = "فشل فحص Masking للعينة 0 في سجل التدريب — أوقف وتحقق من القالب."
    elif seconds_since_update is not None and seconds_since_update > _PHASE2_STALL_IDLE_SEC and not gpu_busy:
        health = "stalled"
        health_label_ar = "متوقف"
        health_reason_ar = "لا يوجد تحديث في السجل لأكثر من 15 دقيقة واستخدام GPU منخفض جدًا."
    elif seconds_since_update is not None and seconds_since_update > _PHASE2_WARN_IDLE_SEC and not gpu_busy:
        health = "warning"
        health_label_ar = "بطء في التحديث"
        health_reason_ar = f"لم يُسجّل تحديث منذ {int(seconds_since_update // 60)} دقيقة مع GPU خامل."
    else:
        health = "running"
        health_label_ar = "يعمل"
        health_reason_ar = detail or f"المرحلة النشطة: {_PHASE2_STAGES[max(0, active_stage_idx - 1)][1]}"

    return {
        "active": active,
        "health": {
            "status": health,
            "label_ar": health_label_ar,
            "reason_ar": health_reason_ar,
            "log_alert": log_alert,
        },
        "active_stage": active_stage,
        "active_stage_index": active_stage_idx,
        "detail": detail,
        "stages": stages,
        "timing": {
            "last_updated": last_updated,
            "seconds_since_update": round(seconds_since_update, 1) if seconds_since_update is not None else None,
            "active_log_age_sec": round(active_log_age, 1) if active_log_age is not None else None,
        },
        "gpu": gpu,
        "training": train_metrics,
        "gguf_files": gguf_files,
        "eval_report": {
            "exists": eval_report["exists"],
            "lines": eval_report["lines"],
        },
        "log": {
            "exists": log_exists,
            "name": active_log_name,
            "lines": log_lines,
        },
    }


def collect_status(
    *,
    sources_path: Path = DEFAULT_SOURCES_PATH,
    train_path: Path = DEFAULT_TRAIN_PATH,
    rejected_path: Path = DEFAULT_REJECTED_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    stats_path: Path = DEFAULT_STATS_PATH,
    outputs_dir: Path | None = None,
    check_process: Callable[[], bool] | None = None,
    check_gpu: Callable[[], dict[str, Any] | None] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Compute a complete, read-only live status snapshot for `/api/status`."""
    now_ts = time.time() if now is None else now
    sources = _load_source_summary(sources_path)
    train = _load_train_summary(train_path)
    rejected = _load_rejected_summary(rejected_path)
    log = _load_log_summary(log_path)
    stats = _load_stats_fallback(stats_path)
    llama_running = is_llama_server_running() if check_process is None else bool(check_process())

    total_batches = int(sources["total_batches"]) or int(stats.get("total_source_batches") or 0)
    valid_batches = int(train["valid_batches"])
    rejected_batches = int(rejected["rejected_batches"])
    done_batches = valid_batches + rejected_batches
    remaining_batches = max(0, total_batches - done_batches) if total_batches > 0 else 0
    progress_pct = round((done_batches / total_batches) * 100.0, 1) if total_batches > 0 else 0.0
    pass_rate_pct = round((valid_batches / done_batches) * 100.0, 1) if done_batches > 0 else None

    mtimes = [m for m in (train["mtime"], rejected["mtime"], log["mtime"]) if isinstance(m, (int, float))]
    last_updated = max(mtimes) if mtimes else None
    seconds_since_update = max(0.0, now_ts - last_updated) if last_updated is not None else None

    rolling_speed = _compute_rolling_speed(str(train_path.resolve()), now_ts, done_batches)
    log_progress = log["latest_progress"]
    stats_speed = stats.get("batches_per_min")
    if isinstance(log_progress, dict) and log_progress.get("speed_bpm", 0) > 0:
        batches_per_min: float | None = float(log_progress["speed_bpm"])
        speed_source = "log"
    elif rolling_speed is not None and rolling_speed > 0:
        batches_per_min = round(rolling_speed, 1)
        speed_source = "rolling"
    elif isinstance(stats_speed, (int, float)) and stats_speed > 0:
        batches_per_min = round(float(stats_speed), 1)
        speed_source = "stats"
    else:
        batches_per_min = None
        speed_source = "none"

    if total_batches > 0 and remaining_batches == 0:
        eta_minutes: float | None = 0.0
    elif remaining_batches > 0 and batches_per_min is not None and batches_per_min > 0:
        eta_minutes = round(remaining_batches / batches_per_min, 1)
    else:
        eta_minutes = None

    log_alert = log["alert"]
    if total_batches > 0 and done_batches >= total_batches:
        health = "completed"
        health_label_ar = "مكتمل"
        health_reason_ar = "اكتملت جميع الدفعات بنجاح. يمكنك الآن الانتقال للخطوة التالية."
    elif not llama_running and (seconds_since_update is None or seconds_since_update > 180):
        health = "stalled"
        health_label_ar = "متوقف"
        health_reason_ar = "لا يوجد تحديث منذ أكثر من 3 دقائق ولا يبدو أن llama-server يعمل."
    elif log_alert:
        health = "warning"
        health_label_ar = "تنبيه"
        health_reason_ar = str(log_alert)
    elif done_batches >= 5 and pass_rate_pct is not None and pass_rate_pct < 70.0:
        health = "warning"
        health_label_ar = "تنبيه: قبول منخفض"
        health_reason_ar = f"نسبة القبول الحالية {pass_rate_pct:.1f}% أقل من الحد الطبيعي (70%)."
    elif seconds_since_update is not None and seconds_since_update > 120:
        health = "warning"
        health_label_ar = "بطء في التحديث"
        health_reason_ar = f"لم يُسجّل تحديث منذ {int(seconds_since_update)} ثانية رغم أن التقطير لم يكتمل."
    elif llama_running or (seconds_since_update is not None and seconds_since_update <= 120):
        health = "healthy"
        health_label_ar = "يعمل بسلاسة"
        health_reason_ar = "التقطير نشط، الملفات تتحدث بانتظام، ونسبة القبول صحية."
    else:
        health = "stalled"
        health_label_ar = "متوقف"
        health_reason_ar = "لا يوجد نشاط حديث."

    teacher = train["teacher"] or str(stats.get("teacher") or stats.get("model_name") or "")
    issues_sorted = sorted(rejected["issue_counts"].items(), key=lambda kv: (-kv[1], kv[0]))
    issue_breakdown = [
        {"code": code, "label_ar": ISSUE_LABELS_AR.get(code, code), "count": int(count)}
        for code, count in issues_sorted
    ]
    languages = _build_language_breakdown(
        sources["pair_counts"],
        train["pair_counts"],
        rejected["pair_counts"],
    )
    resolved_outputs_dir = outputs_dir if outputs_dir is not None else log_path.parent
    gpu = collect_gpu_status() if check_gpu is None else check_gpu()
    phase2 = _collect_phase2_status(outputs_dir=resolved_outputs_dir, now_ts=now_ts, gpu=gpu)

    return {
        "timestamp": now_ts,
        "phase2": phase2,
        "health": {
            "status": health,
            "label_ar": health_label_ar,
            "reason_ar": health_reason_ar,
            "llama_running": llama_running,
            "log_alert": log_alert,
        },
        "progress": {
            "total_batches": total_batches,
            "valid_batches": valid_batches,
            "rejected_batches": rejected_batches,
            "done_batches": done_batches,
            "remaining_batches": remaining_batches,
            "progress_pct": progress_pct,
            "pass_rate_pct": pass_rate_pct,
            "total_cues": int(train["total_cues"]),
            "asr_batches": int(train["asr_batches"]),
            "skipped_partial_lines": int(train["skipped_partial_lines"]) + int(rejected["skipped_partial_lines"]),
        },
        "speed": {
            "batches_per_min": batches_per_min,
            "source": speed_source,
            "eta_minutes": eta_minutes,
        },
        "timing": {
            "last_updated": last_updated,
            "seconds_since_update": round(seconds_since_update, 1) if seconds_since_update is not None else None,
        },
        "meta": {
            "teacher": teacher,
            "parallel": stats.get("parallel"),
            "temperature": stats.get("temperature"),
            "retries": stats.get("retries"),
            "latest_batch": train["latest_batch"],
        },
        "languages": languages,
        "pairs": dict(train["pair_counts"]),
        "issues": {
            "counts": dict(rejected["issue_counts"]),
            "breakdown": issue_breakdown,
            "latest_rejected": rejected["latest_rejected"],
        },
        "samples": train["sample_pairs"],
        "log": {
            "exists": log["exists"],
            "lines": log["lines"],
            "latest_progress": log_progress,
        },
        "files": {
            "sources_exists": sources["exists"],
            "train_exists": train["exists"],
            "rejected_exists": rejected["exists"],
            "log_exists": log["exists"],
        },
    }


_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Subloc — لوحة مراقبة التقطير المحلي</title>
<style>
  :root {
    --bg: #0d0e10;
    --surface: #15171a;
    --surface-2: #1c1f23;
    --surface-3: #24282d;
    --line: #2b2f35;
    --text: #eceef0;
    --muted: #8a9098;
    --faint: #5b6169;
    --accent: #f5c542;
    --accent-dim: rgba(245, 197, 66, 0.14);
    --accent-border: #6b5a26;
    --accent-ink: #1b1500;
    --ok: #5cc489;
    --ok-dim: rgba(92, 196, 137, 0.14);
    --warn: #e8a33d;
    --warn-dim: rgba(232, 163, 61, 0.14);
    --err: #e5616a;
    --err-dim: rgba(229, 97, 106, 0.14);
    --radius: 12px;
    --sans: "IBM Plex Sans Arabic", "Segoe UI Variable Text", "Segoe UI", Tahoma, Arial, sans-serif;
    --mono: "IBM Plex Mono", "Cascadia Mono", Consolas, monospace;
    --serif: "IBM Plex Serif", Georgia, serif;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.55;
    min-height: 100vh;
  }

  .topbar {
    position: sticky;
    top: 0;
    z-index: 30;
    background: rgba(21, 23, 26, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--line);
    padding: 12px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }

  .brand-group {
    display: flex;
    align-items: center;
    gap: 14px;
    min-width: 0;
  }
  .brand {
    font-family: var(--serif);
    font-size: 22px;
    color: var(--accent);
    letter-spacing: 0.2px;
    line-height: 1;
    direction: ltr;
  }
  .brand-sub {
    color: var(--muted);
    font-size: 13px;
    border-right: 1px solid var(--line);
    padding-right: 14px;
  }

  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    border: 1px solid var(--line);
    background: var(--surface-2);
  }
  .status-pill.healthy { color: var(--ok); border-color: rgba(92,196,137,0.4); background: var(--ok-dim); }
  .status-pill.running { color: var(--ok); border-color: rgba(92,196,137,0.4); background: var(--ok-dim); }
  .status-pill.idle { color: var(--muted); border-color: var(--line); background: var(--surface-2); }
  .status-pill.warning { color: var(--warn); border-color: rgba(232,163,61,0.45); background: var(--warn-dim); }
  .status-pill.stalled { color: var(--err); border-color: rgba(229,97,106,0.45); background: var(--err-dim); }
  .status-pill.completed { color: var(--accent); border-color: var(--accent-border); background: var(--accent-dim); }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: currentColor;
    display: inline-block;
  }
  .status-pill.healthy .dot,
  .status-pill.running .dot {
    animation: pulse 1.8s ease-in-out infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.86); }
  }

  /* Segmented Tab Switcher */
  .tab-bar {
    display: inline-flex;
    align-items: center;
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 3px;
    gap: 3px;
  }
  .tab-btn {
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    padding: 6px 13px;
    border-radius: 7px;
    font-size: 12.8px;
    font-weight: 600;
    gap: 7px;
  }
  .tab-btn:hover {
    background: var(--surface-2);
    color: var(--text);
  }
  .tab-btn.active {
    background: var(--accent-dim);
    color: var(--accent);
    border-color: var(--accent-border);
  }
  .tab-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--faint);
    display: inline-block;
  }
  .tab-dot.running, .tab-dot.healthy { background: var(--ok); animation: pulse 1.8s ease-in-out infinite; }
  .tab-dot.completed { background: var(--accent); }
  .tab-dot.warning { background: var(--warn); }
  .tab-dot.stalled { background: var(--err); }

  .tab-panel {
    display: none;
    flex-direction: column;
    gap: 16px;
  }
  .tab-panel.active { display: flex; }

  /* Phase 2: 5-stage Stepper */
  .stepper {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
  }
  .step-node {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 11px 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    position: relative;
    transition: border-color 0.2s ease, background 0.2s ease;
  }
  .step-node.done {
    border-color: rgba(92, 196, 137, 0.45);
    background: rgba(92, 196, 137, 0.08);
  }
  .step-node.active {
    border-color: var(--accent-border);
    background: var(--accent-dim);
  }
  .step-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }
  .step-icon {
    width: 22px;
    height: 22px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 12px;
    font-weight: 700;
    border: 1px solid var(--line);
    color: var(--muted);
    background: var(--bg);
    flex-shrink: 0;
  }
  .step-node.done .step-icon {
    color: var(--ok);
    border-color: rgba(92, 196, 137, 0.55);
    background: var(--ok-dim);
  }
  .step-node.active .step-icon {
    color: var(--accent-ink);
    border-color: var(--accent);
    background: var(--accent);
    animation: pulse 1.8s ease-in-out infinite;
  }
  .step-idx {
    font-size: 11px;
    color: var(--faint);
    font-family: var(--mono);
    direction: ltr;
  }
  .step-title {
    font-size: 13px;
    font-weight: 700;
    color: var(--text);
  }
  .step-desc {
    font-size: 11.5px;
    color: var(--muted);
  }
  .step-log-tag {
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--faint);
    direction: ltr;
    text-align: right;
  }

  /* Phase 2: SVG Loss Chart */
  .chart-wrap {
    width: 100%;
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 12px;
    min-height: 220px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .chart-svg {
    width: 100%;
    height: 220px;
    display: block;
    direction: ltr;
  }
  .chart-legend {
    display: flex;
    align-items: center;
    gap: 16px;
    font-size: 12px;
    color: var(--muted);
    flex-wrap: wrap;
  }
  .chart-swatch {
    display: inline-block;
    width: 12px;
    height: 3px;
    border-radius: 2px;
    margin-left: 5px;
    vertical-align: middle;
  }

  /* Phase 2: GPU / Mini bar + Masking pill + GGUF list + Eval report */
  .mini-bar-track {
    width: 100%;
    height: 7px;
    border-radius: 999px;
    background: var(--surface-3);
    border: 1px solid var(--line);
    overflow: hidden;
    margin-top: 8px;
  }
  .mini-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #d6aa2f, var(--accent));
    transition: width 0.35s ease;
  }
  .mini-bar-fill.ok {
    background: linear-gradient(90deg, #47b377, var(--ok));
  }
  .mini-bar-fill.warn {
    background: linear-gradient(90deg, #c98524, var(--warn));
  }
  .mini-bar-fill.err {
    background: var(--err);
  }
  .gpu-stats-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 8px;
    font-size: 12px;
    color: var(--muted);
  }
  .gpu-stat {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: 2px 8px;
    font-variant-numeric: tabular-nums;
    direction: ltr;
  }
  .mask-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    margin-top: 8px;
    border: 1px solid var(--line);
    background: var(--surface-2);
    color: var(--muted);
  }
  .mask-badge.ok { color: var(--ok); border-color: rgba(92,196,137,0.45); background: var(--ok-dim); }
  .mask-badge.err { color: var(--err); border-color: rgba(229,97,106,0.45); background: var(--err-dim); }

  .gguf-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .gguf-item {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 9px;
    padding: 10px 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .gguf-name {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--text);
    direction: ltr;
    word-break: break-all;
  }
  .gguf-meta {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .quant-tag {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
    color: var(--accent);
    border: 1px solid var(--accent-border);
    background: var(--accent-dim);
    direction: ltr;
  }
  .eval-preview {
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--line);
  }
  .eval-box {
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 10px 12px;
    font-family: var(--mono);
    font-size: 11.5px;
    line-height: 1.5;
    max-height: 220px;
    overflow-y: auto;
    color: #cbd1d8;
    white-space: pre-wrap;
    word-break: break-word;
    direction: ltr;
    text-align: left;
  }

  .controls {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  button {
    font-family: var(--sans);
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 7px 13px;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, transform 0.08s ease;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  button:hover { background: var(--surface-3); }
  button:active { transform: translateY(1px); }

  button.guide-btn {
    color: var(--accent);
    border-color: var(--accent-border);
    background: var(--accent-dim);
  }
  button.guide-btn:hover,
  button.guide-btn.active {
    background: var(--accent);
    color: var(--accent-ink);
    border-color: var(--accent);
  }

  .refresh-meta {
    font-size: 12px;
    color: var(--muted);
    padding: 0 4px;
    white-space: nowrap;
  }

  .container {
    max-width: 1380px;
    margin: 0 auto;
    padding: 20px 24px 36px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  .alert-banner {
    display: none;
    align-items: center;
    gap: 12px;
    padding: 12px 16px;
    border-radius: var(--radius);
    border: 1px solid rgba(232, 163, 61, 0.45);
    background: var(--warn-dim);
    color: var(--text);
  }
  .alert-banner.visible { display: flex; }
  .alert-banner.err { border-color: rgba(229, 97, 106, 0.5); background: var(--err-dim); }
  .alert-banner.ok { border-color: rgba(245, 197, 66, 0.5); background: var(--accent-dim); }
  .alert-title { font-weight: 700; color: var(--warn); }
  .alert-banner.err .alert-title { color: var(--err); }
  .alert-banner.ok .alert-title { color: var(--accent); }

  .card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 16px 18px;
    position: relative;
  }

  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 12px;
  }
  .card-title {
    font-size: 14.5px;
    font-weight: 700;
    color: var(--text);
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }
  .card-sub {
    color: var(--muted);
    font-size: 12px;
  }

  .info-badge {
    width: 22px;
    height: 22px;
    min-width: 22px;
    padding: 0;
    border-radius: 50%;
    border: 1px solid var(--accent-border);
    background: transparent;
    color: var(--accent);
    font-size: 12px;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  .info-badge:hover,
  .info-badge.active {
    background: var(--accent);
    color: var(--accent-ink);
    border-color: var(--accent);
  }

  .inline-help {
    display: none;
    margin: -4px 0 12px;
    padding: 9px 12px;
    border-radius: 8px;
    background: var(--accent-dim);
    border: 1px solid var(--accent-border);
    color: #f3e6be;
    font-size: 12.5px;
    line-height: 1.55;
  }
  .inline-help.open { display: block; }

  /* Guide drawer */
  .guide-panel {
    display: none;
    border-color: var(--accent-border);
    background: linear-gradient(180deg, #191a16 0%, var(--surface) 100%);
  }
  .guide-panel.open { display: block; }
  .guide-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--line);
  }
  .guide-header h2 {
    margin: 0;
    font-size: 17px;
    color: var(--accent);
  }
  .guide-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }
  .guide-box {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 13px 15px;
  }
  .guide-box.full { grid-column: 1 / -1; }
  .guide-box h3 {
    margin: 0 0 8px;
    font-size: 14px;
    color: var(--text);
  }
  .guide-box p {
    margin: 0 0 6px;
    color: #cfd4da;
    font-size: 13px;
  }
  .guide-checks {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-size: 13px;
  }
  .guide-checks li {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    color: #d6dbe0;
  }
  .chk-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-top: 6px;
    flex-shrink: 0;
    background: var(--faint);
  }
  .chk-dot.ok { background: var(--ok); }
  .chk-dot.warn { background: var(--warn); }
  .chk-dot.err { background: var(--err); }

  .codes-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
    gap: 8px;
    margin-top: 8px;
  }
  .code-item {
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 12.2px;
  }
  .code-item code {
    font-family: var(--mono);
    color: var(--accent);
    font-size: 11.5px;
    direction: ltr;
    display: inline-block;
  }
  .code-item div {
    color: #c7ccd2;
    margin-top: 3px;
  }

  .pipeline {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 8px;
  }
  .pipe-step {
    background: var(--bg);
    border: 1px solid var(--accent-border);
    color: var(--text);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 12.5px;
    font-weight: 600;
    direction: ltr;
  }
  .pipe-arrow { color: var(--accent); font-weight: 700; }

  /* Hero progress */
  .hero-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    margin-bottom: 10px;
  }
  .hero-pct {
    font-size: 38px;
    font-weight: 700;
    color: var(--accent);
    line-height: 1;
    font-variant-numeric: tabular-nums;
  }
  .hero-frac {
    color: var(--muted);
    font-size: 15px;
    margin-right: 10px;
    font-variant-numeric: tabular-nums;
  }
  .chip-row {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .chip {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 12px;
    color: var(--muted);
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .chip strong { color: var(--text); font-weight: 600; }
  .chip .mono { font-family: var(--mono); direction: ltr; font-size: 11.5px; }

  .progress-track {
    width: 100%;
    height: 14px;
    border-radius: 999px;
    background: var(--surface-3);
    overflow: hidden;
    display: flex;
    border: 1px solid var(--line);
  }
  .progress-valid {
    background: linear-gradient(90deg, #47b377, var(--ok));
    height: 100%;
    transition: width 0.35s ease;
  }
  .progress-rejected {
    background: linear-gradient(90deg, #c98524, var(--warn));
    height: 100%;
    transition: width 0.35s ease;
  }
  .legend {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-top: 8px;
    font-size: 12px;
    color: var(--muted);
    flex-wrap: wrap;
  }
  .legend-items { display: flex; gap: 16px; flex-wrap: wrap; }
  .legend-dot {
    width: 9px;
    height: 9px;
    border-radius: 3px;
    display: inline-block;
    margin-left: 5px;
    vertical-align: middle;
  }

  /* KPI Grid */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
  }
  .kpi-value {
    font-size: 28px;
    font-weight: 700;
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
  }
  .kpi-value.ok { color: var(--ok); }
  .kpi-value.warn { color: var(--warn); }
  .kpi-value.err { color: var(--err); }
  .kpi-value.accent { color: var(--accent); }
  .kpi-detail {
    color: var(--muted);
    font-size: 12.5px;
    margin-top: 4px;
  }

  /* Two-column main grid */
  .main-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }

  .bar-list {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .bar-row { display: flex; flex-direction: column; gap: 4px; }
  .bar-label {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12.8px;
    gap: 8px;
  }
  .bar-label-main { display: inline-flex; align-items: center; gap: 7px; }
  .pair-tag {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    background: var(--surface-2);
    border: 1px solid var(--line);
    padding: 1px 6px;
    border-radius: 5px;
    direction: ltr;
  }
  .bar-nums { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
  .bar-track {
    height: 8px;
    border-radius: 999px;
    background: var(--surface-3);
    overflow: hidden;
    display: flex;
  }
  .bar-fill-ok { background: var(--ok); height: 100%; transition: width 0.3s ease; }
  .bar-fill-warn { background: var(--warn); height: 100%; transition: width 0.3s ease; }
  .bar-fill-err { background: var(--err); height: 100%; transition: width 0.3s ease; }

  .rejected-list {
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid var(--line);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .rej-item {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 9px 11px;
    font-size: 12.5px;
  }
  .rej-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 4px;
  }
  .rej-id {
    font-family: var(--mono);
    font-size: 11.8px;
    color: var(--text);
    direction: ltr;
  }
  .rej-badges { display: flex; gap: 5px; flex-wrap: wrap; }
  .rej-badge {
    background: var(--warn-dim);
    color: var(--warn);
    border: 1px solid rgba(232, 163, 61, 0.35);
    border-radius: 999px;
    padding: 1px 7px;
    font-size: 11px;
  }
  .rej-reason {
    color: var(--muted);
    font-size: 11.8px;
    direction: ltr;
    text-align: left;
    font-family: var(--mono);
    word-break: break-word;
  }

  /* Live sample table */
  .sample-meta {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 10px;
  }
  .table-wrap {
    overflow-x: auto;
    border: 1px solid var(--line);
    border-radius: 9px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.2px;
  }
  th, td {
    padding: 9px 12px;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }
  th {
    background: var(--surface-2);
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    text-align: right;
  }
  tbody tr:last-child td { border-bottom: none; }
  tbody tr:hover { background: rgba(255, 255, 255, 0.02); }
  td.cue-id {
    font-family: var(--mono);
    color: var(--faint);
    font-size: 11.5px;
    width: 48px;
    text-align: center;
    direction: ltr;
  }
  td.src-cell {
    color: #c8cdd4;
    width: 46%;
    text-align: left;
  }
  td.ar-cell {
    color: var(--text);
    font-size: 13.8px;
    line-height: 1.65;
  }

  /* Log viewer */
  .log-box {
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: 9px;
    padding: 11px 13px;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.55;
    max-height: 290px;
    overflow-y: auto;
    direction: ltr;
    text-align: left;
    color: #c4cbd3;
  }
  .log-line { white-space: pre-wrap; word-break: break-word; }
  .log-line.prog { color: var(--ok); }
  .log-line.err { color: var(--err); font-weight: 600; }
  .log-line.head { color: var(--accent); }

  .empty {
    color: var(--muted);
    font-size: 13px;
    padding: 14px 4px;
    text-align: center;
  }

  footer {
    max-width: 1380px;
    margin: 0 auto;
    padding: 0 24px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    color: var(--faint);
    font-size: 12px;
  }

  @media (max-width: 980px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .main-grid, .guide-grid { grid-template-columns: 1fr; }
    .stepper { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 560px) {
    .topbar, .container, footer { padding-left: 14px; padding-right: 14px; }
    .kpi-grid { grid-template-columns: 1fr; }
    .stepper { grid-template-columns: 1fr; }
    .hero-pct { font-size: 30px; }
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand-group">
      <div class="brand">Subloc</div>
      <div class="brand-sub">لوحة مراقبة التقطير والتدريب (RTX 4090)</div>
      <nav class="tab-bar" role="tablist" aria-label="مراحل التدريب">
        <button id="tab-btn-phase1" class="tab-btn active" type="button" role="tab"
                data-tab="phase1" aria-selected="true" aria-controls="panel-phase1">
          <span id="tab-dot-phase1" class="tab-dot"></span>
          <span>المرحلة 1 · التقطير</span>
        </button>
        <button id="tab-btn-phase2" class="tab-btn" type="button" role="tab"
                data-tab="phase2" aria-selected="false" aria-controls="panel-phase2">
          <span id="tab-dot-phase2" class="tab-dot"></span>
          <span>المرحلة 2 · التدريب وGGUF</span>
        </button>
      </nav>
      <div id="health-pill" class="status-pill">
        <span class="dot"></span>
        <span id="health-label">جارٍ التحقق...</span>
      </div>
    </div>
    <div class="controls">
      <button id="guide-toggle" class="guide-btn" type="button" aria-expanded="false">
        <span>؟</span>
        <span>اشرح لي ما أراه</span>
      </button>
      <button id="pause-btn" type="button">إيقاف التحديث مؤقتًا</button>
      <button id="refresh-btn" type="button">تحديث الآن</button>
      <span id="refresh-meta" class="refresh-meta">تحديث تلقائي كل 3 ثوانٍ</span>
    </div>
  </header>

  <main class="container">
    <div id="panel-phase1" class="tab-panel active" role="tabpanel" aria-labelledby="tab-btn-phase1">
    <div id="alert-banner" class="alert-banner" role="alert">
      <div>
        <span id="alert-title" class="alert-title">تنبيه</span>
        <span id="alert-text"></span>
      </div>
    </div>

    <!-- Interactive Arabic guide panel -->
    <section id="guide-panel" class="card guide-panel" aria-label="دليل مراقبة التقطير">
      <div class="guide-header">
        <h2>؟ اشرح لي ما أراه — دليل المراقبة السريع</h2>
        <button id="guide-close" type="button">إغلاق الدليل</button>
      </div>
      <div class="guide-grid">
        <div class="guide-box">
          <h3>1. كيف أعرف أنه يشتغل صح الآن؟</h3>
          <ul class="guide-checks">
            <li>
              <span class="chk-dot" id="chk-engine"></span>
              <span>شارة الحالة خضراء (<strong>يعمل بسلاسة</strong>)
                وعملية <code dir="ltr">llama-server</code> تعمل على الكرت.</span>
            </li>
            <li>
              <span class="chk-dot" id="chk-fresh"></span>
              <span>الوقت منذ آخر تحديث أقل من دقيقة
                (عادةً دفعة جديدة كل 3 إلى 8 ثوانٍ).</span>
            </li>
            <li>
              <span class="chk-dot" id="chk-pass"></span>
              <span>نسبة القبول بين <strong>75% و95%</strong>
                (هذا نطاق ممتاز جدًا لنموذج معلم محلي).</span>
            </li>
            <li>
              <span class="chk-dot" id="chk-samples"></span>
              <span>الترجمات العربية الظاهرة في المعاينة الحيّة طبيعية،
                واضحة، ومكتملة بدون خلط أحرف.</span>
            </li>
          </ul>
        </div>

        <div class="guide-box">
          <h3>2. هل وجود «دفعات مرفوضة» يعني فيه مشكلة؟</h3>
          <p><strong>لا أبدًا!</strong> وجود <strong>5% إلى 20%</strong> من الدفعات المرفوضة أمر طبيعي وصحي جدًا.</p>
          <p>السبب أن الفلتر الصارم يرفض أي دفعة فيها سطر ناقص، معرّف مكرر،
            كلمة لاتينية متسرّبة، أو بتر غير طبيعي حتى تبقى بيانات تدريب نموذجك نظيفة جدًا.</p>
          <p>كل دفعة مرفوضة تُحفظ تلقائيًا في <code dir="ltr">rejected.jsonl</code> وتتحول لاحقًا إلى
            <strong>بيانات مجانية لمرحلة DPO</strong> لتعليم النموذج تجنب تلك الأخطاء!</p>
        </div>

        <div class="guide-box full">
          <h3>3. شرح رموز الرفض</h3>
          <div class="codes-grid">
            <div class="code-item">
              <code>duplicate_id</code>
              <div>المعلم كرّر نفس رقم السطر أكثر من مرة، فيُرفض حتى لا تتشوه المزامنة.</div>
            </div>
            <div class="code-item">
              <code>missing_id</code>
              <div>المعلم نسي ترجمة أحد الأسطر المطلوبة في الدفعة.</div>
            </div>
            <div class="code-item">
              <code>latin_leak / latin_word_leak</code>
              <div>بقيت كلمة إنجليزية/لاتينية داخل الترجمة العربية بدلاً من تعريبها أو نقلها بحروف عربية.</div>
            </div>
            <div class="code-item">
              <code>truncation / suspicious_truncation</code>
              <div>الترجمة أقصر بكثير من النص الأصلي، ما يدل على اختصار أو بتر جزء من المعنى.</div>
            </div>
            <div class="code-item">
              <code>persian_char / persian_letter_leak</code>
              <div>ظهر حرف فارسي أو أردي (مثل پ / چ / ژ / گ) بدل الحروف العربية القياسية.</div>
            </div>
            <div class="code-item">
              <code>src_mismatch / unanchored_src</code>
              <div>بداية نص المصدر التي أعادها النموذج لا تطابق السطر الأصلي المتوقع.</div>
            </div>
            <div class="code-item">
              <code>wrong_order / order_mismatch</code>
              <div>أُعيدت الأسطر بترتيب مختلف عن ترتيب الإدخال.</div>
            </div>
            <div class="code-item">
              <code>invalid_json / malformed_json</code>
              <div>المخرجات لم تكن بصيغة JSON سليمة يمكن قراءتها برمجيًا.</div>
            </div>
          </div>
        </div>

        <div class="guide-box">
          <h3>4. متى أتدخل أو أوقف؟</h3>
          <ul class="guide-checks">
            <li>
              <span class="chk-dot err"></span>
              <span>إذا توقف آخر تحديث لأكثر من <strong>5 دقائق</strong>
                مع اختفاء عملية <code dir="ltr">llama-server</code>.</span>
            </li>
            <li>
              <span class="chk-dot warn"></span>
              <span>إذا هبطت نسبة القبول تحت <strong>50%</strong> لفترة متواصلة.</span>
            </li>
            <li>
              <span class="chk-dot err"></span>
              <span>إذا ظهر <code dir="ltr">out of memory</code>
                أو خطأ CUDA في السجل المباشر بالأسفل.</span>
            </li>
          </ul>
          <p style="margin-top:8px;color:var(--ok);">
            <strong>اطمئن:</strong> التقطير يحفظ كل دفعة فور اكتمالها!
            إذا أوقفته يمكنك استئنافه من نفس النقطة تمامًا بأمان دون فقدان ما أُنجز.
          </p>
        </div>

        <div class="guide-box">
          <h3>5. ماذا بعد 100%؟</h3>
          <p>بمجرد وصول الشريط إلى <strong>100%</strong> وتحديث الحالة إلى <strong>مكتمل</strong>،
            تكون بيانات التدريب جاهزة للخطوات التالية:</p>
          <div class="pipeline">
            <span class="pipe-step">WSL2</span>
            <span class="pipe-arrow">←</span>
            <span class="pipe-step">Heretic</span>
            <span class="pipe-arrow">←</span>
            <span class="pipe-step">BF16 LoRA SFT</span>
            <span class="pipe-arrow">←</span>
            <span class="pipe-step">GGUF + imatrix</span>
          </div>
        </div>
      </div>
    </section>

    <!-- Hero Progress Card -->
    <section class="card" data-card="progress">
      <div class="card-head">
        <div class="card-title">
          <span>التقدّم الإجمالي للتقطير</span>
          <button class="info-badge" type="button" data-help="help-progress" title="اشرح هذه البطاقة">؟</button>
        </div>
        <div class="chip-row">
          <span class="chip">المعلم: <strong id="meta-teacher" class="mono">—</strong></span>
          <span class="chip">التوازي: <strong id="meta-parallel">—</strong></span>
          <span class="chip">آخر دفعة: <strong id="meta-latest-batch" class="mono">—</strong></span>
        </div>
      </div>
      <div id="help-progress" class="inline-help">
        يعرض نسبة الدفعات التي انتهت (الصالحة باللون الأخضر + المرفوضة باللون الكهرماني) من إجمالي الدفعات المطلوبة
        في <code dir="ltr">pilot_sources.jsonl</code>. كل دفعة تُحفظ فورًا ولا يضيع شيء عند الإيقاف.
      </div>
      <div class="hero-top">
        <div>
          <span id="hero-pct" class="hero-pct">0.0%</span>
          <span id="hero-frac" class="hero-frac">0 / 0 دفعة</span>
        </div>
        <div class="chip-row">
          <span class="chip">أسطر مترجمة: <strong id="hero-cues">0</strong></span>
          <span class="chip">دفعات ASR: <strong id="hero-asr">0</strong></span>
          <span id="partial-chip" class="chip" style="display:none;">
            تخطي سطر قيد الكتابة: <strong id="hero-partial">0</strong>
          </span>
        </div>
      </div>
      <div class="progress-track" aria-label="شريط التقدّم">
        <div id="bar-valid" class="progress-valid" style="width:0%"></div>
        <div id="bar-rejected" class="progress-rejected" style="width:0%"></div>
      </div>
      <div class="legend">
        <div class="legend-items">
          <span>
            <span class="legend-dot" style="background:var(--ok)"></span>
            صالحة للتدريب: <strong id="legend-valid">0</strong>
          </span>
          <span>
            <span class="legend-dot" style="background:var(--warn)"></span>
            مرفوضة (مخزنة لـ DPO): <strong id="legend-rejected">0</strong>
          </span>
          <span>
            <span class="legend-dot" style="background:var(--surface-3);border:1px solid var(--line)"></span>
            متبقية: <strong id="legend-rem">0</strong>
          </span>
        </div>
        <span id="last-updated-text">آخر تحديث: —</span>
      </div>
    </section>

    <!-- KPI Cards -->
    <section class="kpi-grid">
      <div class="card" data-card="kpi-pass">
        <div class="card-head">
          <div class="card-title">
            <span>نسبة القبول</span>
            <button class="info-badge" type="button" data-help="help-pass" title="اشرح هذه البطاقة">؟</button>
          </div>
        </div>
        <div id="help-pass" class="inline-help">
          نسبة الدفعات التي اجتازت جميع فحوصات الجودة الصارمة.
          بين 75% و95% ممتاز جدًا؛ أقل من 70% يستحق المراجعة، وأقل من 50% يعني وجود مشكلة.
        </div>
        <div id="kpi-pass-rate" class="kpi-value ok">—</div>
        <div id="kpi-pass-detail" class="kpi-detail">في انتظار البيانات</div>
      </div>

      <div class="card" data-card="kpi-speed">
        <div class="card-head">
          <div class="card-title">
            <span>السرعة والوقت المتبقي</span>
            <button class="info-badge" type="button" data-help="help-speed" title="اشرح هذه البطاقة">؟</button>
          </div>
        </div>
        <div id="help-speed" class="inline-help">
          عدد الدفعات المنجزة في الدقيقة بناءً على آخر سطور السجل أو نمو الملف الحيّ،
          مع تقدير تقريبي للوقت المتبقي لإنهاء 100% من الدفعات.
        </div>
        <div id="kpi-speed" class="kpi-value accent">—</div>
        <div id="kpi-eta" class="kpi-detail">الوقت المتبقي: —</div>
      </div>

      <div class="card" data-card="kpi-cues">
        <div class="card-head">
          <div class="card-title">
            <span>حجم البيانات الصالحة</span>
            <button class="info-badge" type="button" data-help="help-cues" title="اشرح هذه البطاقة">؟</button>
          </div>
        </div>
        <div id="help-cues" class="inline-help">
          إجمالي أسطر الترجمة العربية الصالحة المحفوظة فعليًا
          في <code dir="ltr">train_sft.jsonl</code> والجاهزة لتدريب النموذج في المرحلة القادمة.
        </div>
        <div id="kpi-cues" class="kpi-value">0</div>
        <div id="kpi-cues-detail" class="kpi-detail">سطر ترجمة عربي صالح</div>
      </div>

      <div class="card" data-card="kpi-engine">
        <div class="card-head">
          <div class="card-title">
            <span>حالة محرك الاستدلال</span>
            <button class="info-badge" type="button" data-help="help-engine" title="اشرح هذه البطاقة">؟</button>
          </div>
        </div>
        <div id="help-engine" class="inline-help">
          يتحقق مباشرةً مما إذا كانت عملية <code dir="ltr">llama-server.exe</code> تعمل على الجهاز
          وكم ثانية مضت منذ آخر كتابة جديدة في ملفات التقطير.
        </div>
        <div id="kpi-engine" class="kpi-value">—</div>
        <div id="kpi-engine-detail" class="kpi-detail">آخر كتابة: —</div>
      </div>
    </section>

    <!-- Main 2-column grid -->
    <section class="main-grid">
      <div class="card" data-card="languages">
        <div class="card-head">
          <div class="card-title">
            <span>توزيع اللغات</span>
            <button class="info-badge" type="button" data-help="help-languages" title="اشرح هذه البطاقة">؟</button>
          </div>
          <span class="card-sub">أزواج اللغات</span>
        </div>
        <div id="help-languages" class="inline-help">
          يُظهر تقدّم التقطير لكل لغة مصدر (الإنجليزية، اليابانية، الكورية، وغيرها)
          مقارنةً بعددها المستهدف في ملف المصادر حتى تتأكد من توازن التغطية.
        </div>
        <div id="languages-list" class="bar-list">
          <div class="empty">جارٍ قراءة توزيع اللغات...</div>
        </div>
      </div>

      <div class="card" data-card="issues">
        <div class="card-head">
          <div class="card-title">
            <span>أسباب الرفض وآخر المرفوضات</span>
            <button class="info-badge" type="button" data-help="help-issues" title="اشرح هذه البطاقة">؟</button>
          </div>
          <span id="issues-total-sub" class="card-sub">0 دفعة مرفوضة</span>
        </div>
        <div id="help-issues" class="inline-help">
          تصنيف الأخطاء التي اكتشفها الفلتر الصارم في الدفعات المرفوضة.
          تذكّر: نسبة رفض بين 5% و20% صحية وتمنحك بيانات ثمينة لتدريب DPO لاحقًا.
        </div>
        <div id="issues-list" class="bar-list">
          <div class="empty">لا توجد دفعات مرفوضة حتى الآن.</div>
        </div>
        <div id="latest-rejected" class="rejected-list" style="display:none;"></div>
      </div>
    </section>

    <!-- Live translation preview -->
    <section class="card" data-card="samples">
      <div class="card-head">
        <div class="card-title">
          <span>معاينة حيّة للترجمات العربية</span>
          <button class="info-badge" type="button" data-help="help-samples" title="اشرح هذه البطاقة">؟</button>
        </div>
        <div id="sample-meta" class="sample-meta"></div>
      </div>
      <div id="help-samples" class="inline-help">
        أحدث 8 أسطر مترجمة من آخر دفعة صالحة مكتملة.
        استخدمها للاطمئنان بصريًا أن الأسلوب طبيعي، الفصحى سلسة، ولا توجد أحرف فارسية أو كلمات لاتينية متسرّبة.
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th style="width:48px;text-align:center;">ID</th>
              <th style="width:46%;text-align:left;">النص الأصلي</th>
              <th>الترجمة (الهدف)</th>
            </tr>
          </thead>
          <tbody id="samples-body">
            <tr><td colspan="3" class="empty">في انتظار أول دفعة مكتملة...</td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- Live log -->
    <section class="card" data-card="log">
      <div class="card-head">
        <div class="card-title">
          <span>السجل المباشر
            (<code dir="ltr" style="font-family:var(--mono);font-size:13px;">distill.log</code>)</span>
          <button class="info-badge" type="button" data-help="help-log" title="اشرح هذه البطاقة">؟</button>
        </div>
        <span class="card-sub">آخر 30 سطرًا</span>
      </div>
      <div id="help-log" class="inline-help">
        آخر 30 سطرًا من سجل التقطير الحيّ.
        السطور الخضراء تعرض التقدّم والسرعة، والسطور الحمراء (إن ظهرت) تنبّهك لأي خطأ مثل نفاد الذاكرة.
      </div>
      <div id="log-box" class="log-box">جارٍ قراءة السجل...</div>
    </section>
    </div>

    <!-- ==================== TAB 2: PHASE 2 (TRAINING & GGUF) ==================== -->
    <div id="panel-phase2" class="tab-panel" role="tabpanel" aria-labelledby="tab-btn-phase2">
      <div id="p2-alert-banner" class="alert-banner" role="alert">
        <div>
          <span id="p2-alert-title" class="alert-title">تنبيه</span>
          <span id="p2-alert-text"></span>
        </div>
      </div>

      <!-- Phase 2 Interactive Arabic Guide -->
      <section id="p2-guide-panel" class="card guide-panel" aria-label="دليل مراقبة المرحلة 2">
        <div class="guide-header">
          <h2>؟ اشرح لي ما أراه — دليل المرحلة 2 (التدريب والتصدير)</h2>
          <button id="p2-guide-close" type="button">إغلاق الدليل</button>
        </div>
        <div class="guide-grid">
          <div class="guide-box">
            <h3>1. كيف أعرف أن التدريب يشتغل صح؟</h3>
            <ul class="guide-checks">
              <li>
                <span class="chk-dot" id="p2-chk-loss"></span>
                <span><strong>Train Loss:</strong> يبدأ عاليًا (~13–15 في Gemma 4)
                  ثم ينزل تدريجيًا نحو <code dir="ltr">&lt; 1.5</code>.</span>
              </li>
              <li>
                <span class="chk-dot" id="p2-chk-eval"></span>
                <span><strong>Eval Loss:</strong> قريب من <em>Train Loss</em> ولا يقفز للأعلى
                  — هذا يعني أن النموذج يتعلّم بدون <strong>Overfitting</strong>.</span>
              </li>
              <li>
                <span class="chk-dot" id="p2-chk-gpu"></span>
                <span><strong>RTX 4090:</strong> VRAM ثابت تقريبًا (~16–18 GB أثناء LoRA)
                  وحرارة طبيعية <code dir="ltr">&lt; 82°C</code>.</span>
              </li>
              <li>
                <span class="chk-dot" id="p2-chk-mask"></span>
                <span><strong>فحص الـ Masking:</strong> علامة ✓ تعني أن التدريب يتعلّم الردود العربية
                  فقط (<code dir="ltr">assistant JSON</code>) بدون حفظ الـ Prompt.</span>
              </li>
            </ul>
          </div>

          <div class="guide-box">
            <h3>2. متى أتدخل؟</h3>
            <ul class="guide-checks">
              <li>
                <span class="chk-dot err"></span>
                <span>ظهور <code dir="ltr">CUDA OOM</code> (نفاد ذاكرة الكرت) في السجل المباشر.</span>
              </li>
              <li>
                <span class="chk-dot err"></span>
                <span>ظهور <code dir="ltr">NaN loss</code> — يعني عدم استقرار التدريب ويستدعي خفض LR.</span>
              </li>
              <li>
                <span class="chk-dot warn"></span>
                <span>حرارة كرت الشاشة فوق <code dir="ltr">85°C</code> لفترة مستمرة.</span>
              </li>
              <li>
                <span class="chk-dot err"></span>
                <span>توقف اللوق لأكثر من <strong>15 دقيقة</strong> مع GPU بنسبة <code dir="ltr">0%</code>.</span>
              </li>
            </ul>
          </div>

          <div class="guide-box full">
            <h3>3. وش معنى المراحل الخمس؟</h3>
            <div class="codes-grid">
              <div class="code-item">
                <code>1. WSL2 + llama.cpp</code>
                <div>تجهيز بيئة Linux السريعة (PyTorch + Unsloth) وبناء أدوات التحويل والتكميم.</div>
              </div>
              <div class="code-item">
                <code>2. Heretic &amp; KL Divergence</code>
                <div>إزالة الرفض المفرط قبل التدريب مع إبقاء
                  <strong>KL Divergence</strong> منخفضًا حتى لا ينحرف أسلوب النموذج.</div>
              </div>
              <div class="code-item">
                <code>3. BF16 LoRA SFT</code>
                <div>تدريب محوّلات LoRA بدقة BF16 على بيانات التقطير النظيفة
                  مع إخفاء الـ Prompt (Response-only Masking).</div>
              </div>
              <div class="code-item">
                <code>4. GGUF + imatrix</code>
                <div>دمج الأوزان وتحويلها لصيغة Subloc وتكميمها
                  بمصفوفة أهمية متعددة اللغات للحفاظ على جودة العربية.</div>
              </div>
              <div class="code-item">
                <code>5. التقييم المقارن</code>
                <div>اختبار النموذج الجديد وجهًا لوجه ضد النموذج الأساسي
                  داخل Subloc على أسطر تقييم محجوبة لم يرها أبدًا.</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- 5-Stage Stepper Card -->
      <section class="card" data-card="p2-stepper">
        <div class="card-head">
          <div class="card-title">
            <span>مراحل البناء والتدريب (المرحلة 2)</span>
            <button class="info-badge" type="button" data-help="p2-help-stepper" title="اشرح هذه البطاقة">؟</button>
          </div>
          <div class="chip-row">
            <span class="chip">المرحلة النشطة: <strong id="p2-active-stage-chip">—</strong></span>
            <span class="chip">آخر تحديث: <strong id="p2-last-updated">—</strong></span>
          </div>
        </div>
        <div id="p2-help-stepper" class="inline-help">
          مسار المرحلة 2 من 5 خطوات متتالية: تجهيز WSL2 ← إزالة الرفض (Heretic)
          ← تدريب SFT ← تكميم GGUF مع imatrix ← التقييم المقارن داخل Subloc.
          تتحدث الحالة تلقائيًا من <code dir="ltr">phase2_status.json</code> وملفات السجل.
        </div>
        <div id="p2-stepper" class="stepper"></div>
      </section>

      <!-- Phase 2 KPI Cards -->
      <section class="kpi-grid">
        <div class="card" data-card="p2-kpi-state">
          <div class="card-head">
            <div class="card-title">
              <span>حالة المرحلة</span>
              <button class="info-badge" type="button" data-help="p2-help-state" title="اشرح هذه البطاقة">؟</button>
            </div>
          </div>
          <div id="p2-help-state" class="inline-help">
            ملخص الحالة الحالية للمرحلة 2 اعتمادًا على حداثة السجلات، نشاط GPU، وفحص أخطاء OOM وNaN والحرارة.
          </div>
          <div id="p2-kpi-state" class="kpi-value">—</div>
          <div id="p2-kpi-state-detail" class="kpi-detail">في انتظار بدء المرحلة 2</div>
        </div>

        <div class="card" data-card="p2-kpi-gpu">
          <div class="card-head">
            <div class="card-title">
              <span>كرت الشاشة RTX 4090</span>
              <button class="info-badge" type="button" data-help="p2-help-gpu" title="اشرح هذه البطاقة">؟</button>
            </div>
          </div>
          <div id="p2-help-gpu" class="inline-help">
            قراءة مباشرة من <code dir="ltr">nvidia-smi</code>: الذاكرة المستخدمة (VRAM)،
            نسبة الانشغال، الحرارة (الطبيعي &lt; 82°C)، والطاقة.
          </div>
          <div id="p2-kpi-gpu" class="kpi-value accent">—</div>
          <div id="p2-kpi-gpu-detail" class="kpi-detail">جارٍ قراءة بيانات كرت الشاشة...</div>
          <div class="mini-bar-track"><div id="p2-vram-bar" class="mini-bar-fill" style="width:0%"></div></div>
          <div id="p2-gpu-chips" class="gpu-stats-row"></div>
        </div>

        <div class="card" data-card="p2-kpi-train">
          <div class="card-head">
            <div class="card-title">
              <span>تقدم التدريب</span>
              <button class="info-badge" type="button" data-help="p2-help-train" title="اشرح هذه البطاقة">؟</button>
            </div>
          </div>
          <div id="p2-help-train" class="inline-help">
            الخطوة الحالية (Step) من إجمالي خطوات التدريب، رقم الدورة (Epoch)،
            والوقت المتبقي المأخوذ مباشرةً من شريط التقدم في <code dir="ltr">train_sft.log</code>.
          </div>
          <div id="p2-kpi-step" class="kpi-value">—</div>
          <div id="p2-kpi-step-detail" class="kpi-detail">في انتظار بدء تدريب SFT</div>
          <div class="mini-bar-track"><div id="p2-step-bar" class="mini-bar-fill ok" style="width:0%"></div></div>
        </div>

        <div class="card" data-card="p2-kpi-loss">
          <div class="card-head">
            <div class="card-title">
              <span>خسارة التدريب</span>
              <button class="info-badge" type="button" data-help="p2-help-loss" title="اشرح هذه البطاقة">؟</button>
            </div>
          </div>
          <div id="p2-help-loss" class="inline-help">
            قيمة <strong>Train Loss</strong> و<strong>Eval Loss</strong> ومعدل التعلّم (LR)
            مع نتيجة فحص <strong>Masking</strong> للعينة 0 (يجب أن يكون ✓ قبل بداية التعلّم).
          </div>
          <div id="p2-kpi-loss" class="kpi-value accent">—</div>
          <div id="p2-kpi-loss-detail" class="kpi-detail">Eval Loss: —</div>
          <div id="p2-mask-badge" class="mask-badge">فحص Masking: في الانتظار</div>
        </div>
      </section>

      <!-- Live SVG Loss Curve Chart -->
      <section class="card" data-card="p2-chart">
        <div class="card-head">
          <div class="card-title">
            <span>منحنى خسارة التدريب (Loss Curve)</span>
            <button class="info-badge" type="button" data-help="p2-help-chart" title="اشرح هذه البطاقة">؟</button>
          </div>
          <div class="chart-legend">
            <span><span class="chart-swatch" style="background:var(--accent)"></span>Train Loss</span>
            <span><span class="chart-swatch" style="background:var(--ok)"></span>Eval Loss</span>
            <span id="p2-chart-points" class="card-sub">0 نقطة</span>
          </div>
        </div>
        <div id="p2-help-chart" class="inline-help">
          الخط الأصفر هو خطأ التدريب (<code dir="ltr">train_loss</code>)
          والأخضر هو خطأ التقييم على بيانات لم يرها النموذج (<code dir="ltr">eval_loss</code>).
          المنحنى الصحي ينزل بسلاسة ويتقارب الخطان معًا بدون ارتفاع مفاجئ في الأخضر.
        </div>
        <div id="p2-loss-chart" class="chart-wrap">
          <div class="empty">في انتظار تسجيل أول نقاط خسارة في train_sft.log...</div>
        </div>
      </section>

      <!-- Bottom 2-column grid: GGUF outputs + Live Stage Log -->
      <section class="main-grid">
        <div class="card" data-card="p2-gguf">
          <div class="card-head">
            <div class="card-title">
              <span>ملفات GGUF الناتجة والتقييم</span>
              <button class="info-badge" type="button" data-help="p2-help-gguf" title="اشرح هذه البطاقة">؟</button>
            </div>
            <span id="p2-gguf-count" class="card-sub">0 ملف</span>
          </div>
          <div id="p2-help-gguf" class="inline-help">
            يعرض نماذج GGUF الجاهزة في <code dir="ltr">Finetune/outputs/</code>
            (مثل <code dir="ltr">Q4_K_M</code> و<code dir="ltr">Q6_K</code>) مع حجمها وجاهزيتها،
            وملخص تقرير التقييم المقارن فور انتهائه.
          </div>
          <div id="p2-gguf-list" class="gguf-list">
            <div class="empty">لم يتم تصدير ملفات GGUF بعد.</div>
          </div>
          <div id="p2-eval-wrap" class="eval-preview" style="display:none;">
            <div class="card-sub" style="margin-bottom:6px;">
              ملخص التقييم المقارن (<code dir="ltr">pilot_eval_report.md</code> — أول 40 سطرًا)
            </div>
            <div id="p2-eval-box" class="eval-box"></div>
          </div>
        </div>

        <div class="card" data-card="p2-log">
          <div class="card-head">
            <div class="card-title">
              <span>السجل المباشر للمرحلة
                (<code id="p2-log-name" dir="ltr" style="font-family:var(--mono);font-size:13px;">—</code>)</span>
              <button class="info-badge" type="button" data-help="p2-help-log" title="اشرح هذه البطاقة">؟</button>
            </div>
            <span class="card-sub">آخر 35 سطرًا</span>
          </div>
          <div id="p2-help-log" class="inline-help">
            آخر 35 سطرًا من سجل المرحلة النشطة بعد تنظيف تحديثات <code dir="ltr">tqdm</code> لتظهر بوضوح.
            السطور الحمراء تنبّه لأخطاء مثل <code dir="ltr">OOM</code>
            أو <code dir="ltr">NaN</code> أو <code dir="ltr">Traceback</code>.
          </div>
          <div id="p2-log-box" class="log-box">لا توجد سجلات للمرحلة 2 حتى الآن.</div>
        </div>
      </section>
    </div>
  </main>

  <footer>
    <span>وضع القراءة فقط 100% — لا يعدّل أو يقفل أي ملف أثناء عمل
      <code dir="ltr">distill_local.py</code> أو التدريب</span>
    <span>يعمل محليًا على <code dir="ltr">127.0.0.1</code> بدون اتصال خارجي</span>
  </footer>

<script>
(() => {
  const POLL_MS = 3000;
  const SVG_NS = "http://www.w3.org/2000/svg";
  let paused = false;
  let timer = null;
  let guideOpen = false;
  let activeTab = "phase1";
  let userPickedTab = false;
  let lastData = null;

  const $ = (id) => document.getElementById(id);

  function fmtInt(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
    return Number(n).toLocaleString("en-US");
  }

  function fmtAge(sec) {
    if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return "—";
    const s = Math.max(0, Math.round(Number(sec)));
    if (s < 5) return "الآن";
    if (s < 60) return `منذ ${s} ثانية`;
    const m = Math.floor(s / 60);
    const rem = s % 60;
    if (m < 60) return rem > 0 ? `منذ ${m} د و ${rem} ث` : `منذ ${m} دقيقة`;
    const h = Math.floor(m / 60);
    return `منذ ${h} س و ${m % 60} د`;
  }

  function fmtEta(mins) {
    if (mins === null || mins === undefined || Number.isNaN(Number(mins))) return "—";
    const m = Math.max(0, Number(mins));
    if (m <= 0) return "اكتمل";
    if (m < 1) return "أقل من دقيقة";
    if (m < 60) return `≈ ${Math.round(m)} دقيقة`;
    const h = Math.floor(m / 60);
    const rm = Math.round(m % 60);
    return rm > 0 ? `≈ ${h} ساعة و ${rm} دقيقة` : `≈ ${h} ساعة`;
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach((k) => node.setAttribute(k, String(attrs[k])));
    }
    return node;
  }

  function syncTopHealthPill() {
    if (!lastData) return;
    const p1 = lastData.health || {};
    const p2 = (lastData.phase2 || {}).health || {};
    const h = activeTab === "phase2" ? p2 : p1;
    $("health-pill").className = `status-pill ${h.status || "idle"}`;
    $("health-label").textContent = h.label_ar || "غير معروف";
  }

  function setTab(tab, byUser) {
    if (byUser) userPickedTab = true;
    activeTab = tab === "phase2" ? "phase2" : "phase1";
    const isP2 = activeTab === "phase2";

    $("tab-btn-phase1").classList.toggle("active", !isP2);
    $("tab-btn-phase1").setAttribute("aria-selected", String(!isP2));
    $("panel-phase1").classList.toggle("active", !isP2);

    $("tab-btn-phase2").classList.toggle("active", isP2);
    $("tab-btn-phase2").setAttribute("aria-selected", String(isP2));
    $("panel-phase2").classList.toggle("active", isP2);

    syncTopHealthPill();
    applyGuideState();
  }

  function applyGuideState() {
    const p1Panel = $("guide-panel");
    const p2Panel = $("p2-guide-panel");
    p1Panel.classList.toggle("open", guideOpen && activeTab === "phase1");
    p2Panel.classList.toggle("open", guideOpen && activeTab === "phase2");
    $("guide-toggle").classList.toggle("active", guideOpen);
    $("guide-toggle").setAttribute("aria-expanded", String(guideOpen));

    const activePanel = activeTab === "phase2" ? $("panel-phase2") : $("panel-phase1");
    document.querySelectorAll(".inline-help").forEach((box) => {
      box.classList.toggle("open", guideOpen && activePanel.contains(box));
    });
    document.querySelectorAll(".info-badge").forEach((btn) => {
      btn.classList.toggle("active", guideOpen && activePanel.contains(btn));
    });
  }

  function toggleGuide(forceState) {
    guideOpen = typeof forceState === "boolean" ? forceState : !guideOpen;
    applyGuideState();
  }

  $("tab-btn-phase1").addEventListener("click", () => setTab("phase1", true));
  $("tab-btn-phase2").addEventListener("click", () => setTab("phase2", true));
  $("guide-toggle").addEventListener("click", () => toggleGuide());
  $("guide-close").addEventListener("click", () => toggleGuide(false));
  $("p2-guide-close").addEventListener("click", () => toggleGuide(false));

  document.querySelectorAll(".info-badge").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("data-help");
      const box = targetId ? $(targetId) : null;
      if (!box) return;
      const willOpen = !box.classList.contains("open");
      box.classList.toggle("open", willOpen);
      btn.classList.toggle("active", willOpen);
    });
  });

  $("pause-btn").addEventListener("click", () => {
    paused = !paused;
    $("pause-btn").textContent = paused ? "استئناف التحديث" : "إيقاف التحديث مؤقتًا";
    $("refresh-meta").textContent = paused ? "التحديث متوقف مؤقتًا" : "تحديث تلقائي كل 3 ثوانٍ";
    if (!paused) fetchStatus();
  });

  $("refresh-btn").addEventListener("click", () => fetchStatus());

  function updateGuideChecks(data) {
    const health = data.health || {};
    const prog = data.progress || {};
    const timing = data.timing || {};
    const samples = data.samples || [];

    const setDot = (id, state) => {
      const node = $(id);
      if (!node) return;
      node.className = "chk-dot" + (state ? " " + state : "");
    };

    const engineDot = health.llama_running || health.status === "completed"
      ? "ok"
      : health.status === "healthy" ? "warn" : "err";
    setDot("chk-engine", engineDot);
    const age = timing.seconds_since_update;
    const freshState = age !== null && age < 60
      ? "ok"
      : age !== null && age <= 180
        ? "warn"
        : health.status === "completed" ? "ok" : "err";
    setDot("chk-fresh", freshState);
    const pr = prog.pass_rate_pct;
    setDot("chk-pass", pr === null ? "" : pr >= 75 ? "ok" : pr >= 50 ? "warn" : "err");
    setDot("chk-samples", samples.length > 0 ? "ok" : "");
  }

  function renderLossChart(lossHist, evalHist) {
    const container = $("p2-loss-chart");
    container.textContent = "";
    const ptsT = Array.isArray(lossHist) ? lossHist : [];
    const ptsE = Array.isArray(evalHist) ? evalHist : [];
    $("p2-chart-points").textContent = `${fmtInt(ptsT.length)} train • ${fmtInt(ptsE.length)} eval`;

    const allPts = ptsT.concat(ptsE);
    if (!allPts.length) {
      container.appendChild(el("div", "empty", "في انتظار تسجيل أول نقاط خسارة في train_sft.log..."));
      return;
    }

    const W = 780;
    const H = 220;
    const padL = 52;
    const padR = 18;
    const padT = 18;
    const padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const xs = allPts.map((p) => Number(p.step));
    const ys = allPts.map((p) => Number(p.loss));
    let minX = Math.min(...xs);
    let maxX = Math.max(...xs);
    if (minX === maxX) {
      minX = Math.max(0, minX - 1);
      maxX = maxX + 1;
    }
    let minY = Math.min(...ys);
    let maxY = Math.max(...ys);
    if (minY === maxY) {
      minY = Math.max(0, minY - 0.5);
      maxY = maxY + 0.5;
    } else {
      const margin = (maxY - minY) * 0.1;
      minY = Math.max(0, minY - margin);
      maxY = maxY + margin;
    }

    const xOf = (v) => padL + ((v - minX) / (maxX - minX)) * plotW;
    const yOf = (v) => padT + (1 - (v - minY) / (maxY - minY)) * plotH;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${W} ${H}`,
      class: "chart-svg",
      role: "img",
      "aria-label": "منحنى خسارة التدريب والتقييم",
    });

    // Horizontal grid lines + Y labels
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const yVal = maxY - frac * (maxY - minY);
      const yPos = padT + frac * plotH;
      svg.appendChild(svgEl("line", {
        x1: padL, y1: yPos.toFixed(1), x2: W - padR, y2: yPos.toFixed(1),
        stroke: "#2b2f35", "stroke-width": 1, "stroke-dasharray": i === ticks ? "" : "3,4",
      }));
      const lbl = svgEl("text", {
        x: padL - 8, y: (yPos + 4).toFixed(1),
        fill: "#8a9098", "font-size": 11, "text-anchor": "end",
        "font-family": "IBM Plex Mono, Consolas, monospace",
      });
      lbl.textContent = yVal.toFixed(yVal >= 10 ? 1 : 2);
      svg.appendChild(lbl);
    }

    // X axis min / mid / max labels
    const xTicks = [minX, Math.round((minX + maxX) / 2), maxX];
    const seenX = new Set();
    xTicks.forEach((xv) => {
      if (seenX.has(xv)) return;
      seenX.add(xv);
      const xPos = xOf(xv);
      const lbl = svgEl("text", {
        x: xPos.toFixed(1), y: H - 8,
        fill: "#8a9098", "font-size": 11, "text-anchor": "middle",
        "font-family": "IBM Plex Mono, Consolas, monospace",
      });
      lbl.textContent = `step ${Math.round(xv)}`;
      svg.appendChild(lbl);
    });

    const buildPath = (pts) => pts.map((p, idx) =>
      `${idx === 0 ? "M" : "L"} ${xOf(Number(p.step)).toFixed(1)} ${yOf(Number(p.loss)).toFixed(1)}`
    ).join(" ");

    if (ptsT.length >= 2) {
      svg.appendChild(svgEl("path", {
        d: buildPath(ptsT), fill: "none", stroke: "#f5c542",
        "stroke-width": 2.4, "stroke-linejoin": "round", "stroke-linecap": "round",
      }));
    }
    if (ptsT.length >= 1) {
      const lastT = ptsT[ptsT.length - 1];
      svg.appendChild(svgEl("circle", {
        cx: xOf(Number(lastT.step)).toFixed(1),
        cy: yOf(Number(lastT.loss)).toFixed(1),
        r: 4, fill: "#f5c542", stroke: "#0d0e10", "stroke-width": 1.5,
      }));
    }

    if (ptsE.length >= 2) {
      svg.appendChild(svgEl("path", {
        d: buildPath(ptsE), fill: "none", stroke: "#5cc489",
        "stroke-width": 2.2, "stroke-linejoin": "round", "stroke-linecap": "round",
      }));
    }
    ptsE.forEach((pe) => {
      svg.appendChild(svgEl("circle", {
        cx: xOf(Number(pe.step)).toFixed(1),
        cy: yOf(Number(pe.loss)).toFixed(1),
        r: 3.6, fill: "#5cc489", stroke: "#0d0e10", "stroke-width": 1.4,
      }));
    });

    container.appendChild(svg);
  }

  function renderPhase2(p2) {
    const h = p2.health || {};
    const stages = p2.stages || [];
    const gpu = p2.gpu || null;
    const tr = p2.training || {};
    const timing = p2.timing || {};
    const ggufs = p2.gguf_files || [];
    const evalRep = p2.eval_report || {};
    const log = p2.log || {};

    $("tab-dot-phase2").className = `tab-dot ${h.status || ""}`;

    // Alert banner
    const banner = $("p2-alert-banner");
    if (h.status === "warning" || h.status === "stalled" || h.status === "completed") {
      const mod = h.status === "stalled" ? " err" : h.status === "completed" ? " ok" : "";
      banner.className = "alert-banner visible" + mod;
      const prefix = h.status === "completed"
        ? "اكتملت المرحلة 2: "
        : h.status === "stalled" ? "تحذير توقّف: " : "تنبيه: ";
      $("p2-alert-title").textContent = prefix;
      $("p2-alert-text").textContent = h.reason_ar || "";
    } else {
      banner.className = "alert-banner";
    }

    // Active stage label + last update
    const stageNames = {
      setup: "1/5 إعداد WSL2",
      heretic: "2/5 Heretic",
      sft: "3/5 BF16 LoRA SFT",
      export: "4/5 GGUF + imatrix",
      eval: "5/5 التقييم",
      done: "مكتمل (5/5)",
      idle: "في الانتظار",
    };
    $("p2-active-stage-chip").textContent = stageNames[p2.active_stage] || p2.active_stage || "—";
    $("p2-last-updated").textContent = fmtAge(timing.seconds_since_update);

    // 5-Stage Stepper
    const stepper = $("p2-stepper");
    stepper.textContent = "";
    stages.forEach((st) => {
      const node = el("div", `step-node ${st.state || "waiting"}`);
      const head = el("div", "step-head");
      const iconChar = st.state === "done" ? "✓" : st.state === "active" ? "●" : "○";
      head.appendChild(el("span", "step-icon", iconChar));
      head.appendChild(el("span", "step-idx", `Stage ${st.index}/5`));
      node.appendChild(head);
      node.appendChild(el("div", "step-title", st.label_ar || st.id));
      node.appendChild(el("div", "step-desc", st.desc_ar || ""));
      node.appendChild(el("div", "step-log-tag", st.log_name || ""));
      stepper.appendChild(node);
    });

    // KPI 1: State
    const stateEl = $("p2-kpi-state");
    stateEl.textContent = h.label_ar || "في الانتظار";
    const stateCls = h.status === "running" ? "ok"
      : h.status === "completed" ? "accent"
        : h.status === "warning" ? "warn"
          : h.status === "stalled" ? "err" : "";
    stateEl.className = `kpi-value ${stateCls}`;
    $("p2-kpi-state-detail").textContent = h.reason_ar || "—";

    // KPI 2: GPU Telemetry
    const gpuEl = $("p2-kpi-gpu");
    const gpuChips = $("p2-gpu-chips");
    gpuChips.textContent = "";
    const vramBar = $("p2-vram-bar");
    if (gpu) {
      const used = Number(gpu.vram_used_gb || 0);
      const total = Number(gpu.vram_total_gb || 0);
      const util = gpu.util_pct !== null && gpu.util_pct !== undefined ? `${Number(gpu.util_pct).toFixed(0)}%` : "—";
      const temp = gpu.temp_c !== null && gpu.temp_c !== undefined ? Number(gpu.temp_c) : null;
      const power = gpu.power_w !== null && gpu.power_w !== undefined ? `${Number(gpu.power_w).toFixed(0)} W` : "—";
      gpuEl.textContent = `${used.toFixed(1)} / ${total.toFixed(1)} GB`;
      const gpuCls = temp !== null && temp >= 85 ? "err" : temp !== null && temp >= 80 ? "warn" : "accent";
      gpuEl.className = "kpi-value " + gpuCls;
      $("p2-kpi-gpu-detail").textContent = `${gpu.name || "GPU"} • VRAM ${Number(gpu.vram_pct || 0).toFixed(0)}%`;
      const vramPct = Number(gpu.vram_pct || 0);
      vramBar.style.width = `${Math.min(100, vramPct)}%`;
      vramBar.className = "mini-bar-fill " + (vramPct >= 95 ? "err" : vramPct >= 85 ? "warn" : "");
      gpuChips.appendChild(el("span", "gpu-stat", `GPU ${util}`));
      gpuChips.appendChild(el("span", "gpu-stat", temp !== null ? `${temp.toFixed(0)}°C` : "—°C"));
      gpuChips.appendChild(el("span", "gpu-stat", power));
    } else {
      gpuEl.textContent = "غير متاح";
      gpuEl.className = "kpi-value";
      $("p2-kpi-gpu-detail").textContent = "لم تتوفر قراءة nvidia-smi";
      vramBar.style.width = "0%";
    }

    // KPI 3: Training Progress
    const stepEl = $("p2-kpi-step");
    const stepBar = $("p2-step-bar");
    if (tr.step !== null && tr.step !== undefined && tr.total_steps) {
      stepEl.textContent = `${fmtInt(tr.step)} / ${fmtInt(tr.total_steps)}`;
      stepEl.className = "kpi-value ok";
      const epochTxt = tr.epoch !== null && tr.epoch !== undefined ? `Epoch ${Number(tr.epoch).toFixed(2)}` : "Epoch —";
      const etaTxt = tr.eta_text ? `ETA ${tr.eta_text}` : "ETA —";
      $("p2-kpi-step-detail").textContent = `${epochTxt} • ${etaTxt} • ${Number(tr.progress_pct || 0).toFixed(1)}%`;
      stepBar.style.width = `${Math.min(100, Number(tr.progress_pct || 0))}%`;
    } else if (tr.step !== null && tr.step !== undefined) {
      stepEl.textContent = `Step ${fmtInt(tr.step)}`;
      stepEl.className = "kpi-value ok";
      const epDetail = tr.epoch !== null && tr.epoch !== undefined
        ? `Epoch ${Number(tr.epoch).toFixed(2)}` : "جارٍ التدريب";
      $("p2-kpi-step-detail").textContent = epDetail;
      stepBar.style.width = "0%";
    } else {
      stepEl.textContent = "—";
      stepEl.className = "kpi-value";
      $("p2-kpi-step-detail").textContent = "في انتظار بدء تدريب SFT";
      stepBar.style.width = "0%";
    }

    // KPI 4: Training Loss & Masking Check
    const lossEl = $("p2-kpi-loss");
    if (tr.has_nan) {
      lossEl.textContent = "NaN!";
      lossEl.className = "kpi-value err";
    } else if (tr.latest_loss !== null && tr.latest_loss !== undefined) {
      lossEl.textContent = Number(tr.latest_loss).toFixed(3);
      lossEl.className = "kpi-value " + (Number(tr.latest_loss) <= 1.5 ? "ok" : "accent");
    } else {
      lossEl.textContent = "—";
      lossEl.className = "kpi-value";
    }
    const evalTxt = tr.latest_eval_loss !== null && tr.latest_eval_loss !== undefined
      ? Number(tr.latest_eval_loss).toFixed(3) : "—";
    const lrTxt = tr.learning_rate !== null && tr.learning_rate !== undefined
      ? Number(tr.learning_rate).toExponential(2) : "—";
    $("p2-kpi-loss-detail").textContent = `Eval: ${evalTxt} • LR: ${lrTxt}`;

    const maskBadge = $("p2-mask-badge");
    if (tr.masking_verified === true) {
      maskBadge.textContent = "فحص Masking: ✓ موثّق";
      maskBadge.className = "mask-badge ok";
    } else if (tr.masking_verified === false) {
      maskBadge.textContent = "فحص Masking: ✗ فشل";
      maskBadge.className = "mask-badge err";
    } else {
      maskBadge.textContent = "فحص Masking: في الانتظار";
      maskBadge.className = "mask-badge";
    }

    // SVG Loss Curve
    renderLossChart(tr.loss_history, tr.eval_history);

    // GGUF Outputs
    $("p2-gguf-count").textContent = `${fmtInt(ggufs.length)} ملف`;
    const ggufWrap = $("p2-gguf-list");
    ggufWrap.textContent = "";
    if (!ggufs.length) {
      ggufWrap.appendChild(el("div", "empty", "لم يتم تصدير ملفات GGUF بعد."));
    } else {
      ggufs.forEach((g) => {
        const row = el("div", "gguf-item");
        row.appendChild(el("span", "gguf-name", g.name || "model.gguf"));
        const meta = el("div", "gguf-meta");
        meta.appendChild(el("span", "quant-tag", g.quant || "GGUF"));
        meta.appendChild(el("span", "", `${Number(g.size_gb || 0).toFixed(2)} GB`));
        meta.appendChild(el("span", "", "جاهز ✓"));
        row.appendChild(meta);
        ggufWrap.appendChild(row);
      });
    }

    // Eval Report Snapshot
    const evalWrap = $("p2-eval-wrap");
    if (evalRep.exists && Array.isArray(evalRep.lines) && evalRep.lines.length) {
      evalWrap.style.display = "block";
      $("p2-eval-box").textContent = evalRep.lines.join("\n");
    } else {
      evalWrap.style.display = "none";
    }

    // Live Stage Log
    $("p2-log-name").textContent = log.name || "—";
    const p2LogBox = $("p2-log-box");
    const wasBottom = p2LogBox.scrollHeight - p2LogBox.scrollTop - p2LogBox.clientHeight < 40;
    p2LogBox.textContent = "";
    const p2Lines = log.lines || [];
    if (!p2Lines.length) {
      p2LogBox.textContent = "لا توجد أسطر في سجل المرحلة النشطة حتى الآن.";
    } else {
      p2Lines.forEach((line) => {
        let cls = "log-line";
        const low = line.toLowerCase();
        const isErr = low.includes("out of memory") || low.includes("cuda error")
          || low.includes("nan loss") || low.includes("traceback") || low.includes("runtimeerror");
        if (isErr) {
          cls += " err";
        } else if (low.includes("'loss'") || low.includes('"loss"') || low.includes("eval_loss")
          || low.includes("it/s") || low.includes("s/it")) {
          cls += " prog";
        } else if (line.includes("===") || line.startsWith("Stage") || line.startsWith("MANDATORY")) {
          cls += " head";
        }
        p2LogBox.appendChild(el("div", cls, line));
      });
      if (wasBottom) p2LogBox.scrollTop = p2LogBox.scrollHeight;
    }

    // Guide check dots
    const setDot = (id, state) => {
      const node = $(id);
      if (!node) return;
      node.className = "chk-dot" + (state ? " " + state : "");
    };
    setDot("p2-chk-loss", tr.has_nan ? "err" : tr.latest_loss === null ? "" : tr.latest_loss <= 2.5 ? "ok" : "warn");
    if (tr.latest_eval_loss !== null && tr.latest_loss !== null) {
      setDot("p2-chk-eval", tr.latest_eval_loss <= tr.latest_loss + 0.6 ? "ok" : "warn");
    } else {
      setDot("p2-chk-eval", "");
    }
    if (gpu && gpu.temp_c !== null && gpu.temp_c !== undefined) {
      setDot("p2-chk-gpu", gpu.temp_c >= 85 ? "err" : gpu.temp_c >= 82 ? "warn" : "ok");
    } else {
      setDot("p2-chk-gpu", "");
    }
    setDot("p2-chk-mask", tr.masking_verified === true ? "ok" : tr.masking_verified === false ? "err" : "");
  }

  function render(data) {
    lastData = data;
    const health = data.health || {};
    const prog = data.progress || {};
    const speed = data.speed || {};
    const timing = data.timing || {};
    const meta = data.meta || {};
    const issues = data.issues || {};
    const languages = data.languages || [];
    const samples = data.samples || [];
    const log = data.log || {};
    const p2 = data.phase2 || {};

    // Auto-select Phase 2 tab on first load if Phase 2 has started
    if (!userPickedTab) {
      setTab(p2.active ? "phase2" : "phase1", false);
    }

    $("tab-dot-phase1").className = `tab-dot ${health.status || ""}`;
    renderPhase2(p2);
    syncTopHealthPill();

    // Alert banner
    const banner = $("alert-banner");
    if (health.status === "warning" || health.status === "stalled" || health.status === "completed") {
      const bannerMod = health.status === "stalled" ? " err" : health.status === "completed" ? " ok" : "";
      banner.className = "alert-banner visible" + bannerMod;
      const alertPrefix = health.status === "completed"
        ? "اكتمل التقطير: "
        : health.status === "stalled" ? "تحذير توقّف: " : "تنبيه: ";
      $("alert-title").textContent = alertPrefix;
      $("alert-text").textContent = health.reason_ar || "";
    } else {
      banner.className = "alert-banner";
    }

    // Hero progress
    const total = Number(prog.total_batches || 0);
    const valid = Number(prog.valid_batches || 0);
    const rej = Number(prog.rejected_batches || 0);
    const done = Number(prog.done_batches || 0);
    const rem = Number(prog.remaining_batches || 0);
    const pct = total > 0 ? Number(prog.progress_pct || 0) : 0;

    $("hero-pct").textContent = `${pct.toFixed(1)}%`;
    $("hero-frac").textContent = `${fmtInt(done)} / ${fmtInt(total)} دفعة`;
    $("hero-cues").textContent = fmtInt(prog.total_cues || 0);
    $("hero-asr").textContent = fmtInt(prog.asr_batches || 0);
    const partial = Number(prog.skipped_partial_lines || 0);
    $("partial-chip").style.display = partial > 0 ? "inline-flex" : "none";
    $("hero-partial").textContent = fmtInt(partial);

    const validWidth = total > 0 ? Math.min(100, (valid / total) * 100) : 0;
    const rejWidth = total > 0 ? Math.min(100 - validWidth, (rej / total) * 100) : 0;
    $("bar-valid").style.width = `${validWidth}%`;
    $("bar-rejected").style.width = `${rejWidth}%`;

    $("legend-valid").textContent = fmtInt(valid);
    $("legend-rejected").textContent = fmtInt(rej);
    $("legend-rem").textContent = fmtInt(rem);
    $("last-updated-text").textContent = `آخر تحديث: ${fmtAge(timing.seconds_since_update)}`;

    $("meta-teacher").textContent = meta.teacher || "—";
    $("meta-parallel").textContent = meta.parallel ? String(meta.parallel) : "—";
    $("meta-latest-batch").textContent = meta.latest_batch ? meta.latest_batch.batch_id : "—";

    // KPIs
    const passEl = $("kpi-pass-rate");
    const pr = prog.pass_rate_pct;
    if (pr === null || pr === undefined) {
      passEl.textContent = "—";
      passEl.className = "kpi-value";
      $("kpi-pass-detail").textContent = "في انتظار اكتمال أول دفعة";
    } else {
      passEl.textContent = `${Number(pr).toFixed(1)}%`;
      passEl.className = "kpi-value " + (pr >= 70 ? "ok" : pr >= 50 ? "warn" : "err");
      $("kpi-pass-detail").textContent = `${fmtInt(valid)} صالحة • ${fmtInt(rej)} مرفوضة`;
    }

    const bpm = speed.batches_per_min;
    $("kpi-speed").textContent = bpm ? `${Number(bpm).toFixed(1)} دفعة/د` : "—";
    const srcMap = { log: "من السجل", rolling: "حساب مباشر", stats: "من الملخص", none: "" };
    const srcLabel = srcMap[speed.source] ? ` (${srcMap[speed.source]})` : "";
    $("kpi-eta").textContent = `الوقت المتبقي: ${fmtEta(speed.eta_minutes)}${srcLabel}`;

    $("kpi-cues").textContent = fmtInt(prog.total_cues || 0);
    $("kpi-cues-detail").textContent = `${fmtInt(valid)} دفعة مكتملة جاهزة لـ SFT`;

    const engEl = $("kpi-engine");
    if (health.llama_running) {
      engEl.textContent = "يعمل";
      engEl.className = "kpi-value ok";
      $("kpi-engine-detail").textContent = `llama-server نشط • آخر كتابة ${fmtAge(timing.seconds_since_update)}`;
    } else if (health.status === "completed") {
      engEl.textContent = "انتهى";
      engEl.className = "kpi-value accent";
      $("kpi-engine-detail").textContent = "تم إنجاز جميع الدفعات";
    } else if (health.status === "healthy") {
      engEl.textContent = "نشط";
      engEl.className = "kpi-value ok";
      $("kpi-engine-detail").textContent = `تحديث ملفات نشط • آخر كتابة ${fmtAge(timing.seconds_since_update)}`;
    } else {
      engEl.textContent = "متوقف";
      engEl.className = "kpi-value " + (health.status === "stalled" ? "err" : "warn");
      $("kpi-engine-detail").textContent = `llama-server غير مرئي • آخر كتابة ${fmtAge(timing.seconds_since_update)}`;
    }

    // Languages
    const langWrap = $("languages-list");
    langWrap.textContent = "";
    if (!languages.length) {
      langWrap.appendChild(el("div", "empty", "لا توجد بيانات لغات بعد."));
    } else {
      languages.forEach((row) => {
        const item = el("div", "bar-row");
        const label = el("div", "bar-label");
        const main = el("div", "bar-label-main");
        main.appendChild(el("strong", "", row.label_ar || row.src_code));
        main.appendChild(el("span", "pair-tag", row.pair || `${row.src_code} → ar`));
        const pctText = Number(row.progress_pct || 0).toFixed(1);
        const nums = el("span", "bar-nums", `${fmtInt(row.done)} / ${fmtInt(row.target)} (${pctText}%)`);
        label.appendChild(main);
        label.appendChild(nums);

        const track = el("div", "bar-track");
        const denom = row.target > 0 ? row.target : Math.max(1, row.done);
        const okW = Math.min(100, (row.valid / denom) * 100);
        const rejW = Math.min(100 - okW, (row.rejected / denom) * 100);
        const okFill = el("div", "bar-fill-ok");
        okFill.style.width = `${okW}%`;
        const rejFill = el("div", "bar-fill-warn");
        rejFill.style.width = `${rejW}%`;
        track.appendChild(okFill);
        track.appendChild(rejFill);

        item.appendChild(label);
        item.appendChild(track);
        langWrap.appendChild(item);
      });
    }

    // Issues breakdown
    const breakdown = issues.breakdown || [];
    $("issues-total-sub").textContent = `${fmtInt(rej)} دفعة مرفوضة`;
    const issuesWrap = $("issues-list");
    issuesWrap.textContent = "";
    if (!breakdown.length) {
      issuesWrap.appendChild(el("div", "empty", "لا توجد أخطاء مسجّلة حتى الآن — ممتاز!"));
    } else {
      const maxCount = Math.max(1, ...breakdown.map((b) => Number(b.count || 0)));
      breakdown.forEach((b) => {
        const item = el("div", "bar-row");
        const label = el("div", "bar-label");
        const main = el("div", "bar-label-main");
        main.appendChild(el("strong", "", b.label_ar || b.code));
        main.appendChild(el("span", "pair-tag", b.code));
        label.appendChild(main);
        label.appendChild(el("span", "bar-nums", `${fmtInt(b.count)} مرة`));

        const track = el("div", "bar-track");
        const fill = el("div", "bar-fill-warn");
        fill.style.width = `${(Number(b.count || 0) / maxCount) * 100}%`;
        track.appendChild(fill);

        item.appendChild(label);
        item.appendChild(track);
        issuesWrap.appendChild(item);
      });
    }

    // Latest 3 rejected batches
    const latestRej = issues.latest_rejected || [];
    const rejWrap = $("latest-rejected");
    rejWrap.textContent = "";
    if (latestRej.length) {
      rejWrap.style.display = "flex";
      rejWrap.appendChild(el("div", "card-sub", "آخر الدفعات المرفوضة:"));
      latestRej.forEach((r) => {
        const card = el("div", "rej-item");
        const top = el("div", "rej-top");
        top.appendChild(el("span", "rej-id", `${r.batch_id} (${r.src_code}→${r.tgt_code})`));
        const badges = el("div", "rej-badges");
        (r.issue_codes || []).forEach((c) => badges.appendChild(el("span", "rej-badge", c)));
        top.appendChild(badges);
        card.appendChild(top);
        if (r.reasons && r.reasons.length) {
          card.appendChild(el("div", "rej-reason", r.reasons.join(" | ")));
        }
        rejWrap.appendChild(card);
      });
    } else {
      rejWrap.style.display = "none";
    }

    // Live translation preview
    const sampleMeta = $("sample-meta");
    sampleMeta.textContent = "";
    if (meta.latest_batch) {
      const lb = meta.latest_batch;
      sampleMeta.appendChild(el("span", "pair-tag", lb.batch_id));
      sampleMeta.appendChild(el("span", "chip", `${lb.src_code} → ${lb.tgt_code}`));
      if (lb.has_asr) sampleMeta.appendChild(el("span", "chip", "ASR"));
      if (lb.attempts) sampleMeta.appendChild(el("span", "chip", `محاولة ${lb.attempts}`));
    }

    const tbody = $("samples-body");
    tbody.textContent = "";
    if (!samples.length) {
      const tr = el("tr");
      const td = el("td", "empty", "في انتظار أول دفعة مكتملة...");
      td.colSpan = 3;
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      samples.forEach((s) => {
        const tr = el("tr");
        tr.appendChild(el("td", "cue-id", s.id ?? "—"));
        const srcTd = el("td", "src-cell", s.src || "—");
        srcTd.setAttribute("dir", "auto");
        const arTd = el("td", "ar-cell", s.ar || "—");
        arTd.setAttribute("dir", s.tgt_code === "ar" ? "rtl" : "auto");
        tr.appendChild(srcTd);
        tr.appendChild(arTd);
        tbody.appendChild(tr);
      });
    }

    // Live log
    const logBox = $("log-box");
    const wasBottom = logBox.scrollHeight - logBox.scrollTop - logBox.clientHeight < 40;
    logBox.textContent = "";
    const lines = log.lines || [];
    if (!lines.length) {
      logBox.textContent = "لا توجد أسطر في السجل حتى الآن.";
    } else {
      lines.forEach((line) => {
        let cls = "log-line";
        const low = line.toLowerCase();
        const isErr = low.includes("out of memory") || low.includes("cuda error")
          || low.includes("error:") || low.includes("traceback");
        if (isErr) {
          cls += " err";
        } else if (line.includes("valid=") && line.includes("speed=")) {
          cls += " prog";
        } else if (line.startsWith("Starting") || line.startsWith("Distillation starting")) {
          cls += " head";
        }
        logBox.appendChild(el("div", cls, line));
      });
      if (wasBottom) logBox.scrollTop = logBox.scrollHeight;
    }

    updateGuideChecks(data);
  }

  async function fetchStatus() {
    try {
      const res = await fetch("/api/status", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      render(data);
      if (!paused) {
        const t = new Date().toLocaleTimeString("en-GB", { hour12: false });
        $("refresh-meta").textContent = `آخر قراءة: ${t} (كل 3 ثوانٍ)`;
      }
    } catch (err) {
      $("refresh-meta").textContent = `تعذر الاتصال بالخادم المحلي`;
      if (!lastData) {
        $("health-pill").className = "status-pill stalled";
        $("health-label").textContent = "انقطع الاتصال";
      }
    }
  }

  function startLoop() {
    if (timer) clearInterval(timer);
    fetchStatus();
    timer = setInterval(() => {
      if (!paused) fetchStatus();
    }, POLL_MS);
  }

  startLoop();
})();
</script>
</body>
</html>
"""


def render_html() -> str:
    """Return the single-file Arabic RTL dark-mode dashboard HTML."""
    return _DASHBOARD_HTML


def make_handler(
    *,
    sources_path: Path,
    train_path: Path,
    rejected_path: Path,
    log_path: Path,
    stats_path: Path,
    outputs_dir: Path | None = None,
) -> type[http.server.BaseHTTPRequestHandler]:
    """Build a request handler bound to the given read-only data paths."""

    class DashboardHandler(http.server.BaseHTTPRequestHandler):
        def _send_bytes(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = render_html().encode("utf-8")
                self._send_bytes(200, "text/html; charset=utf-8", body)
                return
            if parsed.path == "/api/status":
                snapshot = collect_status(
                    sources_path=sources_path,
                    train_path=train_path,
                    rejected_path=rejected_path,
                    log_path=log_path,
                    stats_path=stats_path,
                    outputs_dir=outputs_dir,
                )
                body = json.dumps(snapshot, ensure_ascii=False).encode("utf-8")
                self._send_bytes(200, "application/json; charset=utf-8", body)
                return
            if parsed.path == "/favicon.ico":
                self._send_bytes(204, "image/x-icon", b"")
                return
            self._send_bytes(404, "application/json; charset=utf-8", b'{"error":"not_found"}')

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output quiet while polling every 3 seconds.
            return

    return DashboardHandler


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only local web dashboard for Subloc distillation monitoring.")
    parser.add_argument("--port", type=int, default=8765, help="Local TCP port on 127.0.0.1 (default: 8765).")
    parser.add_argument("--open", dest="open_browser", action="store_true", help="Open the dashboard in a browser.")
    parser.add_argument("--no-open", dest="open_browser", action="store_false", help="Do not auto-open the browser.")
    parser.set_defaults(open_browser=False)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH, help="Path to pilot_sources.jsonl.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH, help="Path to train_sft.jsonl.")
    parser.add_argument("--rejected", type=Path, default=DEFAULT_REJECTED_PATH, help="Path to rejected.jsonl.")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH, help="Path to distill.log.")
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS_PATH, help="Path to distill_stats.json.")
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR,
        help="Path to Finetune/outputs directory for Phase 2 logs and GGUF artifacts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handler = make_handler(
        sources_path=args.sources,
        train_path=args.train,
        rejected_path=args.rejected,
        log_path=args.log,
        stats_path=args.stats,
        outputs_dir=args.outputs_dir,
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Subloc distillation dashboard (read-only) running at {url}")
    print("Press Ctrl+C to stop.")
    if args.open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
