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


def _decode_log_tail(path: Path, size: int) -> str:
    """Decode the tail of `distill.log`, supporting UTF-8 and PowerShell UTF-16LE/BE output."""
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

        if size > _LOG_TAIL_BYTES:
            seek_pos = max(bom_len, size - _LOG_TAIL_BYTES)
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


def collect_status(
    *,
    sources_path: Path = DEFAULT_SOURCES_PATH,
    train_path: Path = DEFAULT_TRAIN_PATH,
    rejected_path: Path = DEFAULT_REJECTED_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    stats_path: Path = DEFAULT_STATS_PATH,
    check_process: Callable[[], bool] | None = None,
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

    return {
        "timestamp": now_ts,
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
  .status-pill.healthy .dot {
    animation: pulse 1.8s ease-in-out infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.86); }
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
  }
  @media (max-width: 560px) {
    .topbar, .container, footer { padding-left: 14px; padding-right: 14px; }
    .kpi-grid { grid-template-columns: 1fr; }
    .hero-pct { font-size: 30px; }
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand-group">
      <div class="brand">Subloc</div>
      <div class="brand-sub">لوحة مراقبة التقطير المحلي (RTX 4090)</div>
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
  </main>

  <footer>
    <span>وضع القراءة فقط 100% — لا يعدّل أو يقفل أي ملف أثناء عمل <code dir="ltr">distill_local.py</code></span>
    <span>يعمل محليًا على <code dir="ltr">127.0.0.1</code> بدون اتصال خارجي</span>
  </footer>

<script>
(() => {
  const POLL_MS = 3000;
  let paused = false;
  let timer = null;
  let guideOpen = false;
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

  function toggleGuide(forceState) {
    guideOpen = typeof forceState === "boolean" ? forceState : !guideOpen;
    $("guide-panel").classList.toggle("open", guideOpen);
    $("guide-toggle").classList.toggle("active", guideOpen);
    $("guide-toggle").setAttribute("aria-expanded", String(guideOpen));

    document.querySelectorAll(".inline-help").forEach((box) => {
      box.classList.toggle("open", guideOpen);
    });
    document.querySelectorAll(".info-badge").forEach((btn) => {
      btn.classList.toggle("active", guideOpen);
    });
  }

  $("guide-toggle").addEventListener("click", () => toggleGuide());
  $("guide-close").addEventListener("click", () => toggleGuide(false));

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

    // Top health pill
    const pill = $("health-pill");
    pill.className = `status-pill ${health.status || ""}`;
    $("health-label").textContent = health.label_ar || "غير معروف";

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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handler = make_handler(
        sources_path=args.sources,
        train_path=args.train,
        rejected_path=args.rejected,
        log_path=args.log,
        stats_path=args.stats,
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
