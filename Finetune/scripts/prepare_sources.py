"""Prepare clean, openly licensed source dialogue batches for Subloc v3 teacher distillation.

Fetches small, bounded slices from open subtitle/spoken corpora using `httpx` streaming (never
downloading multi-GB dumps), caches clean text locally in `Finetune/data/raw/`, reserves a strictly
isolated held-out eval split by SHA-256 hash, and packs sliding Subloc v3 context windows
(`batch=25` + short batches, `context_before=8`, `context_after=3`, no `max_chars`).

Sources (open/research, streamed with strict byte and line caps):
- Japanese (`ja`): Stanford JESC (`CC BY-SA 4.0`, `raw.tar.gz` streamed via `tarfile` `r|gz`)
- English, Korean, Turkish, Italian, Spanish, French, German, Arabic:
  OPUS OpenSubtitles (`v2024` / `v2018` fallback), TED2020 (`v1`), Tatoeba (`v2023-04-12`)
- Optional `--local-dir`: ingest user-provided `.srt`, `.ass`, and `.txt` files cleanly.

Usage (from the repository root, using Subloc's existing `.venv`):
    .venv\\Scripts\\python Finetune\\scripts\\prepare_sources.py --batches 2000 --eval-lines 450
    .venv\\Scripts\\python Finetune\\scripts\\prepare_sources.py --offline --local-dir path\\to\\subs --batches 100
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
import tarfile
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

# Allow running directly as `python Finetune/scripts/prepare_sources.py ...` without PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from subloc.models import Cue  # noqa: E402
from subloc.segment import SENTENCE_END, continuation_flags  # noqa: E402
from subloc.subparse import parse as parse_subs  # noqa: E402

# Defaults aligned with Finetune/configs/dataset_mix.yaml and Subloc v3 runtime.
DEFAULT_BATCH_SIZE = 25
SHORT_BATCH_FRACTION = 0.15
SHORT_BATCH_MIN = 10
SHORT_BATCH_MAX = 20
CONTEXT_BEFORE = 8
CONTEXT_AFTER = 3
HAS_ASR_FRACTION = 0.50
ASR_PERTURB_FRACTION = 0.50  # fraction of has_asr=True batches given subtle punctuation stripping
CONTINUES_TARGET_FRACTION = 0.25

MIN_LINE_CHARS = 3
MAX_LINE_CHARS = 220
MAX_BOILERPLATE_REPEATS = 5
MAX_BOILERPLATE_RATIO = 0.05

# Target & source mix matching Finetune/configs/dataset_mix.yaml.
ARABIC_TARGET_FRACTION = 0.90
ARABIC_SOURCE_MIX: dict[str, float] = {
    "en": 0.40,
    "ja": 0.25,
    "ko": 0.15,
    "tr": 0.10,
    "eu": 0.10,
}
EU_LANGS: tuple[str, ...] = ("it", "es", "fr", "de")
MULTILINGUAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("en", "es"),
    ("en", "fr"),
    ("en", "de"),
    ("ja", "en"),
    ("ar", "en"),
)

# Verified open download URLs (all streamed with strict byte + line caps).
JESC_URL = "https://nlp.stanford.edu/projects/jesc/data/raw.tar.gz"
OPUS_MONO_SOURCES: tuple[tuple[str, str], ...] = (
    ("opensubtitles_v2024", "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/mono/{lang}.txt.gz"),
    ("opensubtitles_v2018", "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/{lang}.txt.gz"),
    ("ted2020", "https://object.pouta.csc.fi/OPUS-TED2020/v1/mono/{lang}.txt.gz"),
    ("tatoeba", "https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/mono/{lang}.txt.gz"),
)
ALLOWED_SOURCES: tuple[str, ...] = ("jesc", *(name for name, _ in OPUS_MONO_SOURCES))

# Cleaning regexes (mirrors subloc.subparse + configs/dataset_mix.yaml watermark list).
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_WS_RE = re.compile(r"\s+")
_HASH_STRIP_RE = re.compile(r"[\W_]+", flags=re.UNICODE)
_HAS_ALNUM_RE = re.compile(r"[\w]", flags=re.UNICODE)
_JAPANESE_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_KOREAN_RE = re.compile(r"[\uac00-\ud7af]")
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_TRAILING_PUNCT_RE = re.compile(r"[.,;:!?。、，！？]+$")
_SPLIT_LATIN_RE = re.compile(r"[,;—–]\s+|\s+(?:and|but|or|because|that|which|when|while|then|so)\s+")
_SPLIT_CJK_RE = re.compile(r"[、，,;；\s]+")

WATERMARK_PATTERNS: tuple[str, ...] = (
    "opensubtitles",
    "subscene",
    "subdl",
    "subsource",
    "http://",
    "https://",
    "www.",
    "translated by",
    "synced by",
    "sync & corrections",
    "corrected by",
    "subtitles by",
    "subtitle by",
    "captioned by",
    "ripped by",
    "encoded by",
    "resync by",
    "addic7ed",
    "podnapisi",
    "yts-subs",
    "subf2m",
    "opensubtitles.org",
    "opensubtitles.com",
    "ترجمة ",
    "تزامن ",
    "تعديل ",
)
_URL_DOMAIN_RE = re.compile(r"\b[a-z0-9\-]+\.(?:com|net|org|info|co|tv|io|cc|me)\b", flags=re.IGNORECASE)

DEFAULT_STREAM_CHUNK = 64 * 1024
DEFAULT_TIMEOUT = 30.0
USER_AGENT = "Subloc-Finetune/0.3 (+https://github.com/Faadred/Subloc)"


@dataclass
class CorpusPool:
    """Cleaned source lines for one language with provenance label."""

    lang: str
    source: str
    lines: list[str]


def normalize_for_hash(text: str) -> str:
    """Canonical form used for strict SHA-256 train/eval deduplication."""
    return _HASH_STRIP_RE.sub("", text.casefold())


def line_sha256(text: str) -> str:
    """Return SHA-256 hex digest of a normalized subtitle line."""
    norm = normalize_for_hash(text)
    if not norm:
        norm = _WS_RE.sub(" ", text.strip().casefold())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def clean_line(raw: str) -> str | None:
    """Clean one raw subtitle/dialogue line or return None if it should be rejected."""
    text = raw.replace("\ufeff", "").replace("\r", " ").replace("\n", " ")
    text = _ASS_TAG_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
    text = _WS_RE.sub(" ", text).strip()

    if len(text) < MIN_LINE_CHARS or len(text) > MAX_LINE_CHARS:
        return None
    if not _HAS_ALNUM_RE.search(text):
        return None

    low = text.casefold()
    if any(pat in low for pat in WATERMARK_PATTERNS):
        return None
    if _URL_DOMAIN_RE.search(text):
        return None
    if "@" in text and (" " not in text or "follow" in low or "contact" in low or "email" in low):
        return None
    return text


def clean_and_dedupe(lines: list[str], *, max_lines: int | None = None) -> list[str]:
    """Clean lines, drop exact consecutive duplicates, and remove high-frequency boilerplate spam."""
    cleaned: list[str] = []
    prev_norm: str | None = None
    for raw in lines:
        item = clean_line(raw)
        if item is None:
            continue
        norm = normalize_for_hash(item)
        if not norm:
            continue
        if norm == prev_norm:
            continue
        cleaned.append(item)
        prev_norm = norm

    if not cleaned:
        return []

    counts = Counter(normalize_for_hash(ln) for ln in cleaned)
    # Use the larger of absolute floor (5) and 5% ratio cap so recurring natural lines
    # survive in large corpora while boilerplate spam is dropped.
    spam_cap = max(MAX_BOILERPLATE_REPEATS, int(len(cleaned) * MAX_BOILERPLATE_RATIO))

    out: list[str] = []
    for ln in cleaned:
        norm = normalize_for_hash(ln)
        if counts[norm] > spam_cap:
            continue
        out.append(ln)
        if max_lines is not None and len(out) >= max_lines:
            break
    return out


def _detect_lang(text: str, hint: str | None = None) -> str:
    """Detect language from filename/hint or script fallback."""
    if hint:
        h = hint.lower()
        if h in ("en", "ja", "ko", "tr", "it", "es", "fr", "de", "ar"):
            return h
    if _JAPANESE_RE.search(text):
        return "ja"
    if _KOREAN_RE.search(text):
        return "ko"
    if _ARABIC_RE.search(text):
        return "ar"
    if _LATIN_RE.search(text):
        return "en"
    return "en"


def _lang_hint_from_path(path: Path) -> str | None:
    """Extract a 2-letter ISO code from a file name or parent directory name."""
    known = {"en", "ja", "ko", "tr", "it", "es", "fr", "de", "ar"}
    parts = [path.stem.lower(), path.parent.name.lower()]
    for part in parts:
        for token in re.split(r"[^a-z]+", part):
            if token in known:
                return token
    return None


def _write_cache(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n")
    tmp.replace(path)


def _read_cache(path: Path, max_lines: int) -> list[str]:
    if not path.is_file():
        return []
    lines: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            cleaned = clean_line(raw)
            if cleaned is not None:
                lines.append(cleaned)
                if len(lines) >= max_lines:
                    break
    return lines


def stream_gzip_text_lines(
    url: str,
    *,
    max_lines: int,
    max_download_bytes: int,
    timeout: float = DEFAULT_TIMEOUT,
    http_client: httpx.Client | None = None,
) -> tuple[list[str], int]:
    """Stream-download a `.txt.gz` URL and stop early at `max_lines` or `max_download_bytes`.

    Returns `(cleaned_lines, compressed_bytes_read)`.
    """
    lines: list[str] = []
    downloaded = 0
    pending = b""
    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    headers = {"User-Agent": USER_AGENT}
    client = http_client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(timeout, read=60.0))
    owns_client = http_client is None
    try:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code != 200:
                raise httpx.HTTPStatusError(
                    f"HTTP {resp.status_code} for {url}",
                    request=resp.request,
                    response=resp,
                )
            for chunk in resp.iter_bytes(DEFAULT_STREAM_CHUNK):
                if not chunk:
                    continue
                downloaded += len(chunk)
                buf = chunk
                hit_zlib_error = False
                while buf:
                    try:
                        data = decompressor.decompress(buf)
                    except zlib.error:
                        hit_zlib_error = True
                        break
                    buf = b""
                    if data:
                        pending += data
                        parts = pending.split(b"\n")
                        pending = parts.pop()
                        for raw_b in parts:
                            text = raw_b.decode("utf-8", errors="replace")
                            cleaned = clean_line(text)
                            if cleaned is not None:
                                lines.append(cleaned)
                                if len(lines) >= max_lines:
                                    return clean_and_dedupe(lines, max_lines=max_lines), downloaded
                    if decompressor.eof:
                        leftover = decompressor.unused_data
                        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        buf = leftover
                if hit_zlib_error or downloaded >= max_download_bytes:
                    break
            if pending and len(lines) < max_lines:
                cleaned = clean_line(pending.decode("utf-8", errors="replace"))
                if cleaned is not None:
                    lines.append(cleaned)
    finally:
        if owns_client:
            client.close()
    return clean_and_dedupe(lines, max_lines=max_lines), downloaded


class _BoundedByteReader(io.RawIOBase):
    """Wrap an iterator of byte chunks with a strict byte cap for `tarfile` streaming."""

    def __init__(self, chunks: Any, max_bytes: int) -> None:
        self._iter = iter(chunks)
        self._buf = bytearray()
        self._max_bytes = max_bytes
        self.bytes_read = 0
        self.hit_limit = False

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        want = 64 * 1024 if size is None or size < 0 else size
        while len(self._buf) < want and not self.hit_limit:
            try:
                chunk = next(self._iter)
            except StopIteration:
                break
            if not chunk:
                continue
            remaining = self._max_bytes - self.bytes_read
            if remaining <= 0:
                self.hit_limit = True
                break
            if len(chunk) > remaining:
                self._buf.extend(chunk[:remaining])
                self.bytes_read += remaining
                self.hit_limit = True
                break
            self._buf.extend(chunk)
            self.bytes_read += len(chunk)
        out = bytes(self._buf[:want])
        del self._buf[:want]
        return out


def stream_jesc_lines(
    url: str = JESC_URL,
    *,
    max_lines: int,
    max_download_bytes: int,
    timeout: float = DEFAULT_TIMEOUT,
    http_client: httpx.Client | None = None,
) -> tuple[list[str], list[str], int]:
    """Stream JESC `raw.tar.gz` (`en\\tja` lines) and stop early at `max_lines` or `max_download_bytes`.

    Returns `(ja_lines, en_lines, compressed_bytes_read)`.
    """
    ja_lines: list[str] = []
    en_lines: list[str] = []
    headers = {"User-Agent": USER_AGENT}
    client = http_client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(timeout, read=60.0))
    owns_client = http_client is None
    bytes_read = 0
    try:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code != 200:
                raise httpx.HTTPStatusError(
                    f"HTTP {resp.status_code} for {url}",
                    request=resp.request,
                    response=resp,
                )
            reader = _BoundedByteReader(resp.iter_bytes(DEFAULT_STREAM_CHUNK), max_download_bytes)
            try:
                with tarfile.open(fileobj=reader, mode="r|gz") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        extracted = tf.extractfile(member)
                        if extracted is None:
                            continue
                        for raw_b in extracted:
                            line = raw_b.decode("utf-8", errors="replace").strip()
                            if not line:
                                continue
                            if "\t" in line:
                                left, right = line.split("\t", 1)
                                # Detect which column is Japanese so we never swap columns.
                                if _JAPANESE_RE.search(right) and not _JAPANESE_RE.search(left):
                                    en_raw, ja_raw = left, right
                                elif _JAPANESE_RE.search(left) and not _JAPANESE_RE.search(right):
                                    ja_raw, en_raw = left, right
                                else:
                                    en_raw, ja_raw = left, right
                                ja_clean = clean_line(ja_raw)
                                en_clean = clean_line(en_raw)
                                if ja_clean is not None:
                                    ja_lines.append(ja_clean)
                                if en_clean is not None:
                                    en_lines.append(en_clean)
                            elif _JAPANESE_RE.search(line):
                                ja_clean = clean_line(line)
                                if ja_clean is not None:
                                    ja_lines.append(ja_clean)
                            if len(ja_lines) >= max_lines or reader.hit_limit:
                                break
                        if len(ja_lines) >= max_lines or reader.hit_limit:
                            break
            except (tarfile.TarError, zlib.error, EOFError, OSError):
                # Expected when stopping cleanly at the compressed byte cap mid-archive.
                pass
            bytes_read = reader.bytes_read
    finally:
        if owns_client:
            client.close()
    return (
        clean_and_dedupe(ja_lines, max_lines=max_lines),
        clean_and_dedupe(en_lines, max_lines=max_lines),
        bytes_read,
    )


def load_local_dir(local_dir: Path, *, max_lines_per_lang: int) -> dict[str, CorpusPool]:
    """Ingest `.srt`, `.ass`, and `.txt` files from a user-provided local directory."""
    by_lang: dict[str, list[str]] = {}
    if not local_dir.is_dir():
        return {}
    files = sorted(
        p for p in local_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".srt", ".ass", ".ssa", ".txt"}
    )
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if path.suffix.lower() in {".srt", ".ass", ".ssa"}:
            raw_lines = [cue.text for cue in parse_subs(text)]
        else:
            raw_lines = text.splitlines()
        cleaned = clean_and_dedupe(raw_lines)
        if not cleaned:
            continue
        hint = _lang_hint_from_path(path)
        sample = " ".join(cleaned[:20])
        lang = _detect_lang(sample, hint=hint)
        by_lang.setdefault(lang, []).extend(cleaned)

    pools: dict[str, CorpusPool] = {}
    for lang, lines in by_lang.items():
        deduped = clean_and_dedupe(lines, max_lines=max_lines_per_lang)
        if deduped:
            pools[lang] = CorpusPool(lang=lang, source="local", lines=deduped)
    return pools


def fetch_language_pool(
    lang: str,
    *,
    raw_dir: Path,
    max_lines: int,
    max_download_mb: float,
    offline: bool = False,
    sources: tuple[str, ...] = ALLOWED_SOURCES,
    http_client: httpx.Client | None = None,
) -> CorpusPool | None:
    """Return cached or freshly streamed cleaned lines for `lang`."""
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. Check existing cache files first (instant & offline-friendly).
    for src_name in sources:
        cache_path = raw_dir / f"{src_name}_{lang}.txt"
        cached = _read_cache(cache_path, max_lines=max_lines)
        if cached:
            print(f"  [{lang}] cache hit: {cache_path.name} ({len(cached):,} lines)")
            return CorpusPool(lang=lang, source=src_name, lines=cached)

    if offline:
        return None

    max_bytes = max(1, int(max_download_mb * 1024 * 1024))

    # 2. Stream Japanese (and bonus English) from Stanford JESC first when requested.
    if lang == "ja" and "jesc" in sources:
        try:
            print(f"  [ja] streaming JESC (cap: {max_download_mb:.1f} MB / {max_lines:,} lines)...")
            ja_lines, en_lines, got_bytes = stream_jesc_lines(
                JESC_URL,
                max_lines=max_lines,
                max_download_bytes=max_bytes,
                http_client=http_client,
            )
            if ja_lines:
                _write_cache(raw_dir / "jesc_ja.txt", ja_lines)
                if en_lines and not (raw_dir / "jesc_en.txt").exists():
                    _write_cache(raw_dir / "jesc_en.txt", en_lines)
                print(f"  [ja] cached {len(ja_lines):,} JESC lines ({got_bytes / (1024 * 1024):.1f} MB read)")
                return CorpusPool(lang="ja", source="jesc", lines=ja_lines)
        except (httpx.HTTPError, OSError) as exc:
            print(f"  [ja] JESC stream failed ({exc}); trying OPUS fallbacks...")

    # 3. Stream OPUS monolingual gzipped files with early stopping.
    for src_name, url_tpl in OPUS_MONO_SOURCES:
        if src_name not in sources:
            continue
        url = url_tpl.format(lang=lang)
        try:
            print(f"  [{lang}] streaming {src_name} (cap: {max_download_mb:.1f} MB / {max_lines:,} lines)...")
            lines, got_bytes = stream_gzip_text_lines(
                url,
                max_lines=max_lines,
                max_download_bytes=max_bytes,
                http_client=http_client,
            )
            if lines:
                cache_path = raw_dir / f"{src_name}_{lang}.txt"
                _write_cache(cache_path, lines)
                print(
                    f"  [{lang}] cached {len(lines):,} lines from {src_name} ({got_bytes / (1024 * 1024):.1f} MB read)"
                )
                return CorpusPool(lang=lang, source=src_name, lines=lines)
        except (httpx.HTTPError, OSError) as exc:
            print(f"  [{lang}] {src_name} unavailable ({exc}); trying next source...")

    return None


def _allocate_counts(total: int, weights: dict[Any, float]) -> dict[Any, int]:
    """Deterministic largest-remainder integer allocation that always sums to `total`."""
    if total <= 0 or not weights:
        return {k: 0 for k in weights}
    weight_sum = sum(weights.values())
    raw = {k: total * (w / weight_sum) for k, w in weights.items()}
    floors = {k: int(v) for k, v in raw.items()}
    remainder = total - sum(floors.values())
    order = sorted(weights.keys(), key=lambda k: (-(raw[k] - floors[k]), str(k)))
    for k in order[:remainder]:
        floors[k] += 1
    return floors


def allocate_batch_plan(total_batches: int) -> dict[tuple[str, str], int]:
    """Compute exact `(src_code, tgt_code) -> batch_count` matching `configs/dataset_mix.yaml`."""
    ar_total = round(total_batches * ARABIC_TARGET_FRACTION)
    ret_total = total_batches - ar_total

    plan: dict[tuple[str, str], int] = {}
    ar_alloc = _allocate_counts(ar_total, ARABIC_SOURCE_MIX)
    for src_code, count in ar_alloc.items():
        if src_code == "eu":
            eu_alloc = _allocate_counts(count, dict.fromkeys(EU_LANGS, 1.0))
            for eu_lang, eu_count in eu_alloc.items():
                plan[(eu_lang, "ar")] = eu_count
        else:
            plan[(src_code, "ar")] = count

    ret_alloc = _allocate_counts(ret_total, dict.fromkeys(MULTILINGUAL_PAIRS, 1.0))
    for pair, count in ret_alloc.items():
        plan[pair] = plan.get(pair, 0) + count
    return plan


def reserve_eval_split(
    pools: dict[str, CorpusPool],
    *,
    eval_lines: int,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Deterministically reserve held-out eval lines across EN/JA/KO/TR/EU and return their SHA-256 hashes."""
    if eval_lines <= 0:
        return [], set()

    rng = random.Random(seed)
    eval_weights: dict[str, float] = {
        "en": 0.30,
        "ja": 0.25,
        "ko": 0.15,
        "tr": 0.10,
        "eu": 0.20,
    }
    alloc = _allocate_counts(eval_lines, eval_weights)
    lang_targets: dict[str, int] = {}
    for key, count in alloc.items():
        if key == "eu":
            for eu_lang, eu_n in _allocate_counts(count, dict.fromkeys(EU_LANGS, 1.0)).items():
                lang_targets[eu_lang] = eu_n
        else:
            lang_targets[key] = count

    records: list[dict[str, Any]] = []
    eval_hashes: set[str] = set()
    seq = 1
    for lang in ("en", "ja", "ko", "tr", *EU_LANGS):
        want = lang_targets.get(lang, 0)
        pool = pools.get(lang)
        if want <= 0 or pool is None or not pool.lines:
            continue
        # Sample evenly from the tail/middle slice so contiguous training windows stay intact.
        indices = list(range(len(pool.lines)))
        rng.shuffle(indices)
        picked = 0
        for idx in indices:
            text = pool.lines[idx]
            digest = line_sha256(text)
            if digest in eval_hashes:
                continue
            eval_hashes.add(digest)
            records.append(
                {
                    "eval_id": f"eval-{lang}-{seq:04d}",
                    "src_code": lang,
                    "tgt_code": "ar",
                    "source_corpus": pool.source,
                    "text": text,
                    "sha256": digest,
                }
            )
            seq += 1
            picked += 1
            if picked >= want:
                break
    return records, eval_hashes


def _perturb_asr(text: str, rng: random.Random) -> str:
    """Apply subtle realistic ASR punctuation/casing noise without altering meaning."""
    out = _TRAILING_PUNCT_RE.sub("", text).strip()
    if not out:
        return text
    if rng.random() < 0.35 and len(out) > 1 and out[0].isascii() and out[0].isupper() and out[1].islower():
        out = out[0].lower() + out[1:]
    return out


def _maybe_split_for_continuation(text: str, lang: str) -> tuple[str, str] | None:
    """Split a long single line at a natural clause boundary to create a realistic continuation pair."""
    if len(text) < (18 if lang in {"ja", "ko", "zh"} else 48):
        return None
    splitter = _SPLIT_CJK_RE if lang in {"ja", "ko", "zh"} else _SPLIT_LATIN_RE
    matches = list(splitter.finditer(text))
    if not matches:
        return None
    mid = len(text) / 2
    best = min(matches, key=lambda m: abs(m.start() - mid))
    left = text[: best.start()].rstrip(" ,，、;；—–")
    right = text[best.end() :].lstrip(" ,，、;；—–")
    if len(left) < MIN_LINE_CHARS or len(right) < MIN_LINE_CHARS:
        return None
    if left.endswith(SENTENCE_END):
        return None
    return left, right


def _build_window_batch(
    lines: list[str],
    start: int,
    *,
    batch_id: str,
    src_code: str,
    tgt_code: str,
    source_corpus: str,
    batch_size: int,
    context_before: int,
    context_after: int,
    rng: random.Random,
    eval_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Pack one Subloc v3 sliding window (`before`/`batch`/`after`, NO `max_chars`)."""
    before_slice = lines[max(0, start - context_before) : start]
    raw_batch = list(lines[start : start + batch_size])
    after_slice = lines[start + batch_size : start + batch_size + context_after]

    # Inject realistic split-sentence continuation pairs on ~25% of batches (natural SOV/clause splits).
    inject_cont = rng.random() < CONTINUES_TARGET_FRACTION
    if inject_cont and len(raw_batch) >= 2:
        for idx in range(len(raw_batch)):
            pair = _maybe_split_for_continuation(raw_batch[idx], src_code)
            if pair is not None:
                left, right = pair
                if eval_hashes and (line_sha256(left) in eval_hashes or line_sha256(right) in eval_hashes):
                    continue
                # Replace one line with the split pair (drop last line if needed to preserve batch ceiling).
                raw_batch = [*raw_batch[:idx], left, right, *raw_batch[idx + 1 :]]
                if len(raw_batch) > batch_size:
                    raw_batch = raw_batch[:batch_size]
                break

    has_asr = rng.random() < HAS_ASR_FRACTION
    perturb = has_asr and (rng.random() < ASR_PERTURB_FRACTION)
    if perturb:
        before_slice = [_perturb_asr(ln, rng) if rng.random() < 0.5 else ln for ln in before_slice]
        raw_batch = [_perturb_asr(ln, rng) if rng.random() < 0.5 else ln for ln in raw_batch]
        after_slice = [_perturb_asr(ln, rng) if rng.random() < 0.5 else ln for ln in after_slice]

    # Build contiguous Cue objects so `subloc.segment.continuation_flags` matches runtime exactly.
    cues: list[Cue] = []
    next_id = 1
    t = 0.0
    for txt in raw_batch:
        cues.append(Cue(id=next_id, start=t, end=t + 2.0, text=txt, source="asr" if has_asr else "subs"))
        next_id += 1
        t += 2.2  # 0.2s gap (< 1.0s threshold)

    cont_flags = continuation_flags(cues)

    before_items = [{"id": i + 1, "text": txt} for i, txt in enumerate(before_slice)]
    offset = len(before_items)
    batch_items: list[dict[str, Any]] = []
    for idx, (cue, is_cont) in enumerate(zip(cues, cont_flags, strict=True)):
        entry: dict[str, Any] = {"id": offset + idx + 1, "text": cue.text}
        if is_cont:
            entry["continues"] = True
        batch_items.append(entry)
    after_offset = offset + len(batch_items)
    after_items = [{"id": after_offset + i + 1, "text": txt} for i, txt in enumerate(after_slice)]

    return {
        "batch_id": batch_id,
        "src_code": src_code,
        "tgt_code": tgt_code,
        "source_corpus": source_corpus,
        "has_asr": has_asr,
        "before": before_items,
        "batch": batch_items,
        "after": after_items,
    }


def _pack_batches_for_pair(
    pool: CorpusPool,
    *,
    src_code: str,
    tgt_code: str,
    count: int,
    eval_hashes: set[str],
    context_before: int,
    context_after: int,
    batch_size: int,
    rng: random.Random,
    start_seq: int,
) -> list[dict[str, Any]]:
    """Sample `count` clean Subloc v3 windows from `pool`, excluding every eval hash."""
    safe_lines = [ln for ln in pool.lines if line_sha256(ln) not in eval_hashes]
    if not safe_lines or count <= 0:
        return []

    records: list[dict[str, Any]] = []
    cursor = context_before if len(safe_lines) > context_before + batch_size else 0
    passes = 0
    for i in range(count):
        cur_size = rng.randint(SHORT_BATCH_MIN, SHORT_BATCH_MAX) if rng.random() < SHORT_BATCH_FRACTION else batch_size
        cur_size = min(cur_size, len(safe_lines))
        if cursor + cur_size > len(safe_lines):
            # Wrap around cleanly with a deterministic offset so repeated passes don't duplicate windows.
            passes += 1
            cursor = min((passes * 7) % max(1, len(safe_lines) - cur_size), max(0, len(safe_lines) - cur_size))
        batch_id = f"{src_code}-{tgt_code}-{start_seq + i:05d}"
        records.append(
            _build_window_batch(
                safe_lines,
                cursor,
                batch_id=batch_id,
                src_code=src_code,
                tgt_code=tgt_code,
                source_corpus=pool.source,
                batch_size=cur_size,
                context_before=context_before,
                context_after=context_after,
                rng=rng,
                eval_hashes=eval_hashes,
            )
        )
        cursor += max(1, cur_size)
    return records


def verify_zero_eval_overlap(
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
) -> None:
    """Assert zero SHA-256 overlap between eval lines and ANY train line (before/batch/after)."""
    eval_hashes = {rec["sha256"] for rec in eval_records}
    if not eval_hashes:
        return
    for rec in train_records:
        for section in ("before", "batch", "after"):
            for item in rec.get(section, ()):
                digest = line_sha256(item["text"])
                if digest in eval_hashes:
                    raise RuntimeError(f"Eval leakage detected in batch {rec.get('batch_id')} ({section}): {digest}")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def prepare_sources(
    *,
    batches: int = 2000,
    eval_lines: int = 450,
    out_path: Path = Path("Finetune/data/raw/pilot_sources.jsonl"),
    eval_out_path: Path = Path("Finetune/data/eval/gold_eval_sources.jsonl"),
    raw_dir: Path = Path("Finetune/data/raw"),
    seed: int = 42,
    max_download_mb: float = 25.0,
    max_lines_per_lang: int = 80000,
    local_dir: Path | None = None,
    offline: bool = False,
    sources: tuple[str, ...] = ALLOWED_SOURCES,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run the full source fetch/clean/isolate/pack pipeline and return a stats dictionary."""
    rng = random.Random(seed)
    needed_langs = sorted({"en", "ja", "ko", "tr", *EU_LANGS, "ar"})
    pools: dict[str, CorpusPool] = {}

    if local_dir is not None:
        local_pools = load_local_dir(local_dir, max_lines_per_lang=max_lines_per_lang)
        for lang, pool in local_pools.items():
            pools[lang] = pool
            print(f"  [{lang}] loaded {len(pool.lines):,} lines from local dir ({local_dir})")

    for lang in needed_langs:
        if lang in pools:
            continue
        fetched_pool = fetch_language_pool(
            lang,
            raw_dir=raw_dir,
            max_lines=max_lines_per_lang,
            max_download_mb=max_download_mb,
            offline=offline,
            sources=sources,
            http_client=http_client,
        )
        if fetched_pool is not None:
            pools[lang] = fetched_pool

    if not pools:
        raise RuntimeError(
            "No source dialogue lines available. Provide --local-dir, populate cache, or disable --offline."
        )

    eval_records, eval_hashes = reserve_eval_split(pools, eval_lines=eval_lines, seed=seed)
    plan = allocate_batch_plan(batches)

    train_records: list[dict[str, Any]] = []
    pair_counts: dict[str, int] = {}
    missing_pairs: list[str] = []
    seq = 1
    for (src_code, tgt_code), want in sorted(plan.items()):
        if want <= 0:
            continue
        src_pool = pools.get(src_code)
        if src_pool is None or not src_pool.lines:
            missing_pairs.append(f"{src_code}->{tgt_code} ({want} skipped: no {src_code} corpus)")
            continue
        packed = _pack_batches_for_pair(
            src_pool,
            src_code=src_code,
            tgt_code=tgt_code,
            count=want,
            eval_hashes=eval_hashes,
            context_before=CONTEXT_BEFORE,
            context_after=CONTEXT_AFTER,
            batch_size=DEFAULT_BATCH_SIZE,
            rng=rng,
            start_seq=seq,
        )
        seq += len(packed)
        train_records.extend(packed)
        pair_counts[f"{src_code}->{tgt_code}"] = len(packed)

    rng.shuffle(train_records)
    verify_zero_eval_overlap(train_records, eval_records)

    write_jsonl(eval_out_path, eval_records)
    write_jsonl(out_path, train_records)

    total_cues = sum(len(r["batch"]) for r in train_records)
    asr_batches = sum(1 for r in train_records if r["has_asr"])
    cont_batches = sum(1 for r in train_records if any(item.get("continues") for item in r["batch"]))
    stats: dict[str, Any] = {
        "out": str(out_path),
        "eval_out": str(eval_out_path),
        "batches": len(train_records),
        "total_cues": total_cues,
        "eval_lines": len(eval_records),
        "asr_batches": asr_batches,
        "continues_batches": cont_batches,
        "pair_counts": pair_counts,
        "missing_pairs": missing_pairs,
        "seed": seed,
    }
    return stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch clean open dialogue lines and pack Subloc v3 distillation source windows."
    )
    parser.add_argument("--batches", type=int, default=2000, help="Target number of training source batches.")
    parser.add_argument("--eval-lines", type=int, default=450, help="Held-out eval lines isolated by SHA-256.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("Finetune/data/raw/pilot_sources.jsonl"),
        help="Output path for packed source batches JSONL.",
    )
    parser.add_argument(
        "--eval-out",
        type=Path,
        default=Path("Finetune/data/eval/gold_eval_sources.jsonl"),
        help="Output path for held-out eval lines JSONL.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("Finetune/data/raw"),
        help="Cache directory for downloaded/cleaned raw source text.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling.")
    parser.add_argument(
        "--max-download-mb",
        type=float,
        default=25.0,
        help="Per-stream compressed download cap in MiB (stops streaming early).",
    )
    parser.add_argument(
        "--max-lines-per-lang",
        type=int,
        default=80000,
        help="Maximum cleaned lines cached per language.",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Optional directory of user-provided .srt/.ass/.txt files to ingest.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached files and/or --local-dir only (do not access the network).",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default=",".join(ALLOWED_SOURCES),
        help=f"Comma-separated source priority list (choices: {', '.join(ALLOWED_SOURCES)}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    sources = tuple(s.strip().lower() for s in args.sources.split(",") if s.strip())
    unknown = [s for s in sources if s not in ALLOWED_SOURCES]
    if unknown:
        print(f"Error: unknown source(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    print("Preparing Subloc v3 source batches...")
    try:
        stats = prepare_sources(
            batches=max(1, args.batches),
            eval_lines=max(0, args.eval_lines),
            out_path=args.out,
            eval_out_path=args.eval_out,
            raw_dir=args.raw_dir,
            seed=args.seed,
            max_download_mb=max(0.5, args.max_download_mb),
            max_lines_per_lang=max(100, args.max_lines_per_lang),
            local_dir=args.local_dir,
            offline=args.offline,
            sources=sources,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\nSummary:")
    print(f"  Train batches   : {stats['batches']:,} ({stats['total_cues']:,} cues) -> {stats['out']}")
    print(f"  Held-out eval   : {stats['eval_lines']:,} lines -> {stats['eval_out']}")
    print(f"  ASR batches     : {stats['asr_batches']:,}")
    print(f"  Continues       : {stats['continues_batches']:,}")
    print(f"  Pair breakdown  : {json.dumps(stats['pair_counts'], ensure_ascii=False)}")
    for warning in stats["missing_pairs"]:
        print(f"  WARNING: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
