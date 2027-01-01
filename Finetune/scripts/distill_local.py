"""Resumable local Apache-2.0 teacher distillation for Subloc v3 SFT/DPO data.

Runs locally on Windows (e.g. RTX 4090) using Subloc's own `BuiltinEngine` (`llama-server.exe`)
or any OpenAI-compatible `--server-url`. Auto-downloads `google/gemma-4-26B-A4B-it` GGUF via
`subloc.catalog.TRANSLATORS["gemma-4-26b"]` + `subloc.download.download()` when `--download-teacher`
is passed.

Every response is cleaned with `subloc.langs.clean_output()` (visible feminine `ي`, standard Arabic
letters), re-serialized canonically, and validated immediately via
`Finetune/scripts/schema_validator.py`. Valid batches append atomically to `train_sft.jsonl`;
invalid batches (after optional retries) append to `rejected.jsonl` with issue codes for DPO mining.

Usage (from the repository root, using Subloc's existing `.venv`):
    .venv\\Scripts\\python Finetune\\scripts\\distill_local.py --download-teacher --limit 5
    .venv\\Scripts\\python Finetune\\scripts\\distill_local.py ^
        --teacher-model models\\llm\\gemma-4-26B-A4B-it-Q4_K_M.gguf
    .venv\\Scripts\\python Finetune\\scripts\\distill_local.py --server-url http://127.0.0.1:1234 --parallel 2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from typing import Any

# Allow running directly as `python Finetune/scripts/distill_local.py ...` without PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from subloc.catalog import TRANSLATORS  # noqa: E402
from subloc.config import models_dir  # noqa: E402
from subloc.download import download  # noqa: E402
from subloc.engine import BuiltinEngine  # noqa: E402
from subloc.errors import ModelNotAvailable, SublocError, TranslatorUnavailable  # noqa: E402
from subloc.langs import clean_output, lang_name  # noqa: E402
from subloc.llm import LMStudio  # noqa: E402
from subloc.models import Cue  # noqa: E402
from subloc.power import keep_awake  # noqa: E402
from subloc.translate import TO_OTHER, Who, _user, default_system_prompt, schema_for  # noqa: E402

DEFAULT_TEACHER_ID = "gemma-4-26b"
_CODE_FENCE_RE = re.compile(r"^```(?:json)?|```$", flags=re.M)


def _load_schema_validator() -> ModuleType:
    """Import sibling `schema_validator.py` without requiring package installation."""
    mod_name = "subloc_finetune_schema_validator"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    validator_path = Path(__file__).resolve().parent / "schema_validator.py"
    spec = importlib.util.spec_from_file_location(mod_name, validator_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load schema_validator.py from {validator_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def download_default_teacher(teacher_id: str = DEFAULT_TEACHER_ID) -> Path:
    """Download the catalog Apache-2.0 teacher GGUF into Subloc's `models/llm/` folder."""
    spec = TRANSLATORS[teacher_id]
    dest = models_dir() / "llm" / spec.file
    print(f"Ensuring teacher model {spec.label} ({spec.size_gb:.2f} GB) at {dest}...")
    last_pct = [-1]

    def on_progress(done: int, total: int) -> None:
        if total <= 0:
            return
        pct = int(done * 100 / total)
        if pct >= last_pct[0] + 5 or pct == 100:
            last_pct[0] = pct
            print(f"  downloading {spec.file}: {pct:3d}% ({done / (1024**3):.2f}/{total / (1024**3):.2f} GB)")

    return download(spec.url, dest, sha256=spec.sha256, on_progress=on_progress)


def load_processed_ids(path: Path) -> set[str]:
    """Read `meta.batch_id` values already recorded in a JSONL file for clean resume."""
    ids: set[str] = set()
    if not path.is_file():
        return ids
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except ValueError:
                continue
            meta = obj.get("meta") if isinstance(obj, dict) else None
            if isinstance(meta, dict) and isinstance(meta.get("batch_id"), str) and meta["batch_id"]:
                ids.add(meta["batch_id"])
    return ids


def load_source_batches(path: Path) -> list[dict[str, Any]]:
    """Read Subloc v3 source batches from JSONL."""
    batches: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if isinstance(obj, dict) and isinstance(obj.get("batch_id"), str) and isinstance(obj.get("batch"), list):
                batches.append(obj)
    return batches


def _to_cues(items: list[dict[str, Any]], *, has_asr: bool) -> list[Cue]:
    cues: list[Cue] = []
    t = 0.0
    source_tag = "asr" if has_asr else "subs"
    for item in items:
        cid = int(item["id"])
        text = str(item["text"])
        kind = str(item.get("kind", "dialogue"))
        speaker = item.get("speaker")
        gender = item.get("gender")
        lang = item.get("lang")
        cues.append(
            Cue(
                id=cid,
                start=t,
                end=t + 2.0,
                text=text,
                source=source_tag,
                kind=kind,
                speaker=str(speaker) if isinstance(speaker, str) and speaker else None,
                gender=str(gender) if isinstance(gender, str) and gender else None,
                lang=str(lang) if isinstance(lang, str) and lang else None,
            )
        )
        t += 2.2
    return cues


def build_prompt_for_batch(batch_spec: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build exact Subloc v3 ChatML prompt messages and JSON schema for one source batch."""
    src_code = str(batch_spec.get("src_code") or "en").lower()
    tgt_code = str(batch_spec.get("tgt_code") or "ar").lower()
    src = lang_name(src_code)
    tgt = lang_name(tgt_code)
    has_asr = bool(batch_spec.get("has_asr", False))

    before_raw = list(batch_spec.get("before") or [])
    batch_raw = list(batch_spec.get("batch") or [])
    after_raw = list(batch_spec.get("after") or [])

    before_cues = _to_cues(before_raw, has_asr=has_asr)
    batch_cues = _to_cues(batch_raw, has_asr=has_asr)
    after_cues = _to_cues(after_raw, has_asr=has_asr)
    continues = {int(item["id"]): bool(item.get("continues")) for item in batch_raw}

    who = Who.of([*before_cues, *batch_cues, *after_cues])
    has_special_kinds = any(c.kind in ("song", "caption") for c in batch_cues)

    system = default_system_prompt(
        src,
        tgt,
        tgt_code,
        voices=who is not None,
        has_asr=has_asr,
        has_special_kinds=has_special_kinds,
    )
    user = _user(
        batch_cues,
        before_cues,
        after_cues,
        continues,
        src,
        tgt,
        tgt_code=tgt_code,
        who=who,
        src_code=src_code,
    )
    to_choices: dict[int, list[str]] | None = None
    if who is not None:
        to_choices = {c.id: who.choices(c) + TO_OTHER for c in batch_cues}
    schema = schema_for(batch_cues, to=to_choices)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return messages, schema


def canonicalize_assistant_response(raw_response: str, tgt_code: str) -> str:
    """Clean every translated line via `subloc.langs.clean_output` and re-serialize canonically.

    Preserves thinking-block markers and structural/ID errors verbatim so `schema_validator.py`
    catches them faithfully instead of hiding malformed outputs.
    """
    if "<|channel>thought" in raw_response or "<channel|>" in raw_response:
        return raw_response.strip()
    stripped = _CODE_FENCE_RE.sub("", raw_response.strip()).strip()
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return raw_response.strip()
    if not isinstance(parsed, dict) or not isinstance(parsed.get("lines"), list):
        return raw_response.strip()

    cleaned_lines: list[dict[str, Any]] = []
    for item in parsed["lines"]:
        if not isinstance(item, dict):
            cleaned_lines.append(item)
            continue
        out_item: dict[str, Any] = {}
        if "id" in item:
            out_item["id"] = item["id"]
        if "src" in item:
            out_item["src"] = str(item["src"]).strip() if isinstance(item["src"], str) else item["src"]
        if "to" in item:
            out_item["to"] = str(item["to"]).strip() if isinstance(item["to"], str) else item["to"]
        if "text" in item:
            text_val = item["text"]
            out_item["text"] = clean_output(text_val.strip(), tgt_code) if isinstance(text_val, str) else text_val
        for extra_key, extra_val in item.items():
            if extra_key not in out_item:
                out_item[extra_key] = extra_val
        cleaned_lines.append(out_item)
    return json.dumps({"lines": cleaned_lines}, ensure_ascii=False)


def _append_jsonl_atomic(path: Path, record: dict[str, Any], lock: threading.Lock) -> None:
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())


def _write_stats(path: Path, stats: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def _distill_one(
    batch_spec: dict[str, Any],
    *,
    client: LMStudio,
    model_name: str,
    teacher_label: str,
    temperature: float,
    retries: int,
    validator: ModuleType,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Distill and validate one batch, retrying up to `retries` times on validation errors."""
    messages, schema = build_prompt_for_batch(batch_spec)
    src_code = str(batch_spec.get("src_code") or "en").lower()
    tgt_code = str(batch_spec.get("tgt_code") or "ar").lower()
    batch_id = str(batch_spec["batch_id"])
    last_record: dict[str, Any] = {}
    last_issues: list[Any] = []
    last_codes: list[str] = []

    for attempt in range(max(0, retries) + 1):
        req_temp = min(0.6, temperature + 0.1 * attempt)
        try:
            raw = client.chat(
                model_name,
                messages,
                json_schema=schema,
                temperature=req_temp,
                reasoning="none",
            )
        except (TranslatorUnavailable, ModelNotAvailable):
            raise
        except SublocError as exc:
            last_codes = ["server_error"]
            last_issues = [{"code": "server_error", "message": str(exc), "cue_id": None}]
            last_record = {
                "messages": [*messages, {"role": "assistant", "content": ""}],
                "meta": {
                    "batch_id": batch_id,
                    "src_code": src_code,
                    "tgt_code": tgt_code,
                    "has_asr": bool(batch_spec.get("has_asr", False)),
                    "source_corpus": batch_spec.get("source_corpus", ""),
                    "teacher": teacher_label,
                    "attempts": attempt + 1,
                },
            }
            continue

        assistant_json = canonicalize_assistant_response(raw, tgt_code)
        record: dict[str, Any] = {
            "messages": [*messages, {"role": "assistant", "content": assistant_json}],
            "meta": {
                "batch_id": batch_id,
                "src_code": src_code,
                "tgt_code": tgt_code,
                "has_asr": bool(batch_spec.get("has_asr", False)),
                "source_corpus": batch_spec.get("source_corpus", ""),
                "teacher": teacher_label,
                "attempts": attempt + 1,
            },
        }
        result = validator.validate_record(record)
        if result.valid:
            return True, record, []
        last_record = record
        last_issues = [asdict(i) for i in result.issues]
        last_codes = sorted({i.code for i in result.issues})

    last_record["meta"]["issue_codes"] = last_codes
    last_record["meta"]["issues"] = last_issues
    return False, last_record, last_codes


def distill_batches(
    *,
    sources_path: Path,
    out_path: Path,
    rejected_path: Path,
    stats_path: Path,
    client: LMStudio,
    model_name: str,
    teacher_label: str,
    parallel: int = 2,
    temperature: float = 0.25,
    retries: int = 1,
    limit: int | None = None,
    retry_rejected: bool = False,
    log_every: int = 10,
    engine: BuiltinEngine | None = None,
) -> dict[str, Any]:
    """Run resumable multi-threaded distillation over `sources_path`."""
    validator = _load_schema_validator()
    all_batches = load_source_batches(sources_path)
    done_ids = load_processed_ids(out_path)
    if not retry_rejected:
        done_ids |= load_processed_ids(rejected_path)

    pending = [b for b in all_batches if b["batch_id"] not in done_ids]
    skipped = len(all_batches) - len(pending)
    if limit is not None and limit >= 0:
        pending = pending[:limit]

    workers = max(1, min(4, int(parallel)))
    write_lock = threading.Lock()
    stop_event = threading.Event()
    issue_counts: Counter[str] = Counter()
    valid_count = 0
    rejected_count = 0
    processed_count = 0
    fatal_error: str | None = None
    started_at = time.monotonic()

    print(
        f"Distillation starting: {len(pending)} pending batch(es) "
        f"({skipped} skipped/already done, total source={len(all_batches)}, "
        f"parallel={workers}, teacher={teacher_label})"
    )

    keep_awake(True)
    try:
        if pending:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures: dict[Future[tuple[bool, dict[str, Any], list[str]]], dict[str, Any]] = {}
                try:
                    for batch_spec in pending:
                        if stop_event.is_set():
                            break
                        fut = executor.submit(
                            _distill_one,
                            batch_spec,
                            client=client,
                            model_name=model_name,
                            teacher_label=teacher_label,
                            temperature=temperature,
                            retries=retries,
                            validator=validator,
                        )
                        futures[fut] = batch_spec

                    for fut in as_completed(futures):
                        if stop_event.is_set():
                            fut.cancel()
                            continue
                        try:
                            is_valid, record, codes = fut.result()
                        except (TranslatorUnavailable, ModelNotAvailable) as exc:
                            fatal_error = f"{type(exc).__name__}: {exc}"
                            print(f"FATAL: {fatal_error} — stopping cleanly (progress saved).", file=sys.stderr)
                            stop_event.set()
                            for rem in futures:
                                if not rem.done():
                                    rem.cancel()
                            break
                        except Exception as exc:
                            batch_id = str(futures[fut].get("batch_id", "unknown"))
                            print(f"  [{batch_id}] unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
                            rejected_count += 1
                            processed_count += 1
                            issue_counts["unexpected_error"] += 1
                            continue

                        if is_valid:
                            _append_jsonl_atomic(out_path, record, write_lock)
                            valid_count += 1
                        else:
                            _append_jsonl_atomic(rejected_path, record, write_lock)
                            rejected_count += 1
                            for code in codes:
                                issue_counts[code] += 1
                        processed_count += 1

                        if processed_count % max(1, log_every) == 0 or processed_count == len(pending):
                            elapsed = max(0.001, time.monotonic() - started_at)
                            rate = processed_count / (elapsed / 60.0)
                            eta_min = (len(pending) - processed_count) / rate if rate > 0 else 0.0
                            valid_pct = valid_count / processed_count * 100.0
                            print(
                                f"  [{processed_count}/{len(pending)}] "
                                f"valid={valid_count} ({valid_pct:.1f}%) "
                                f"rejected={rejected_count} "
                                f"speed={rate:.1f} batch/min "
                                f"ETA={eta_min:.1f} min"
                            )
                except KeyboardInterrupt:
                    print("\nInterrupted by user — cancelling remaining tasks and saving summary...")
                    stop_event.set()
                    for rem in futures:
                        if not rem.done():
                            rem.cancel()
                    fatal_error = "KeyboardInterrupt"
    finally:
        keep_awake(False)
        if engine is not None:
            engine.stop()

    elapsed_sec = round(time.monotonic() - started_at, 2)
    stats: dict[str, Any] = {
        "sources": str(sources_path),
        "out": str(out_path),
        "rejected": str(rejected_path),
        "teacher": teacher_label,
        "model_name": model_name,
        "parallel": workers,
        "temperature": temperature,
        "retries": retries,
        "total_source_batches": len(all_batches),
        "skipped_already_done": skipped,
        "attempted": processed_count,
        "valid": valid_count,
        "rejected_count": rejected_count,
        "valid_rate_pct": round((valid_count / processed_count * 100.0) if processed_count else 100.0, 2),
        "elapsed_seconds": elapsed_sec,
        "batches_per_min": round((processed_count / (elapsed_sec / 60.0)) if elapsed_sec > 0 else 0.0, 2),
        "issue_counts": dict(sorted(issue_counts.items())),
        "stopped_early": fatal_error is not None,
        "error": fatal_error,
    }
    _write_stats(stats_path, stats)
    return stats


def _resolve_server_and_model(
    args: argparse.Namespace,
) -> tuple[BuiltinEngine | None, LMStudio, str, str]:
    """Start `BuiltinEngine` or connect to `--server-url`, returning `(engine, client, model_name, label)`."""
    if args.server_url:
        client = LMStudio(base_url=args.server_url, api_key=args.api_key or "")
        model_name = args.model_name
        if not model_name:
            found = client.default_model()
            if found is None:
                raise RuntimeError(f"No loaded model found at {args.server_url}; pass --model-name explicitly.")
            model_name = found.id
        return None, client, model_name, model_name

    if args.teacher_model is not None:
        gguf_path = args.teacher_model
    elif args.download_teacher:
        gguf_path = download_default_teacher(DEFAULT_TEACHER_ID)
    else:
        default_spec = TRANSLATORS[DEFAULT_TEACHER_ID]
        candidate = models_dir() / "llm" / default_spec.file
        if not candidate.exists():
            raise RuntimeError(
                f"Teacher model not found at {candidate}. Pass --download-teacher, --teacher-model <gguf>, "
                f"or --server-url <url>."
            )
        gguf_path = candidate

    if not gguf_path.is_file():
        raise RuntimeError(f"Teacher GGUF file not found: {gguf_path}")

    engine = BuiltinEngine(
        model=gguf_path,
        backend=args.backend,
        use_gpu=not args.no_gpu,
        parallel=args.parallel,
        ctx_per_request=args.ctx_per_request,
    )
    print(f"Starting built-in llama-server for {gguf_path.name} (parallel={engine.parallel}, ctx={engine.ctx})...")
    url = engine.ensure_running()
    client = LMStudio(base_url=url)
    model_name = args.model_name or gguf_path.stem
    return engine, client, model_name, gguf_path.name


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable local Apache-2.0 teacher distillation into Subloc v3 SFT/DPO JSONL."
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path("Finetune/data/raw/pilot_sources.jsonl"),
        help="Input source batches JSONL (produced by prepare_sources.py).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("Finetune/data/processed/train_sft.jsonl"),
        help="Output JSONL for schema-valid training records.",
    )
    parser.add_argument(
        "--rejected",
        type=Path,
        default=Path("Finetune/data/processed/rejected.jsonl"),
        help="Output JSONL for rejected records (for DPO mining).",
    )
    parser.add_argument(
        "--stats",
        type=Path,
        default=Path("Finetune/outputs/distill_stats.json"),
        help="Output JSON summary report path.",
    )
    parser.add_argument(
        "--download-teacher",
        action="store_true",
        help="Auto-download Gemma 4 26B A4B GGUF (SHA-256 verified) into Subloc models/llm/.",
    )
    parser.add_argument(
        "--teacher-model",
        type=Path,
        default=None,
        help="Path to any local teacher GGUF file (e.g. gemma-4-31b, Qwen3-32B).",
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=None,
        help="Use an already-running OpenAI-compatible server instead of starting BuiltinEngine.",
    )
    parser.add_argument("--api-key", type=str, default="", help="Optional Bearer API key for --server-url.")
    parser.add_argument("--model-name", type=str, default=None, help="Override model id sent to chat completions.")
    parser.add_argument("--parallel", type=int, default=2, help="Concurrent requests (1..4, default 2).")
    parser.add_argument("--ctx-per-request", type=int, default=8192, help="Context tokens per parallel slot.")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "cuda", "vulkan"])
    parser.add_argument("--no-gpu", action="store_true", help="Run BuiltinEngine on CPU only.")
    parser.add_argument("--temperature", type=float, default=0.25, help="Teacher sampling temperature.")
    parser.add_argument("--retries", type=int, default=1, help="Validation retries per batch before rejecting.")
    parser.add_argument("--limit", type=int, default=None, help="Max new batches to distill (for smoke tests).")
    parser.add_argument(
        "--retry-rejected",
        action="store_true",
        help="Re-attempt batches previously recorded in rejected.jsonl.",
    )
    parser.add_argument("--log-every", type=int, default=10, help="Print progress every N completed batches.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.sources.is_file():
        print(f"Error: source batches file not found: {args.sources}", file=sys.stderr)
        return 2

    engine: BuiltinEngine | None = None
    try:
        engine, client, model_name, teacher_label = _resolve_server_and_model(args)
        stats = distill_batches(
            sources_path=args.sources,
            out_path=args.out,
            rejected_path=args.rejected,
            stats_path=args.stats,
            client=client,
            model_name=model_name,
            teacher_label=teacher_label,
            parallel=args.parallel,
            temperature=args.temperature,
            retries=args.retries,
            limit=args.limit,
            retry_rejected=args.retry_rejected,
            log_every=args.log_every,
            engine=engine,
        )
    except (RuntimeError, SublocError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if engine is not None:
            engine.stop()

    print("\nDistillation Summary:")
    print(f"  Valid    : {stats['valid']}/{stats['attempted']} ({stats['valid_rate_pct']:.1f}%) -> {stats['out']}")
    print(f"  Rejected : {stats['rejected_count']} -> {stats['rejected']}")
    print(f"  Skipped  : {stats['skipped_already_done']} (already done)")
    print(f"  Speed    : {stats['batches_per_min']:.1f} batch/min ({stats['elapsed_seconds']:.1f}s)")
    print(f"  Stats    : {args.stats}")
    if stats["stopped_early"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
