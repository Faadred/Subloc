"""Offline unit tests for `Finetune/scripts/dashboard.py` (no sockets or live daemon required)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_PATH = REPO_ROOT / "Finetune" / "scripts" / "dashboard.py"


def _load_dashboard_module() -> ModuleType:
    mod_name = "subloc_finetune_dashboard"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, DASHBOARD_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


dashboard = _load_dashboard_module()


@pytest.fixture(autouse=True)
def _reset_caches() -> None:
    dashboard.clear_caches()


def _make_train_record(
    batch_id: str,
    src_code: str,
    cues: list[tuple[int, str, str]],
    *,
    has_asr: bool = False,
    attempts: int = 1,
    teacher: str = "gemma-4-26B-A4B-it-Q4_K_M.gguf",
) -> dict[str, Any]:
    lines = [{"id": cid, "src": src, "text": ar} for cid, src, ar in cues]
    return {
        "messages": [
            {"role": "system", "content": "Translate subtitles into Arabic."},
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": json.dumps({"lines": lines}, ensure_ascii=False)},
        ],
        "meta": {
            "batch_id": batch_id,
            "src_code": src_code,
            "tgt_code": "ar",
            "has_asr": has_asr,
            "source_corpus": "opensubtitles_v2024",
            "teacher": teacher,
            "attempts": attempts,
        },
    }


def _make_rejected_record(
    batch_id: str,
    src_code: str,
    issue_codes: list[str],
    reasons: list[str] | None = None,
    *,
    omit_issue_codes: bool = False,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "batch_id": batch_id,
        "src_code": src_code,
        "tgt_code": "ar",
        "has_asr": False,
        "attempts": 2,
        "issues": [
            {
                "code": code,
                "message": (reasons[i] if reasons and i < len(reasons) else f"Issue: {code}"),
                "cue_id": 10 + i,
            }
            for i, code in enumerate(issue_codes)
        ],
    }
    if not omit_issue_codes:
        meta["issue_codes"] = issue_codes
    return {"messages": [], "meta": meta}


def _write_jsonl(path: Path, records: list[dict[str, Any]], *, trailing_partial: str = "") -> None:
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records) + trailing_partial
    path.write_text(content, encoding="utf-8")


def _set_mtime(path: Path, ts: float) -> None:
    os.utime(path, (ts, ts))


def test_collect_status_with_partial_tail_and_incremental_append(tmp_path: Path) -> None:
    now_ts = 1_700_000_500.0
    sources = tmp_path / "pilot_sources.jsonl"
    train = tmp_path / "train_sft.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    log = tmp_path / "distill.log"
    stats = tmp_path / "distill_stats.json"

    _write_jsonl(
        sources,
        [
            {"batch_id": "en-1", "src_code": "en", "tgt_code": "ar"},
            {"batch_id": "en-2", "src_code": "en", "tgt_code": "ar"},
            {"batch_id": "ja-1", "src_code": "ja", "tgt_code": "ar"},
            {"batch_id": "ko-1", "src_code": "ko", "tgt_code": "ar"},
            {"batch_id": "fr-1", "src_code": "fr", "tgt_code": "ar"},
            {"batch_id": "de-1", "src_code": "de", "tgt_code": "ar"},
            {"batch_id": "es-1", "src_code": "es", "tgt_code": "ar"},
            {"batch_id": "it-1", "src_code": "it", "tgt_code": "ar"},
            {"batch_id": "tr-1", "src_code": "tr", "tgt_code": "ar"},
            {"batch_id": "en-3", "src_code": "en", "tgt_code": "ar"},
        ],
    )

    rec1 = _make_train_record(
        "en-1",
        "en",
        [(i, f"Line {i}", f"سطر عربي {i}") for i in range(1, 11)],
        has_asr=True,
    )
    rec2 = _make_train_record(
        "ja-1",
        "ja",
        [(i, f"日本語 {i}", f"ترجمة يابانية {i}") for i in range(9, 19)],
        attempts=2,
    )
    rec2_line = json.dumps(rec2, ensure_ascii=False)
    # Simulate a partially-written trailing JSONL line.
    _write_jsonl(train, [rec1], trailing_partial=rec2_line[:120])
    _set_mtime(train, now_ts - 10)

    _write_jsonl(
        rejected,
        [
            _make_rejected_record("ko-1", "ko", ["duplicate_id", "missing_id"], ["Dup 16", "Miss 33"]),
            _make_rejected_record("fr-1", "fr", ["latin_word_leak"], omit_issue_codes=True),
            _make_rejected_record("de-1", "de", ["persian_letter_leak"]),
            _make_rejected_record("es-1", "es", ["suspicious_truncation"]),
        ],
    )
    _set_mtime(rejected, now_ts - 20)

    log.write_text(
        "Starting built-in llama-server...\r\n"
        "  [4/10] valid=1 (25.0%) rejected=3 speed=12.0 batch/min ETA=0.5 min\r"
        "  [5/10] valid=1 (20.0%) rejected=4 speed=10.0 batch/min ETA=0.5 min\r",
        encoding="utf-8",
    )
    _set_mtime(log, now_ts - 15)

    stats.write_text(json.dumps({"parallel": 2, "temperature": 0.25, "batches_per_min": 8.0}), encoding="utf-8")

    snap = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        check_process=lambda: True,
        now=now_ts,
    )

    assert snap["progress"]["total_batches"] == 10
    assert snap["progress"]["valid_batches"] == 1
    assert snap["progress"]["rejected_batches"] == 4
    assert snap["progress"]["done_batches"] == 5
    assert snap["progress"]["remaining_batches"] == 5
    assert snap["progress"]["total_cues"] == 10
    assert snap["progress"]["asr_batches"] == 1
    assert snap["progress"]["skipped_partial_lines"] == 1
    assert snap["progress"]["pass_rate_pct"] == 20.0
    assert snap["health"]["status"] == "warning"  # 5 done and pass_rate < 70%

    assert snap["speed"]["batches_per_min"] == 10.0
    assert snap["speed"]["source"] == "log"
    assert snap["speed"]["eta_minutes"] == 0.5
    assert snap["meta"]["parallel"] == 2
    assert snap["meta"]["latest_batch"]["batch_id"] == "en-1"
    assert len(snap["samples"]) == 8
    assert snap["samples"][0]["ar"] == "سطر عربي 1"

    # Latest 3 rejected items are returned newest-first.
    latest_rej = snap["issues"]["latest_rejected"]
    assert [r["batch_id"] for r in latest_rej] == ["es-1", "de-1", "fr-1"]
    assert snap["issues"]["counts"] == {
        "duplicate_id": 1,
        "missing_id": 1,
        "latin_word_leak": 1,
        "persian_letter_leak": 1,
        "suspicious_truncation": 1,
    }

    # Now finish writing rec2 and verify incremental scan picks it up cleanly without double-counting rec1.
    _write_jsonl(train, [rec1, rec2])
    _set_mtime(train, now_ts - 2)
    snap2 = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        check_process=lambda: True,
        now=now_ts,
    )
    assert snap2["progress"]["valid_batches"] == 2
    assert snap2["progress"]["total_cues"] == 20
    assert snap2["progress"]["skipped_partial_lines"] == 0
    assert snap2["meta"]["latest_batch"]["batch_id"] == "ja-1"
    assert len(snap2["samples"]) == 8
    assert snap2["samples"][0]["src"] == "日本語 9"
    assert snap2["samples"][0]["ar"] == "ترجمة يابانية 9"

    # Language breakdown reflects source targets and completed counts.
    lang_map = {row["src_code"]: row for row in snap2["languages"]}
    assert lang_map["en"]["target"] == 3
    assert lang_map["en"]["valid"] == 1
    assert lang_map["ja"]["done"] == 1
    assert lang_map["ja"]["progress_pct"] == 100.0


def test_health_status_transitions(tmp_path: Path) -> None:
    now_ts = 1_700_001_000.0
    sources = tmp_path / "pilot_sources.jsonl"
    train = tmp_path / "train_sft.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    log = tmp_path / "distill.log"
    stats = tmp_path / "distill_stats.json"

    _write_jsonl(sources, [{"batch_id": f"b-{i}", "src_code": "en", "tgt_code": "ar"} for i in range(6)])
    _write_jsonl(train, [_make_train_record("b-0", "en", [(1, "Hi", "مرحبًا")])])
    _set_mtime(train, now_ts - 30)

    # Healthy when llama running and <5 batches done even with low pass rate.
    _write_jsonl(rejected, [_make_rejected_record("b-1", "en", ["missing_id"])])
    _set_mtime(rejected, now_ts - 30)
    s_healthy = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        check_process=lambda: True,
        now=now_ts,
    )
    assert s_healthy["health"]["status"] == "healthy"

    # Healthy when llama stopped but file updated within 120s.
    s_recent = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        check_process=lambda: False,
        now=now_ts,
    )
    assert s_recent["health"]["status"] == "healthy"

    # Warning when llama running and no update for 120-360s.
    _set_mtime(train, now_ts - 200)
    _set_mtime(rejected, now_ts - 200)
    s_quiet = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        check_process=lambda: True,
        now=now_ts,
    )
    assert s_quiet["health"]["status"] == "warning"

    # Stalled when llama stopped and no update for >180s.
    s_stalled = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        check_process=lambda: False,
        now=now_ts,
    )
    assert s_stalled["health"]["status"] == "stalled"

    # Warning when log contains out of memory.
    log.write_text("CUDA out of memory while allocating tensor\n", encoding="utf-8")
    _set_mtime(log, now_ts - 5)
    s_oom = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        check_process=lambda: True,
        now=now_ts,
    )
    assert s_oom["health"]["status"] == "warning"
    assert s_oom["health"]["log_alert"]

    # Completed when valid + rejected >= total_batches.
    _write_jsonl(
        train,
        [_make_train_record(f"b-{i}", "en", [(1, "Hi", "مرحبًا")]) for i in range(5)],
    )
    _set_mtime(train, now_ts - 500)
    s_done = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        check_process=lambda: False,
        now=now_ts,
    )
    assert s_done["health"]["status"] == "completed"
    assert s_done["speed"]["eta_minutes"] == 0.0


def test_speed_fallback_to_stats_json(tmp_path: Path) -> None:
    sources = tmp_path / "pilot_sources.jsonl"
    train = tmp_path / "train_sft.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    log = tmp_path / "distill.log"
    stats = tmp_path / "distill_stats.json"

    _write_jsonl(sources, [{"batch_id": f"b-{i}", "src_code": "en", "tgt_code": "ar"} for i in range(20)])
    _write_jsonl(train, [_make_train_record("b-0", "en", [(1, "Hello", "أهلًا")])])
    stats.write_text(json.dumps({"batches_per_min": 15.0, "teacher": "teacher.gguf"}), encoding="utf-8")

    snap = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        check_process=lambda: True,
    )
    assert snap["speed"]["source"] == "stats"
    assert snap["speed"]["batches_per_min"] == 15.0
    assert snap["speed"]["eta_minutes"] == round(19 / 15.0, 1)


def test_load_log_summary_supports_utf16le_powershell_log(tmp_path: Path) -> None:
    log = tmp_path / "distill.log"
    content = (
        "Starting built-in llama-server...\r\n"
        "Distillation starting: 100 pending batch(es)\r\n"
        "  [40/100] valid=38 (95.0%) rejected=2 speed=16.2 batch/min ETA=3.7 min\r\n"
    )
    log.write_bytes(b"\xff\xfe" + content.encode("utf-16-le"))
    summary = dashboard._load_log_summary(log)
    assert summary["exists"] is True
    assert len(summary["lines"]) == 3
    assert summary["latest_progress"] is not None
    assert summary["latest_progress"]["done"] == 40
    assert summary["latest_progress"]["speed_bpm"] == 16.2
    assert summary["latest_progress"]["eta_min"] == 3.7


def test_is_llama_server_running_safe_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("tasklist unavailable")

    monkeypatch.setattr(dashboard, "proc_run", boom)
    assert dashboard.is_llama_server_running() is False


def test_render_html_contains_theme_and_arabic_guide() -> None:
    html = dashboard.render_html()
    # Arabic RTL & Subloc palette tokens
    assert 'lang="ar" dir="rtl"' in html
    for color in ("#0d0e10", "#15171a", "#2b2f35", "#f5c542", "#5cc489", "#e8a33d", "#e5616a"):
        assert color in html

    # Interactive guide button & all required guide sections
    for text in (
        "اشرح لي ما أراه",
        "كيف أعرف أنه يشتغل صح الآن؟",
        "هل وجود «دفعات مرفوضة» يعني فيه مشكلة؟",
        "شرح رموز الرفض",
        "متى أتدخل أو أوقف؟",
        "ماذا بعد 100%؟",
        "بيانات مجانية لمرحلة DPO",
        "WSL2",
        "Heretic",
        "BF16 LoRA SFT",
        "GGUF + imatrix",
    ):
        assert text in html, f"Missing expected guide text: {text}"

    # All requested rejection codes explained
    for code in (
        "duplicate_id",
        "missing_id",
        "latin_leak",
        "truncation",
        "persian_char",
        "src_mismatch",
        "wrong_order",
        "invalid_json",
    ):
        assert code in html, f"Missing rejection code in HTML guide: {code}"

    # Per-card inline explainer badges + Pause/Resume + read-only notice
    assert html.count('class="info-badge"') >= 7
    assert 'id="pause-btn"' in html
    assert "وضع القراءة فقط 100%" in html
    assert "/api/status" in html


def test_multi_target_language_pairs_preserved(tmp_path: Path) -> None:
    sources = tmp_path / "pilot_sources.jsonl"
    train = tmp_path / "train_sft.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    log = tmp_path / "distill.log"
    stats = tmp_path / "distill_stats.json"

    _write_jsonl(
        sources,
        [
            {"batch_id": "en-ar-1", "src_code": "en", "tgt_code": "ar"},
            {"batch_id": "en-fr-1", "src_code": "en", "tgt_code": "fr"},
            {"batch_id": "ar-en-1", "src_code": "ar", "tgt_code": "en"},
            {"batch_id": "ja-ar-1", "src_code": "ja", "tgt_code": "ar"},
        ],
    )
    ar_en_rec = {
        "messages": [
            {"role": "system", "content": "Translate into English."},
            {"role": "user", "content": "prompt"},
            {
                "role": "assistant",
                "content": json.dumps({"lines": [{"id": 1, "src": "مرحبًا", "text": "Hello"}]}, ensure_ascii=False),
            },
        ],
        "meta": {"batch_id": "ar-en-1", "src_code": "ar", "tgt_code": "en", "has_asr": False, "attempts": 1},
    }
    en_fr_rec = {
        "messages": [
            {"role": "system", "content": "Translate into French."},
            {"role": "user", "content": "prompt"},
            {
                "role": "assistant",
                "content": json.dumps({"lines": [{"id": 1, "src": "Hello", "text": "Bonjour"}]}, ensure_ascii=False),
            },
        ],
        "meta": {"batch_id": "en-fr-1", "src_code": "en", "tgt_code": "fr", "has_asr": False, "attempts": 1},
    }
    _write_jsonl(train, [ar_en_rec, en_fr_rec])

    snap = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        check_process=lambda: True,
    )
    by_pair = {row["pair"]: row for row in snap["languages"]}
    assert "ar → ar" not in by_pair
    assert set(by_pair) == {"en → ar", "en → fr", "ar → en", "ja → ar"}
    assert by_pair["ar → en"]["tgt_code"] == "en"
    assert by_pair["ar → en"]["done"] == 1
    assert by_pair["ar → en"]["label_ar"] == "العربية ← الإنجليزية"
    assert by_pair["en → fr"]["done"] == 1
    assert by_pair["en → ar"]["done"] == 0
    assert snap["samples"][0]["tgt_code"] == "fr"


def test_collect_status_all_files_missing(tmp_path: Path) -> None:
    snap = dashboard.collect_status(
        sources_path=tmp_path / "missing_sources.jsonl",
        train_path=tmp_path / "missing_train.jsonl",
        rejected_path=tmp_path / "missing_rejected.jsonl",
        log_path=tmp_path / "missing_distill.log",
        stats_path=tmp_path / "missing_stats.json",
        check_process=lambda: False,
    )
    assert snap["health"]["status"] == "stalled"
    assert snap["progress"]["total_batches"] == 0
    assert snap["progress"]["done_batches"] == 0
    assert snap["progress"]["pass_rate_pct"] is None
    assert snap["speed"]["eta_minutes"] is None
    assert snap["languages"] == []
    assert snap["samples"] == []
    assert snap["log"]["lines"] == []
    assert not any(snap["files"].values())


def test_render_html_no_unsafe_dom_sinks() -> None:
    html = dashboard.render_html()
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in html, f"Unsafe DOM sink found in dashboard HTML: {sink}"
    assert "أزواج اللغات" in html
    assert "تحديث ملفات نشط" in html
    assert 'arTd.setAttribute("dir", s.tgt_code === "ar" ? "rtl" : "auto")' in html


def test_no_invisible_direction_marks_in_dashboard_files() -> None:
    invisible = {
        chr(c) for c in (0x200E, 0x200F, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069)
    }
    for path in (DASHBOARD_PATH, Path(__file__)):
        assert not (invisible & set(path.read_text(encoding="utf-8"))), f"Invisible bidi char in {path}"


def test_parse_gpu_csv_and_collect_gpu_status_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    parsed = dashboard.parse_gpu_csv("NVIDIA GeForce RTX 4090, 87, 17408, 24564, 71.5, 342.8\n")
    assert parsed is not None
    assert parsed["name"] == "NVIDIA GeForce RTX 4090"
    assert parsed["util_pct"] == 87.0
    assert parsed["vram_used_gb"] == 17.0
    assert parsed["vram_total_gb"] == 23.99
    assert parsed["temp_c"] == 71.5
    assert parsed["power_w"] == 342.8

    na_parsed = dashboard.parse_gpu_csv("RTX 4090, [N/A], 2048, 24564, 45, [N/A]\n")
    assert na_parsed is not None
    assert na_parsed["util_pct"] is None
    assert na_parsed["power_w"] is None
    assert na_parsed["vram_used_gb"] == 2.0

    assert dashboard.parse_gpu_csv("malformed line") is None

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("nvidia-smi missing")

    monkeypatch.setattr(dashboard, "proc_run", boom)
    assert dashboard.collect_gpu_status() is None


def test_parse_train_log_metrics_curve_masking_and_errors() -> None:
    sample_log = (
        "=== MANDATORY LABEL MASKING SANITY CHECK (sample 0) ===\n"
        "Total tokens    : 612 (masked=410, unmasked=202)\n"
        "Masked prompt   : <|turn>user\\nTranslate subtitles\n"
        'Unmasked target : {"lines": [{"id": 1, "text": "مرحبا"}]}\n'
        "=======================================================\n"
        "  5%|#         | 10/224 [02:45<58:50, 16.5s/it]\r"
        "  9%|##        | 20/224 [05:30<56:00, 16.5s/it]\r"
        "{'loss': 13.42, 'grad_norm': 2.1, 'learning_rate': 0.00015, 'epoch': 0.09}\n"
        " 20%|####      | 45/224 [12:30<49:10, 16.5s/it]\r"
        "{'loss': 2.13, 'learning_rate': 0.00012, 'epoch': 0.42}\n"
        "{'eval_loss': 1.98, 'eval_runtime': 14.2, 'epoch': 0.42}\n"
        " 50%|##########| 112/224 [30:10<30:05, 16.1s/it]\r"
        "{'loss': 1.24, 'learning_rate': 8.0e-05, 'epoch': 1.00}\n"
        "{'eval_loss': 1.31, 'eval_runtime': 13.8, 'epoch': 1.00}\n"
    )
    parsed = dashboard.parse_train_log(sample_log)
    assert parsed["step"] == 112
    assert parsed["total_steps"] == 224
    assert parsed["progress_pct"] == 50.0
    assert parsed["epoch"] == 1.0
    assert parsed["latest_loss"] == 1.24
    assert parsed["latest_eval_loss"] == 1.31
    assert parsed["learning_rate"] == pytest.approx(8e-5)
    assert parsed["eta_text"] == "30:05"
    assert parsed["masking_verified"] is True
    assert parsed["has_nan"] is False
    assert parsed["has_oom"] is False
    assert parsed["loss_history"] == [
        {"step": 20, "loss": 13.42},
        {"step": 45, "loss": 2.13},
        {"step": 112, "loss": 1.24},
    ]
    assert parsed["eval_history"] == [
        {"step": 45, "loss": 1.98},
        {"step": 112, "loss": 1.31},
    ]

    # Verify NaN, OOM, and failed masking detection.
    bad_log = (
        "=== MANDATORY LABEL MASKING SANITY CHECK (sample 0) ===\n"
        "RuntimeError: train_dataset[0]: ZERO tokens masked (-100)! Prompt masking is broken.\n"
        "{'loss': nan, 'learning_rate': 0.0002, 'epoch': 0.1}\n"
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
    )
    bad = dashboard.parse_train_log(bad_log)
    assert bad["masking_verified"] is False
    assert bad["has_nan"] is True
    assert bad["has_oom"] is True

    # Verify loss curve downsampling cap (~200 points).
    many_lines = "\n".join(
        f"{{'step': {i}, 'loss': {max(0.5, 5.0 - i * 0.01):.3f}, 'epoch': {i / 350:.3f}}}" for i in range(1, 351)
    )
    capped = dashboard.parse_train_log(many_lines)
    assert len(capped["loss_history"]) == 200
    assert capped["loss_history"][0]["step"] == 1
    assert capped["loss_history"][-1]["step"] == 350


def test_collect_status_phase2_auto_detection_artifacts_and_health(tmp_path: Path) -> None:
    now_ts = 1_700_005_000.0
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    sources = tmp_path / "pilot_sources.jsonl"
    train = tmp_path / "train_sft.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    log = out_dir / "distill.log"
    stats = out_dir / "distill_stats.json"

    fake_gpu = {
        "name": "NVIDIA GeForce RTX 4090",
        "util_pct": 96.0,
        "vram_used_gb": 17.5,
        "vram_total_gb": 24.0,
        "vram_pct": 72.9,
        "temp_c": 69.0,
        "power_w": 360.0,
    }

    # Initially idle (no Phase 2 files exist).
    s_idle = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        outputs_dir=out_dir,
        check_process=lambda: False,
        check_gpu=lambda: fake_gpu,
        now=now_ts,
    )
    assert s_idle["phase2"]["active"] is False
    assert s_idle["phase2"]["health"]["status"] == "idle"
    assert len(s_idle["phase2"]["stages"]) == 5

    # Active SFT stage with tqdm \r redraws + masking verified + dict losses.
    (out_dir / "setup_wsl.log").write_text("Setup complete\n", encoding="utf-8")
    _set_mtime(out_dir / "setup_wsl.log", now_ts - 900)
    (out_dir / "heretic.log").write_text("KL divergence: 0.04\n", encoding="utf-8")
    _set_mtime(out_dir / "heretic.log", now_ts - 600)
    sft_log = out_dir / "train_sft.log"
    sft_log.write_text(
        "=== MANDATORY LABEL MASKING SANITY CHECK (sample 0) ===\n"
        "Masked prompt   : <|turn>user\\nHello\n"
        'Unmasked target : {"lines": [{"id": 1, "text": "أهلا"}]}\n'
        " 10%|#         | 22/224 [05:00<45:00, 13.6s/it]\r"
        " 20%|##        | 45/224 [10:00<40:00, 13.4s/it]\r"
        " 30%|###       | 67/224 [15:00<35:00, 13.4s/it]\n"
        "{'loss': 1.85, 'learning_rate': 0.0001, 'epoch': 0.60}\n",
        encoding="utf-8",
    )
    _set_mtime(sft_log, now_ts - 10)

    s_sft = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        outputs_dir=out_dir,
        check_process=lambda: False,
        check_gpu=lambda: fake_gpu,
        now=now_ts,
    )
    p2 = s_sft["phase2"]
    assert p2["active"] is True
    assert p2["active_stage"] == "sft"
    assert p2["health"]["status"] == "running"
    stage_states = {st["id"]: st["state"] for st in p2["stages"]}
    assert stage_states == {
        "setup": "done",
        "heretic": "done",
        "sft": "active",
        "export": "waiting",
        "eval": "waiting",
    }
    # Collapsed \r progress line keeps only the crisp final segment (67/224).
    assert any("67/224" in line for line in p2["log"]["lines"])
    assert not any("22/224" in line for line in p2["log"]["lines"])
    assert p2["training"]["masking_verified"] is True
    assert p2["training"]["latest_loss"] == 1.85
    assert p2["gpu"]["util_pct"] == 96.0

    # Stalled detection (> 15 min without any Phase 2 log update AND GPU 0%).
    _set_mtime(out_dir / "setup_wsl.log", now_ts - 1500)
    _set_mtime(out_dir / "heretic.log", now_ts - 1200)
    _set_mtime(sft_log, now_ts - 1000)
    idle_gpu = {**fake_gpu, "util_pct": 0.0}
    s_stalled = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        outputs_dir=out_dir,
        check_process=lambda: False,
        check_gpu=lambda: idle_gpu,
        now=now_ts,
    )
    assert s_stalled["phase2"]["health"]["status"] == "stalled"

    # GGUF artifacts + eval report + phase2_status.json done.
    q4 = out_dir / "Subloc-Gemma4-E4B-pilot-Q4_K_M.gguf"
    q6 = out_dir / "Subloc-Gemma4-E4B-pilot-Q6_K.gguf"
    q4.write_bytes(b"0" * 1024)
    q6.write_bytes(b"0" * 2048)
    _set_mtime(q4, now_ts - 30)
    _set_mtime(q6, now_ts - 20)
    report_lines = [f"Eval line {i}" for i in range(1, 55)]
    (out_dir / "pilot_eval_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    (out_dir / "phase2_status.json").write_text(
        json.dumps({"stage": "done", "stage_index": 5, "detail": "All done", "updated_at": now_ts - 5}),
        encoding="utf-8",
    )

    s_done = dashboard.collect_status(
        sources_path=sources,
        train_path=train,
        rejected_path=rejected,
        log_path=log,
        stats_path=stats,
        outputs_dir=out_dir,
        check_process=lambda: False,
        check_gpu=lambda: fake_gpu,
        now=now_ts,
    )
    p2_done = s_done["phase2"]
    assert p2_done["health"]["status"] == "completed"
    assert all(st["state"] == "done" for st in p2_done["stages"])
    assert [g["quant"] for g in p2_done["gguf_files"]] == ["Q4_K_M", "Q6_K"]
    assert p2_done["eval_report"]["exists"] is True
    assert len(p2_done["eval_report"]["lines"]) == 40
    assert p2_done["eval_report"]["lines"][0] == "Eval line 1"


def test_render_html_includes_phase2_tabs_svg_chart_and_guide() -> None:
    html = dashboard.render_html()
    for text in (
        "المرحلة 1 · التقطير",
        "المرحلة 2 · التدريب وGGUF",
        "كيف أعرف أن التدريب يشتغل صح؟",
        "وش معنى المراحل الخمس؟",
        "متى أتدخل؟",
        "KL Divergence",
        "CUDA OOM",
        "NaN loss",
        "85°C",
        "15 دقيقة",
        "document.createElementNS",
        "http://www.w3.org/2000/svg",
        "p2-loss-chart",
        "p2-stepper",
        "p2-gguf-list",
        "p2-log-box",
    ):
        assert text in html, f"Missing expected Phase 2 UI element/text: {text}"
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in html, f"Unsafe DOM sink found: {sink}"
    assert html.count('class="info-badge"') >= 14
