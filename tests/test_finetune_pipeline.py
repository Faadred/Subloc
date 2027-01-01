"""Offline synthetic unit tests for Finetune/scripts/prepare_sources.py and distill_local.py."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "Finetune" / "scripts"


def _load_script(name: str) -> ModuleType:
    path = _SCRIPTS_DIR / f"{name}.py"
    mod_name = f"subloc_finetune_{name}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


prep = _load_script("prepare_sources")
distill = _load_script("distill_local")
validator = _load_script("schema_validator")


# ---------------------------------------------------------------------------
# prepare_sources.py tests
# ---------------------------------------------------------------------------


def test_clean_line_and_dedupe_strips_tags_and_drops_spam():
    raw = [
        "<i>Hello,</i> {\\an8}world!   ",
        "Hello, world!",  # exact consecutive duplicate
        "Visit https://example.com for subtitles",
        "Downloaded from OpenSubtitles.org",
        "Synced by Someone",
        "Subscene release team",
        "Hi",  # too short (< 3 chars)
        "x" * 225,  # too long (> 220 chars)
        "...",  # no alphanumeric chars
        "Follow @fakehandle",
        "Thank you so much.",
        "Meet me at the train station tonight.",
        "Thank you so much.",
        "The weather feels calm this evening.",
        "Thank you so much.",
        "We should buy bread on the way home.",
        "Thank you so much.",
        "Call me once you reach the platform.",
        "Thank you so much.",
        "Keep the window slightly open please.",
        "Thank you so much.",  # non-consecutive boilerplate (> 5 repeats)
        "わかった",  # short valid Japanese line
        "알았어",  # short valid Korean line
    ]
    cleaned = prep.clean_and_dedupe(raw)
    assert cleaned[0] == "Hello, world!"
    assert "Meet me at the train station tonight." in cleaned
    assert "わかった" in cleaned
    assert "알았어" in cleaned
    # Watermarks, URLs, credits, short/long, punctuation-only, and boilerplate spam must be dropped.
    joined = "\n".join(cleaned).lower()
    for banned in ("opensubtitles", "subscene", "https://", "synced by", "follow @", "thank you so much"):
        assert banned not in joined


def test_allocate_batch_plan_matches_dataset_mix():
    plan = prep.allocate_batch_plan(2000)
    assert sum(plan.values()) == 2000

    ar_total = sum(v for (_, tgt), v in plan.items() if tgt == "ar")
    ret_total = sum(v for (_, tgt), v in plan.items() if tgt != "ar")
    assert ar_total == 1800  # 90%
    assert ret_total == 200  # 10%

    assert plan[("en", "ar")] == 720  # 40% of 1800
    assert plan[("ja", "ar")] == 450  # 25% of 1800
    assert plan[("ko", "ar")] == 270  # 15% of 1800
    assert plan[("tr", "ar")] == 180  # 10% of 1800
    assert sum(plan[(lg, "ar")] for lg in ("it", "es", "fr", "de")) == 180  # 10% of 1800

    for pair in (("en", "es"), ("en", "fr"), ("en", "de"), ("ja", "en"), ("ar", "en")):
        assert plan[pair] == 40


def test_prepare_sources_offline_window_packing_and_zero_eval_overlap(tmp_path: Path):
    local_dir = tmp_path / "local"
    local_dir.mkdir()

    # Create synthetic multi-language files (including exact duplicate with punctuation difference).
    en_lines = [f"We should check the signal near platform {i}, and wait for the conductor." for i in range(1, 140)]
    en_lines.append("We should check the signal near platform 1 and wait for the conductor")  # dup variant
    (local_dir / "en.txt").write_text("\n".join(en_lines), encoding="utf-8")

    ja_lines = [f"第{i}番の列車が、まもなく到着しますから準備してください。" for i in range(1, 120)]
    (local_dir / "ja.txt").write_text("\n".join(ja_lines), encoding="utf-8")

    ko_lines = [f"{i}번 승강장에서 기다리다가, 기차가 오면 바로 타세요." for i in range(1, 100)]
    (local_dir / "ko.txt").write_text("\n".join(ko_lines), encoding="utf-8")

    tr_lines = [f"İstasyon {i} önünde bekle, tren gelince hemen bana haber ver." for i in range(1, 100)]
    (local_dir / "tr.txt").write_text("\n".join(tr_lines), encoding="utf-8")

    for eu_lang, prefix in (
        ("it", "Ci vediamo alla stazione numero"),
        ("es", "Nos vemos en la estación número"),
        ("fr", "On se retrouve à la gare numéro"),
        ("de", "Wir treffen uns am Bahnhof Nummer"),
    ):
        (local_dir / f"{eu_lang}.txt").write_text(
            "\n".join(f"{prefix} {i} sebelum domani mattina." for i in range(1, 90)),
            encoding="utf-8",
        )

    ar_lines = [f"سألتقي بك عند المحطة رقم {i} قبل أن يغادر القطار." for i in range(1, 80)]
    (local_dir / "ar.txt").write_text("\n".join(ar_lines), encoding="utf-8")

    # Also test SRT ingestion via subloc.subparse.
    srt_text = (
        "1\n00:00:01,000 --> 00:00:03,000\n<i>Extra SRT dialogue line number one.</i>\n\n"
        "2\n00:00:03,500 --> 00:00:05,500\nDownloaded from OpenSubtitles.org\n\n"
        "3\n00:00:06,000 --> 00:00:08,000\nExtra SRT dialogue line number two.\n"
    )
    (local_dir / "bonus_en.srt").write_text(srt_text, encoding="utf-8")

    out_path = tmp_path / "pilot_sources.jsonl"
    eval_path = tmp_path / "gold_eval_sources.jsonl"
    raw_dir = tmp_path / "raw_cache"

    stats = prep.prepare_sources(
        batches=60,
        eval_lines=45,
        out_path=out_path,
        eval_out_path=eval_path,
        raw_dir=raw_dir,
        seed=42,
        local_dir=local_dir,
        offline=True,
    )
    assert stats["batches"] == 60
    assert stats["eval_lines"] == 45
    assert stats["missing_pairs"] == []

    eval_records = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line]
    train_records = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(eval_records) == 45
    assert len(train_records) == 60

    eval_hashes = {r["sha256"] for r in eval_records}
    for rec in train_records:
        assert len(rec["before"]) <= prep.CONTEXT_BEFORE
        assert len(rec["after"]) <= prep.CONTEXT_AFTER
        assert 10 <= len(rec["batch"]) <= prep.DEFAULT_BATCH_SIZE
        for section in ("before", "batch", "after"):
            for item in rec[section]:
                assert "max_chars" not in item
                assert prep.line_sha256(item["text"]) not in eval_hashes

    # Check ASR variety exists across 60 batches.
    assert 0 < stats["asr_batches"] < 60
    assert stats["continues_batches"] > 0


def test_stream_gzip_stops_early_at_max_lines():
    # Generate a payload whose compressed size exceeds DEFAULT_STREAM_CHUNK (64 KiB) so early stop is exercised.
    raw_text = (
        "\n".join(f"Synthetic line {i:06d} hex={(i * 2654435761) & 0xFFFFFFFF:08x} dialogue." for i in range(1, 20000))
        + "\n"
    )
    gz_bytes = gzip.compress(raw_text.encode("utf-8"))
    assert len(gz_bytes) > 128 * 1024

    class _ChunkedStream(httpx.SyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self.payload = payload
            self.bytes_yielded = 0

        def __iter__(self):
            for i in range(0, len(self.payload), 8192):
                chunk = self.payload[i : i + 8192]
                self.bytes_yielded += len(chunk)
                yield chunk

    stream = _ChunkedStream(gz_bytes)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=stream))
    with httpx.Client(transport=transport) as client:
        lines, read_bytes = prep.stream_gzip_text_lines(
            "https://example.test/en.txt.gz",
            max_lines=25,
            max_download_bytes=1024 * 1024,
            http_client=client,
        )
    assert len(lines) == 25
    assert read_bytes < len(gz_bytes)

    # Also verify max_download_bytes cap stops reading before finishing the archive.
    stream2 = _ChunkedStream(gz_bytes)
    transport2 = httpx.MockTransport(lambda request: httpx.Response(200, stream=stream2))
    with httpx.Client(transport=transport2) as client:
        lines2, read_bytes2 = prep.stream_gzip_text_lines(
            "https://example.test/en.txt.gz",
            max_lines=50000,
            max_download_bytes=32 * 1024,
            http_client=client,
        )
    assert len(lines2) > 0
    assert read_bytes2 < len(gz_bytes)


def test_stream_jesc_extracts_ja_and_en_and_stops_early():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        rows = "\n".join(f"Hello traveler number {i}.\tこんにちは旅人さん{i}番。" for i in range(1, 500)).encode(
            "utf-8"
        )
        info = tarfile.TarInfo(name="raw/raw")
        info.size = len(rows)
        tf.addfile(info, io.BytesIO(rows))
    tar_bytes = buf.getvalue()

    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=tar_bytes))
    with httpx.Client(transport=transport) as client:
        ja_lines, en_lines, read_bytes = prep.stream_jesc_lines(
            "https://example.test/raw.tar.gz",
            max_lines=30,
            max_download_bytes=1024 * 1024,
            http_client=client,
        )
    assert len(ja_lines) == 30
    assert len(en_lines) == 30
    assert ja_lines[0].startswith("こんにちは")
    assert en_lines[0].startswith("Hello traveler")
    assert read_bytes > 0


# ---------------------------------------------------------------------------
# distill_local.py tests
# ---------------------------------------------------------------------------


def _synthetic_source_batch(batch_id: str, src_code: str = "en", tgt_code: str = "ar") -> dict[str, Any]:
    return {
        "batch_id": batch_id,
        "src_code": src_code,
        "tgt_code": tgt_code,
        "source_corpus": "synthetic",
        "has_asr": False,
        "before": [{"id": 1, "text": "Good morning before the batch starts."}],
        "batch": [
            {"id": 2, "text": "Are you ready to leave for Tokyo right now?"},
            {"id": 3, "text": "Yes, I packed everything in the blue bag."},
        ],
        "after": [{"id": 4, "text": "Wait by the door for one minute."}],
    }


class _FakeLMStudio:
    def __init__(self, responses: dict[str, list[str]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
        reasoning: str | None = "none",
    ) -> str:
        user_text = messages[-1]["content"]
        # Match batch by unique text snippet inside the prompt.
        key = next(k for k in self.responses if k in user_text)
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "json_schema": json_schema,
                "temperature": temperature,
                "reasoning": reasoning,
                "key": key,
            }
        )
        queue = self.responses[key]
        return queue.pop(0) if len(queue) > 1 else queue[0]


def test_distill_valid_clean_output_retry_reject_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    awake_events: list[bool] = []
    monkeypatch.setattr(distill, "keep_awake", lambda on: awake_events.append(on))

    class _FakeEngine:
        def __init__(self) -> None:
            self.stopped = False

        def stop(self) -> None:
            self.stopped = True

    engine = _FakeEngine()

    b1 = _synthetic_source_batch("en-ar-00001")
    b1["batch"][0]["text"] = "Marker-B1 Are you ready to leave for Tokyo now?"
    b2 = _synthetic_source_batch("en-ar-00002")
    b2["batch"][0]["text"] = "Marker-B2 Please check the schedule carefully tonight."
    b3 = _synthetic_source_batch("en-ar-00003")
    b3["batch"][0]["text"] = "Marker-B3 Meet me near the harbor at sunset."

    sources_path = tmp_path / "sources.jsonl"
    out_path = tmp_path / "train_sft.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    stats_path = tmp_path / "distill_stats.json"
    sources_path.write_text(
        "\n".join(json.dumps(b, ensure_ascii=False) for b in (b1, b2, b3)) + "\n",
        encoding="utf-8",
    )

    good_b1 = json.dumps(
        {
            "lines": [
                {
                    "id": 2,
                    "src": "Marker-B1 Are",
                    # Contains kasra feminine (أنتِ) and Persian letters (ک, ی, چ) to verify clean_output().
                    "text": "هل أنتِ مستعدة لمغادرة طوکیو الآن؟ هذا جید وجمیل چداً.",
                },
                {
                    "id": 3,
                    "src": "Yes, I packed",
                    "text": "نعم، وضعت کل شيء لکِ في الحقیبة الزرقاء.",
                },
            ]
        },
        ensure_ascii=False,
    )
    bad_b2_first = json.dumps(
        {"lines": [{"id": 2, "src": "Marker-B2 Please", "text": "يرجى التحقق."}]},  # missing id 3
        ensure_ascii=False,
    )
    good_b2_retry = json.dumps(
        {
            "lines": [
                {"id": 2, "src": "Marker-B2 Please", "text": "يرجى التحقق من الجدول بعناية هذه الليلة."},
                {"id": 3, "src": "Yes, I packed", "text": "نعم، حزمت كل شيء في الحقيبة الزرقاء."},
            ]
        },
        ensure_ascii=False,
    )
    always_bad_b3 = json.dumps(
        {"lines": [{"id": 2, "src": "Marker-B3 Meet", "text": "قابلني في Tokyo."}]},  # missing + Latin leak
        ensure_ascii=False,
    )

    fake_client = _FakeLMStudio(
        {
            "Marker-B1": [good_b1],
            "Marker-B2": [bad_b2_first, good_b2_retry],
            "Marker-B3": [always_bad_b3],
        }
    )

    stats = distill.distill_batches(
        sources_path=sources_path,
        out_path=out_path,
        rejected_path=rejected_path,
        stats_path=stats_path,
        client=fake_client,  # type: ignore[arg-type]
        model_name="fake-gemma-4-26b",
        teacher_label="gemma-4-26B-A4B-it-Q4_K_M.gguf",
        parallel=1,
        temperature=0.25,
        retries=1,
        engine=engine,  # type: ignore[arg-type]
    )

    assert awake_events == [True, False]
    assert engine.stopped is True
    assert stats["attempted"] == 3
    assert stats["valid"] == 2
    assert stats["rejected_count"] == 1
    assert stats_path.is_file()

    # Check exact Subloc chat params (temperature=0.25, reasoning="none", schema_for).
    first_call = next(c for c in fake_client.calls if c["key"] == "Marker-B1")
    assert first_call["temperature"] == 0.25
    assert first_call["reasoning"] == "none"
    assert first_call["json_schema"]["properties"]["lines"]["minItems"] == 2

    # Verify clean output records pass schema_validator and applied visible feminine ي + Persian cleanup.
    valid_records = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(valid_records) == 2
    for rec in valid_records:
        res = validator.validate_record(rec)
        assert res.valid, res.issues
    b1_rec = next(r for r in valid_records if r["meta"]["batch_id"] == "en-ar-00001")
    b1_assistant = b1_rec["messages"][-1]["content"]
    assert "أنتي" in b1_assistant
    assert "لكي" in b1_assistant
    assert "طوكيو" in b1_assistant
    assert "تش" in b1_assistant
    assert not validator.find_persian_chars(b1_assistant)

    # Verify invalid record routed to rejected.jsonl with issue_codes.
    rej_records = [json.loads(line) for line in rejected_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rej_records) == 1
    assert rej_records[0]["meta"]["batch_id"] == "en-ar-00003"
    assert {"missing_id", "latin_word_leak"} <= set(rej_records[0]["meta"]["issue_codes"])

    # Verify resume skips ALL 3 already-processed batches.
    fake_client.calls.clear()
    resume_stats = distill.distill_batches(
        sources_path=sources_path,
        out_path=out_path,
        rejected_path=rejected_path,
        stats_path=stats_path,
        client=fake_client,  # type: ignore[arg-type]
        model_name="fake-gemma-4-26b",
        teacher_label="gemma-4-26B-A4B-it-Q4_K_M.gguf",
        parallel=1,
    )
    assert resume_stats["skipped_already_done"] == 3
    assert resume_stats["attempted"] == 0
    assert fake_client.calls == []

    # Verify --retry-rejected re-attempts only b3.
    retry_stats = distill.distill_batches(
        sources_path=sources_path,
        out_path=out_path,
        rejected_path=rejected_path,
        stats_path=stats_path,
        client=fake_client,  # type: ignore[arg-type]
        model_name="fake-gemma-4-26b",
        teacher_label="gemma-4-26B-A4B-it-Q4_K_M.gguf",
        parallel=1,
        retries=0,
        retry_rejected=True,
    )
    assert retry_stats["skipped_already_done"] == 2
    assert retry_stats["attempted"] == 1


def test_distill_limit_and_download_teacher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(distill, "keep_awake", lambda on: None)
    # Test download_default_teacher uses catalog.TRANSLATORS["gemma-4-26b"] and models_dir()/llm.
    captured: dict[str, Any] = {}

    def _fake_download(url: str, dest: Path, sha256: str | None = None, on_progress: Any = None) -> Path:
        captured["url"] = url
        captured["dest"] = dest
        captured["sha256"] = sha256
        if on_progress:
            on_progress(100, 100)
        return dest

    monkeypatch.setattr(distill, "download", _fake_download)
    monkeypatch.setattr(distill, "models_dir", lambda: tmp_path / "models")
    dest = distill.download_default_teacher()
    spec = distill.TRANSLATORS["gemma-4-26b"]
    assert captured["url"] == spec.url
    assert captured["sha256"] == spec.sha256
    assert dest == tmp_path / "models" / "llm" / spec.file

    # Test --limit stops after N batches.
    batches = [_synthetic_source_batch(f"en-ar-{i:05d}") for i in range(1, 5)]
    for i, b in enumerate(batches, 1):
        b["batch"][0]["text"] = f"Limit-{i} Are you ready for the trip?"
    sources_path = tmp_path / "limit_sources.jsonl"
    sources_path.write_text("\n".join(json.dumps(b) for b in batches) + "\n", encoding="utf-8")

    fake_client = _FakeLMStudio(
        {
            f"Limit-{i}": [
                json.dumps(
                    {
                        "lines": [
                            {"id": 2, "src": f"Limit-{i} Are", "text": "هل أنتي مستعدة للرحلة؟"},
                            {"id": 3, "src": "Yes, I packed", "text": "نعم، وضعت كل شيء في الحقيبة الزرقاء."},
                        ]
                    },
                    ensure_ascii=False,
                )
            ]
            for i in range(1, 5)
        }
    )
    stats = distill.distill_batches(
        sources_path=sources_path,
        out_path=tmp_path / "out.jsonl",
        rejected_path=tmp_path / "rej.jsonl",
        stats_path=tmp_path / "stats.json",
        client=fake_client,  # type: ignore[arg-type]
        model_name="fake",
        teacher_label="fake",
        limit=2,
        parallel=1,
    )
    assert stats["attempted"] == 2
    assert stats["valid"] == 2


def test_clean_and_dedupe_ratio_cap_preserves_recurring_lines():
    lines: list[str] = []
    # 1000-line corpus => 5% ratio cap is 50 repeats.
    for i in range(1000):
        if i % 100 == 0:
            lines.append("Okay, let's go.")  # 10x (< 50): must be KEPT
        elif i % 15 == 0:
            lines.append("Boilerplate repeated spam line.")  # 67x (> 50): must be DROPPED
        else:
            lines.append(f"Unique spoken dialogue line number {i}.")
    cleaned = prep.clean_and_dedupe(lines)
    assert cleaned.count("Okay, let's go.") == 10
    assert "Boilerplate repeated spam line." not in cleaned


def test_stream_gzip_reads_concatenated_multi_member_streams():
    member1 = gzip.compress(b"First member line one.\nFirst member line two.\n")
    member2 = gzip.compress(b"Second member line three.\nSecond member line four.\n")
    payload = member1 + member2

    class _ExactMemberStream(httpx.SyncByteStream):
        def __iter__(self):
            # Yield member boundary cleanly across chunks as well.
            yield member1
            yield member2

    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=_ExactMemberStream()))
    with httpx.Client(transport=transport) as client:
        lines, read_bytes = prep.stream_gzip_text_lines(
            "https://example.test/multi.txt.gz",
            max_lines=100,
            max_download_bytes=1024 * 1024,
            http_client=client,
        )
    assert lines == [
        "First member line one.",
        "First member line two.",
        "Second member line three.",
        "Second member line four.",
    ]
    assert read_bytes == len(payload)


def test_distill_voices_with_before_and_after_context():
    batch_spec = {
        "batch_id": "en-ar-voices-00001",
        "src_code": "en",
        "tgt_code": "ar",
        "source_corpus": "synthetic",
        "has_asr": False,
        "before": [
            {"id": 1, "text": "Did you bring the map?", "speaker": "S1", "gender": "male"},
        ],
        "batch": [
            {"id": 2, "text": "Are you ready to leave?", "speaker": "S1", "gender": "male"},
            {"id": 3, "text": "Yes, give me one minute.", "speaker": "S2", "gender": "female"},
        ],
        "after": [
            {"id": 4, "text": "The car is waiting outside.", "speaker": "S2", "gender": "female"},
        ],
    }
    messages, schema = distill.build_prompt_for_batch(batch_spec)
    assert "[S1]" in messages[1]["content"]
    assert "[S2]" in messages[1]["content"]
    assert "prefixItems" in schema["properties"]["lines"]
    assert len(schema["properties"]["lines"]["prefixItems"]) == 2
