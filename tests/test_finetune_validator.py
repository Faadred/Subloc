"""Unit tests for Finetune/scripts/schema_validator.py using strictly synthetic data."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

from subloc.models import Cue
from subloc.translate import Who, _user, default_system_prompt

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "Finetune" / "scripts" / "schema_validator.py"


def _load_validator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("subloc_finetune_schema_validator", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


validator = _load_validator()


def _make_record(
    cues: list[Cue],
    assistant_lines: list[dict] | str,
    *,
    src_code: str = "en",
    src_name: str = "English",
    tgt_code: str = "ar",
    tgt_name: str = "Arabic",
    with_voices: bool = False,
) -> dict:
    who = Who.of(cues) if with_voices else None
    system = default_system_prompt(src_name, tgt_name, tgt_code, voices=who is not None)
    user = _user(cues, [], [], {}, src_name, tgt_name, tgt_code=tgt_code, who=who, src_code=src_code)
    assistant = (
        assistant_lines
        if isinstance(assistant_lines, str)
        else json.dumps({"lines": assistant_lines}, ensure_ascii=False)
    )
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {"src_code": src_code, "tgt_code": tgt_code},
    }


def test_valid_arabic_batch_passes_including_product_codes():
    cues = [
        Cue(id=1, start=0.0, end=2.0, text="Did you bring the new iPhone 15 and the S13 key?"),
        Cue(id=2, start=2.0, end=4.5, text="Yes, I left both on the table before we drove to Tokyo."),
    ]
    rec = _make_record(
        cues,
        [
            {"id": 1, "src": "Did you bring", "text": "هل أحضرتي هاتف iPhone 15 الجديد ومفتاح S13؟"},
            {"id": 2, "src": "Yes, I left", "text": "نعم، تركت كليهما على الطاولة قبل أن نقود إلى طوكيو."},
        ],
    )
    res = validator.validate_record(rec)
    assert res.valid, res.issues
    assert res.cue_count == 2
    assert res.tgt_code == "ar"


def test_voices_batch_valid_and_catches_self_addressed_to():
    cues = [
        Cue(id=10, start=0.0, end=2.0, text="Are you ready for the trip?", speaker="S1", gender="male"),
        Cue(id=11, start=2.0, end=4.0, text="Give me two minutes.", speaker="S2", gender="female"),
    ]
    good = _make_record(
        cues,
        [
            {"id": 10, "src": "Are you ready", "to": "S2", "text": "هل أنتي مستعدة للرحلة؟"},
            {"id": 11, "src": "Give me two", "to": "S1", "text": "أمهلني دقيقتين."},
        ],
        with_voices=True,
    )
    assert validator.validate_record(good).valid

    bad = _make_record(
        cues,
        [
            {"id": 10, "src": "Are you ready", "to": "S1", "text": "هل أنت مستعد للرحلة؟"},
            {"id": 11, "src": "Give me two", "to": "S1", "text": "أمهلني دقيقتين."},
        ],
        with_voices=True,
    )
    res = validator.validate_record(bad)
    assert not res.valid
    assert any(i.code == "self_addressed_to" and i.cue_id == 10 for i in res.issues)


def test_catches_missing_duplicate_and_unanchored_ids():
    cues = [
        Cue(id=1, start=0.0, end=2.0, text="First synthetic sentence here."),
        Cue(id=2, start=2.0, end=4.0, text="Second synthetic sentence here."),
        Cue(id=3, start=4.0, end=6.0, text="Third synthetic sentence here."),
    ]
    rec = _make_record(
        cues,
        [
            {"id": 1, "src": "First synthetic", "text": "الجملة الاصطناعية الأولى هنا."},
            {"id": 1, "src": "Second synthetic", "text": "الجملة الاصطناعية الثانية هنا."},
            {"id": 3, "src": "First synthetic", "text": "الجملة الاصطناعية الثالثة هنا."},
        ],
    )
    res = validator.validate_record(rec)
    codes = {i.code for i in res.issues}
    assert not res.valid
    assert {"missing_id", "duplicate_id", "unanchored_src"} <= codes


def test_catches_persian_letters_latin_leaks_and_truncation():
    cues = [
        Cue(
            id=1,
            start=0.0,
            end=4.0,
            text="We have to check every detail carefully before leaving the station tonight.",
        ),
        Cue(id=2, start=4.0, end=6.0, text="Meet me in Milan near the main square."),
        Cue(id=3, start=6.0, end=8.0, text="That old bridge looks fragile."),
    ]
    rec = _make_record(
        cues,
        [
            {"id": 1, "src": "We have to", "text": "حسناً."},
            {"id": 2, "src": "Meet me in", "text": "قابلني في Milan قرب الساحة الرئيسية."},
            {"id": 3, "src": "That old bridge", "text": "ذلک الجسر القدیم يبدو هشاً جداً."},
        ],
    )
    res = validator.validate_record(rec)
    codes = {i.code for i in res.issues}
    assert not res.valid
    assert {"suspicious_truncation", "latin_word_leak", "persian_letter_leak"} <= codes


def test_catches_stale_max_chars_and_thinking_block():
    rec = {
        "messages": [
            {"role": "system", "content": default_system_prompt("English", "Arabic", "ar")},
            {
                "role": "user",
                "content": 'Translate:\n{"id": 1, "text": "Good morning everyone.", "max_chars": 42}',
            },
            {
                "role": "assistant",
                "content": (
                    "<|channel>thought\nplanning...\n<channel|>"
                    '{"lines": [{"id": 1, "src": "Good morning", "text": "صباح الخير جميعاً."}]}'
                ),
            },
        ],
        "meta": {"tgt_code": "ar"},
    }
    res = validator.validate_record(rec)
    codes = {i.code for i in res.issues}
    assert not res.valid
    assert {"stale_max_chars_field", "thinking_block_leak"} <= codes


def test_cli_json_and_split_clean_rejected(tmp_path: Path, capsys):
    cues = [
        Cue(id=1, start=0.0, end=2.0, text="The train arrives in five minutes."),
        Cue(id=2, start=2.0, end=4.0, text="Grab your bag and hurry up."),
    ]
    good_rec = _make_record(
        cues,
        [
            {"id": 1, "src": "The train arrives", "text": "يصل القطار خلال 5 دقائق."},
            {"id": 2, "src": "Grab your bag", "text": "خذ حقيبتك وأسرع."},
        ],
    )
    bad_rec = _make_record(
        cues,
        [
            {"id": 1, "src": "The train arrives", "text": "يصل القطار إلى Tokyo."},
        ],
    )

    in_path = tmp_path / "sample.jsonl"
    clean_path = tmp_path / "clean.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    in_path.write_text(
        json.dumps(good_rec, ensure_ascii=False) + "\n" + json.dumps(bad_rec, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    rc = validator.main(
        [str(in_path), "--json", "--write-clean", str(clean_path), "--write-rejected", str(rejected_path)]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["total_records"] == 2
    assert out["valid_records"] == 1
    assert out["invalid_records"] == 1
    assert out["issue_counts"]["missing_id"] == 1
    assert out["issue_counts"]["latin_word_leak"] == 1
    assert len(clean_path.read_text(encoding="utf-8").splitlines()) == 1
    assert len(rejected_path.read_text(encoding="utf-8").splitlines()) == 1

    # Re-running on the clean split should exit 0.
    rc_clean = validator.main([str(clean_path), "--json"])
    assert rc_clean == 0
    clean_out = json.loads(capsys.readouterr().out)
    assert clean_out["invalid_records"] == 0
