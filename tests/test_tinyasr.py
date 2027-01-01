import re

import numpy as np
import pytest

from subloc import tinyasr
from subloc.errors import SublocError
from subloc.models import Cue
from subloc.ui.pages import SOURCE_LANGS


def test_catalog_covers_source_langs_and_has_valid_hashes():
    supported = set(SOURCE_LANGS) - {"tl"}
    assert supported <= set(tinyasr.LANG_TO_PACK)
    assert tinyasr.LANG_TO_PACK["en"] == "en-ru-uk.tzf.gz"
    assert tinyasr.LANG_TO_PACK["fa"] == "fa.tzf.gz"
    assert tinyasr.LANG_TO_PACK["bn"] == "bn.tzf.gz"
    assert tinyasr.LANG_TO_PACK["ku-Kurmanji"] == "ku.tzf.gz"
    assert tinyasr.LANG_TO_PACK["ku-Sorani"] == "ku.tzf.gz"

    for name in (*tinyasr.CORE_FILES, *tinyasr.SETUP_PACKS):
        entry = tinyasr.FILES[name]
        assert entry.size > 0
        assert re.fullmatch(r"[0-9a-f]{64}", entry.sha256)
        assert tinyasr.HF_REV in entry.url


def test_words_to_cues_groups_spacing_join_breaks_and_offset():
    raw = [
        {"text": "Hello", "start": 1.0, "end": 1.3},
        {"text": "world", "start": 1.4, "end": 1.8},
        {"text": "!", "start": 1.8, "end": 1.9, "join": True},
        {"text": "\n", "start": 1.9, "end": 1.9, "join": True},
        {"text": "How", "start": 2.0, "end": 2.2},
        {"text": "are", "start": 2.3, "end": 2.5},
        {"text": "you?", "start": 2.6, "end": 2.9},
        {"text": "Later", "start": 4.2, "end": 4.6},  # > 0.8 s pause
        {"text": "friend.", "start": 4.7, "end": 5.0},
        {"text": "Thanks", "start": 6.0, "end": 6.2},
        {"text": "for", "start": 6.2, "end": 6.3},
        {"text": "watching", "start": 6.3, "end": 6.6},  # junk filtered
    ]
    cues = tinyasr.words_to_cues(raw, offset=10.0, lang="en")
    assert [c.text for c in cues] == ["Hello world!", "How are you?", "Later friend."]
    assert cues[0].start == pytest.approx(11.0)
    assert cues[0].end == pytest.approx(11.9)
    assert cues[0].lang == "en"
    assert [w.text for w in cues[0].words] == ["Hello", " world", "!"]
    assert tinyasr.words_to_cues([]) == []


def test_transcribe_rejects_mixed_and_unsupported_language(monkeypatch, tmp_path):
    audio = np.zeros(16000, dtype=np.float32)
    with pytest.raises(SublocError, match="Mixed-language"):
        tinyasr.transcribe(audio, language="mixed")

    fake_dll = tmp_path / "tinyasr.dll"
    fake_dll.write_bytes(b"")
    monkeypatch.setattr(tinyasr, "dll", lambda: fake_dll)
    monkeypatch.setattr(tinyasr, "ensure_core", lambda cancel=None: None)
    with pytest.raises(SublocError, match="Switch Speech to Best or Balanced"):
        tinyasr.transcribe(audio, language="tl")


def test_not_installed_under_empty_data_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(tinyasr, "models_dir", lambda: tmp_path / "models")
    assert not tinyasr.core_installed()
    assert not tinyasr.setup_installed()
    assert not tinyasr.ready()


def test_rescue_shifts_timestamps_and_filters_junk(monkeypatch):
    audio = np.zeros(16000 * 30, dtype=np.float32)
    existing = [Cue(id=1, start=1.0, end=2.0, text="First line.")]
    calls = []

    def fake_piece(piece: np.ndarray, language: str, offset: float) -> list[Cue]:
        calls.append((len(piece), language, offset))
        return [
            Cue(id=0, start=offset + 0.2, end=offset + 0.9, text="Quiet line.", lang=language),
            Cue(id=0, start=offset + 1.0, end=offset + 1.5, text="a", lang=language),  # too short
            Cue(id=0, start=offset + 1.6, end=offset + 2.2, text="Thanks for watching", lang=language),  # junk
        ]

    monkeypatch.setattr(tinyasr, "_transcribe_piece", fake_piece)
    rescued = tinyasr.rescue(audio, existing, "en", speech=[(10.0, 12.0)])
    assert len(calls) == 1
    assert calls[0][1] == "en"
    assert calls[0][2] == pytest.approx(9.7)
    assert [c.text for c in rescued] == ["Quiet line."]
    assert rescued[0].start == pytest.approx(9.9)
    assert tinyasr.rescue(audio, existing, "en", speech=[]) == []
    assert tinyasr.rescue(audio, existing, "tl", speech=[(10.0, 12.0)]) == []
