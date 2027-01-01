"""Tests for unified Config, service settings, shift_timing, QueueDelegate RTL, i18n coverage, and app flow."""

import ast
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QModelIndex, QRect, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication, QStyleOptionViewItem, QWidget

import subloc.burn
import subloc.busy
import subloc.config
from subloc import service
from subloc.config import Config, migrate_qsettings
from subloc.models import Cue, Project
from subloc.pipeline import project_path
from subloc.style import DEFAULT, PRESETS, SubStyle
from subloc.ui.app import MainWindow, _clamp_float, _clamp_int, shift_cues
from subloc.ui.i18n import AR
from subloc.ui.pages import JobPage, QueueDelegate, SettingsPage


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_config_unified_defaults_and_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBLOC_DATA", str(tmp_path))
    monkeypatch.setattr(subloc.config, "data_dir", lambda: tmp_path)

    cfg = Config.load()
    assert cfg.source is None
    assert cfg.target == "ar"
    assert cfg.llm_model is None
    assert cfg.parallel == 2
    assert cfg.glossary is False
    assert cfg.voices is False
    assert cfg.scene_pass is False
    assert cfg.intro is True
    assert cfg.update_check == "manual"
    assert cfg.update_last == 0.0
    assert cfg.style is None
    assert cfg.migrated_qsettings is False

    custom = PRESETS["Boxed"].to_dict()
    cfg.source = "ja"
    cfg.target = "en"
    cfg.llm_model = "my-model"
    cfg.parallel = 4
    cfg.glossary = True
    cfg.voices = True
    cfg.scene_pass = True
    cfg.intro = False
    cfg.update_check = "daily"
    cfg.update_last = 12345.5
    cfg.style = custom
    cfg.migrated_qsettings = True
    cfg.save()

    loaded = Config.load()
    assert loaded.source == "ja"
    assert loaded.target == "en"
    assert loaded.llm_model == "my-model"
    assert loaded.parallel == 4
    assert loaded.glossary is True
    assert loaded.voices is True
    assert loaded.scene_pass is True
    assert loaded.intro is False
    assert loaded.update_check == "daily"
    assert loaded.update_last == 12345.5
    assert loaded.style == custom
    assert loaded.migrated_qsettings is True


def test_migrate_qsettings_skipped_with_subloc_data(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBLOC_DATA", str(tmp_path))
    cfg = Config(migrated_qsettings=False)
    assert migrate_qsettings(cfg) is False
    assert cfg.migrated_qsettings is False

    already = Config(migrated_qsettings=True)
    monkeypatch.delenv("SUBLOC_DATA", raising=False)
    assert migrate_qsettings(already) is False


def test_service_settings_reads_config_without_qsettings(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBLOC_DATA", str(tmp_path))
    monkeypatch.setattr(subloc.config, "data_dir", lambda: tmp_path)

    cfg = Config(
        source="ko",
        target="ar",
        speech_model="medium",
        llm_model="gemma-test",
        parallel=99,
        glossary=True,
        voices=True,
        scene_pass=False,
        style=PRESETS["Yellow"].to_dict(),
    )
    cfg.save()

    st = service.settings()
    assert st.source == "ko"
    assert st.target == "ar"
    assert st.asr_model == "medium"
    assert st.llm_model == "gemma-test"
    assert st.parallel == 4
    assert st.glossary is True
    assert st.voices is True
    assert st.scene_pass is False
    assert st.style == PRESETS["Yellow"]
    assert "PySide6.QtCore" not in Path(service.__file__).read_text(encoding="utf-8")

    # DEFAULT style maps back to None
    cfg.style = DEFAULT.to_dict()
    cfg.parallel = 0
    cfg.save()
    st2 = service.settings()
    assert st2.style is None
    assert st2.parallel == 1
    assert isinstance(SubStyle.from_dict(DEFAULT.to_dict()), SubStyle)


def test_service_submit_burn_passes_audio_track_if_supported(tmp_path, monkeypatch):
    monkeypatch.setenv("SUBLOC_DATA", str(tmp_path))
    monkeypatch.setattr(subloc.config, "data_dir", lambda: tmp_path)
    video = tmp_path / "dual.mkv"
    video.write_bytes(b"v")
    proj = Project(
        video=str(video),
        language="en",
        target_language="ar",
        cues=[Cue(id=1, start=1.0, end=2.0, text="hi", translation="مرحبا")],
        meta={"source": {"audio": 1}},
    )
    proj.save(project_path(video))

    seen: dict[str, object] = {}

    def fake_burn(v, cues, style, target, dest, progress, cancel, audio_track=0):
        seen["audio_track"] = audio_track
        return dest

    monkeypatch.setattr(subloc.burn, "burn", fake_burn)
    monkeypatch.setattr(subloc.busy, "data_dir", lambda: tmp_path)
    jobs = service.Jobs("test")
    job = service.submit_burn(jobs, video, service.Settings(target="ar"), None, tmp_path / "out.mp4")
    jobs.wait(job, poll=0.02)
    assert job.status == "done"
    assert seen["audio_track"] == 1


def test_shift_cues_math_and_clamping():
    cues = [
        Cue(id=1, start=0.2, end=0.5, text="a", translation="أ", speaker="S1"),
        Cue(id=2, start=2.0, end=4.0, text="b", translation="ب"),
    ]
    later = shift_cues(cues, 1.5)
    assert later[0].start == pytest.approx(1.7)
    assert later[0].end == pytest.approx(2.0)
    assert later[0].speaker == "S1"
    assert later[1].start == pytest.approx(3.5)
    assert later[1].end == pytest.approx(5.5)

    earlier = shift_cues(cues, -10.0)
    assert earlier[0].start == 0.0
    assert earlier[0].end == pytest.approx(0.1)
    assert earlier[1].start == 0.0
    assert earlier[1].end == pytest.approx(0.1)
    # Original list untouched
    assert cues[0].start == pytest.approx(0.2)


def test_queue_delegate_paints_ltr_and_rtl(qapp):
    class FakeIndex:
        def data(self, role):
            return ("Episode 1 - Very Long Name.mkv", "Working…", "#f5c451", "detail text", 0.45)

    for direction in (Qt.LayoutDirection.LeftToRight, Qt.LayoutDirection.RightToLeft):
        host = QWidget()
        host.setLayoutDirection(direction)
        host.resize(700, 60)
        delegate = QueueDelegate(host)
        img = QImage(700, 60, QImage.Format.Format_ARGB32)
        img.fill(0)
        opt = QStyleOptionViewItem()
        opt.rect = QRect(0, 0, 700, 58)
        opt.widget = host
        painter = QPainter(img)
        delegate.paint(painter, opt, FakeIndex())
        painter.end()
        assert not img.isNull()

    # Source check: QueueDelegate.paint must use AlignAbsolute for lead
    src = Path(sys.modules[QueueDelegate.__module__].__file__ or "").read_text(encoding="utf-8")
    assert "AlignAbsolute" in src


def test_job_page_has_back_filter_and_shift_timing(qapp):
    page = JobPage()
    back_fired = []
    shift_fired = []
    page.back.connect(lambda: back_fired.append(True))
    page.shift_timing.connect(lambda: shift_fired.append(True))

    page.back_btn.click()
    assert back_fired == [True]

    actions = [a for a in page.redo_btn.menu().actions() if a.text() == "Shift subtitle timing…"]
    assert len(actions) == 1
    actions[0].trigger()
    assert shift_fired == [True]

    assert page.search_box.placeholderText() == "Search lines…"
    assert page.search_box.isClearButtonEnabled()
    assert page.untranslated_btn.isCheckable()
    assert page.untranslated_btn.isHidden()

    page.search_box.setText("hello")
    page.untranslated_btn.setChecked(True)
    page.reset_filter()
    assert page.search_box.text() == ""
    assert not page.untranslated_btn.isChecked()
    assert isinstance(QModelIndex(), QModelIndex)


def test_settings_page_configure_translator(qapp):
    page = SettingsPage()
    fired = []
    page.configure_translator.connect(lambda: fired.append(True))
    assert page.translator_btn.text() == "Translator settings…"
    page.translator_btn.click()
    assert fired == [True]
    # show_engine remains safe to call even after engine row moved to TranslatorDialog
    page.show_engine("llama.cpp b11960", "Checking…", True)


def test_job_page_video_note_visibility(qapp):
    page = JobPage()
    assert page.source.count() == 0
    assert page.audio.count() == 0
    page.set_state("ready")
    assert not page.note_row.isHidden()
    assert not page.video_note.isHidden()
    assert page.video_note.isClearButtonEnabled()

    for state in ("working", "done", "failed"):
        page.set_state(state)
        assert page.note_row.isHidden()

    page.set_state("ready")
    assert not page.note_row.isHidden()


def test_i18n_has_translator_engine_llama_key():
    assert "Translator engine (llama.cpp)" in AR


def test_clamp_helpers_handle_invalid_values():
    assert _clamp_int(None, 2048, 65536, 8192) == 8192
    assert _clamp_int(True, 1, 4, 2) == 2
    assert _clamp_int("bad", 5, 60, 25) == 25
    assert _clamp_int(100, 2048, 65536, 8192) == 2048
    assert _clamp_int(999999, 2048, 65536, 8192) == 65536
    assert _clamp_int(0, 0, 30, 8) == 0

    assert _clamp_float(None, 0.0, 1.0, 0.3) == 0.3
    assert _clamp_float(False, 0.0, 1.0, 0.3) == 0.3
    assert _clamp_float("oops", 0.0, 1.0, 0.3) == 0.3
    assert _clamp_float(float("nan"), 0.0, 1.0, 0.3) == 0.3
    assert _clamp_float(float("inf"), 0.0, 1.0, 0.3) == 0.3
    assert _clamp_float(-2.0, 0.0, 1.0, 0.3) == 0.0
    assert _clamp_float(2.5, 0.0, 1.0, 0.3) == 1.0
    assert _clamp_float(0.0, 0.0, 1.0, 0.3) == 0.0


def test_options_video_note_defaults_empty_and_ignores_stale_engine_poll(qapp):
    import inspect

    sig = inspect.signature(MainWindow.options)
    assert "video_note" in sig.parameters
    assert sig.parameters["video_note"].default == ""

    # Simulate _on_engine ignoring stale response when req != _engine_req or engine is built-in
    called = []

    class FakeTop:
        def set_engine(self, text, ok):
            called.append((text, ok))

    dummy = type(
        "Dummy",
        (),
        {"engine": None, "_engine_req": 5, "top": FakeTop(), "home": None, "cfg": Config()},
    )()
    MainWindow._on_engine(dummy, {"ok": False, "error": "stale", "req": 4})
    assert called == []
    dummy.engine = object()
    MainWindow._on_engine(dummy, {"ok": False, "error": "after switch", "req": 5})
    assert called == []
    dummy.engine = None
    MainWindow._on_engine(dummy, {"ok": False, "error": "offline", "req": 5})
    assert len(called) == 1 and called[0][1] is False


def test_i18n_no_missing_tr_keys():
    ui_dir = Path(__file__).resolve().parent.parent / "subloc" / "ui"
    missing: list[str] = []
    for path in sorted(ui_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "tr"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value not in AR
            ):
                missing.append(f"{path.name}:{node.lineno} {node.args[0].value!r}")
    assert not missing, "Missing Arabic translations in i18n.py:\n" + "\n".join(missing)


def test_fit_combo_expands_popup_without_eliding_in_rtl(qapp):
    from subloc.ui import i18n
    from subloc.ui.pages import FitCombo, HomePage, combo

    prev_lang = i18n.LANG
    prev_dir = qapp.layoutDirection()
    try:
        i18n.set_language("ar")
        qapp.setLayoutDirection(Qt.LayoutDirection.RightToLeft)

        c = combo([("tinyasr", "سريع (TinyASR)"), ("large-v3", "الأفضل (Whisper)")])
        assert isinstance(c, FitCombo)
        assert c.view().textElideMode() == Qt.TextElideMode.ElideNone
        c.setFixedWidth(90)
        c.show()
        qapp.processEvents()
        c.showPopup()
        qapp.processEvents()
        fm = c.view().fontMetrics()
        widest = max(fm.horizontalAdvance(c.itemText(i)) for i in range(c.count()))
        assert c.view().minimumWidth() >= widest + 44
        assert c.view().minimumWidth() > c.width()
        c.hidePopup()
        c.close()

        home = HomePage()
        assert isinstance(home.speech, FitCombo)
        home.close()
    finally:
        i18n.set_language(prev_lang)
        qapp.setLayoutDirection(prev_dir)
