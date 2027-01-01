"""Tests for the one-time Subloc-Gemma4-E4B What's New upgrade dialog & model picker."""

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog

from subloc import catalog, config
from subloc.config import Config
from subloc.download import Cancelled
from subloc.ui import i18n, whats_new
from subloc.ui.app import MainWindow, _short_model_name
from subloc.ui.setup import SetupWizard
from subloc.ui.translator_dialog import TranslatorDialog
from subloc.ui.whats_new import CURRENT_MODEL_NOTICE, WhatsNewDialog, should_show_model_notice


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_should_show_model_notice_edge_cases():
    # Fresh install (setup_done=False): never interrupt SetupWizard.
    assert should_show_model_notice(Config(setup_done=False, builtin_model="gemma-4-e4b")) is False

    # Existing user on older default (gemma-4-e4b / HauhauCS): MUST show.
    assert should_show_model_notice(Config(setup_done=True, builtin_model="gemma-4-e4b")) is True

    # Existing user on external server who hasn't seen it yet: MUST show (they can pick Keep current model).
    assert should_show_model_notice(Config(setup_done=True, provider="server", builtin_model="gemma-4-e4b")) is True

    # Already seen this notice: do not show again.
    assert (
        should_show_model_notice(
            Config(setup_done=True, builtin_model="gemma-4-e4b", seen_release_notice=CURRENT_MODEL_NOTICE)
        )
        is False
    )

    # Already using Subloc-Gemma4-E4B (Q4 catalog id, Q6 catalog id, or custom .gguf path): do not show.
    assert should_show_model_notice(Config(setup_done=True, builtin_model="subloc-gemma4-e4b")) is False
    assert should_show_model_notice(Config(setup_done=True, builtin_model="subloc-gemma4-e4b-q6")) is False
    assert (
        should_show_model_notice(Config(setup_done=True, builtin_model=r"D:\models\Subloc-Gemma4-E4B-Q4_K_M.gguf"))
        is False
    )
    assert (
        should_show_model_notice(Config(setup_done=True, builtin_model=r"D:\models\subloc-gemma4-e4b-pilot-q6_k.gguf"))
        is False
    )


def test_short_model_name_recognizes_subloc_variants():
    assert _short_model_name("Subloc-Gemma4-E4B-Q4_K_M.gguf") == "Subloc-Gemma4-E4B"
    assert _short_model_name("Subloc-Gemma4-E4B-Q6_K.gguf") == "Subloc-Gemma4-E4B Q6"
    assert _short_model_name("Faadred/Subloc-Gemma4-E4B") == "Subloc-Gemma4-E4B"
    assert _short_model_name("Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf") == "Gemma4-E4B"


def test_setup_wizard_marks_notice_seen_on_save(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    cfg = Config(setup_done=False, seen_release_notice="")
    wiz = SetupWizard(None, cfg)
    wiz._save()
    assert cfg.setup_done is True
    assert cfg.seen_release_notice == CURRENT_MODEL_NOTICE
    assert cfg.builtin_model == catalog.DEFAULT_TRANSLATOR == "subloc-gemma4-e4b"
    assert should_show_model_notice(cfg) is False
    wiz.close()


@pytest.mark.parametrize(
    "lang,direction,expected_title",
    [
        ("en", Qt.LayoutDirection.LeftToRight, "What's new in Subloc"),
        ("ar", Qt.LayoutDirection.RightToLeft, "الجديد في Subloc"),
    ],
)
def test_whats_new_dialog_renders_en_and_ar(qapp, tmp_path, monkeypatch, lang, direction, expected_title):
    monkeypatch.setattr(whats_new, "models_dir", lambda: tmp_path / "models")
    prev_lang = i18n.LANG
    prev_dir = qapp.layoutDirection()
    try:
        i18n.set_language(lang)
        qapp.setLayoutDirection(direction)
        dlg = WhatsNewDialog(None, Config(setup_done=True, builtin_model="gemma-4-e4b"))
        dlg.show()
        qapp.processEvents()
        assert dlg.windowTitle() == expected_title
        assert dlg.selected_id == "subloc-gemma4-e4b"
        assert dlg.card_q4.selected is True
        assert dlg.card_q6.selected is False

        # Clicking Q6 card selects Q6_K
        dlg.card_q6.clicked.emit()
        assert dlg.selected_id == "subloc-gemma4-e4b-q6"
        assert dlg.card_q4.selected is False
        assert dlg.card_q6.selected is True
        dlg.close()
    finally:
        i18n.set_language(prev_lang)
        qapp.setLayoutDirection(prev_dir)


def test_whats_new_already_downloaded_instant_switch(qapp, tmp_path, monkeypatch):
    models_root = tmp_path / "models"
    llm_dir = models_root / "llm"
    llm_dir.mkdir(parents=True)
    q4_file = llm_dir / catalog.TRANSLATORS["subloc-gemma4-e4b"].file
    q4_file.write_bytes(b"gguf-data")

    monkeypatch.setattr(whats_new, "models_dir", lambda: models_root)
    dlg = WhatsNewDialog(None, Config(setup_done=True, builtin_model="gemma-4-e4b"))
    assert dlg.action_btn.text() == "Switch to this model"

    # Switching card to Q6 (not downloaded) updates button to "Download && switch"
    dlg.card_q6.clicked.emit()
    assert dlg.action_btn.text() == "Download && switch"

    # Switching back to Q4 and clicking switches immediately without downloading
    dlg.card_q4.clicked.emit()
    assert dlg.action_btn.text() == "Switch to this model"
    dlg.action_btn.click()
    assert dlg.result() == QDialog.DialogCode.Accepted
    assert dlg.chosen_id == "subloc-gemma4-e4b"


def test_whats_new_keep_current_dismisses_and_persists_seen(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(whats_new, "models_dir", lambda: tmp_path / "models")

    cfg = Config(setup_done=True, builtin_model="gemma-4-e4b", seen_release_notice="")
    cfg.save()

    class FakeDlg:
        def __init__(self, parent, c):
            self.chosen_id = None

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr("subloc.ui.app.WhatsNewDialog", FakeDlg)

    dummy = type(
        "Dummy",
        (),
        {
            "cfg": cfg,
            "_working": lambda self: False,
            "_make_engine": lambda self: None,
            "check_engine": lambda self: None,
            "_builtin_label": lambda self: "Subloc-Gemma4-E4B",
            "toast": lambda self, *a, **k: None,
            "open_whats_new": MainWindow.open_whats_new,
        },
    )()

    MainWindow.maybe_show_whats_new(dummy)
    assert cfg.builtin_model == "gemma-4-e4b"
    assert cfg.seen_release_notice == CURRENT_MODEL_NOTICE
    assert Config.load().seen_release_notice == CURRENT_MODEL_NOTICE
    assert should_show_model_notice(Config.load()) is False


def test_whats_new_mocked_download_switches_and_cancel_works(qapp, tmp_path, monkeypatch):
    models_root = tmp_path / "models"
    monkeypatch.setattr(whats_new, "models_dir", lambda: models_root)
    monkeypatch.setattr(whats_new.hardware, "free_disk_gb", lambda p: 100.0)

    seen_calls: list[tuple[str, Path, str]] = []

    def fake_download(url, dest, sha256="", on_progress=None, cancel=None):
        seen_calls.append((url, dest, sha256))
        if on_progress:
            on_progress(500_000_000, 1_000_000_000)
            on_progress(1_000_000_000, 1_000_000_000)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"downloaded-q6")
        return dest

    monkeypatch.setattr(whats_new, "download", fake_download)

    dlg = WhatsNewDialog(None, Config(setup_done=True, builtin_model="gemma-4-e4b"))
    dlg.card_q6.clicked.emit()
    dlg.action_btn.click()

    deadline = time.monotonic() + 3.0
    while dlg.result() != QDialog.DialogCode.Accepted and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert dlg.result() == QDialog.DialogCode.Accepted
    assert dlg.chosen_id == "subloc-gemma4-e4b-q6"
    assert len(seen_calls) == 1
    assert seen_calls[0][1].name == catalog.TRANSLATORS["subloc-gemma4-e4b-q6"].file
    assert seen_calls[0][1].exists()

    # Cancel during active download stops cleanly without accepting
    def slow_cancel_download(url, dest, sha256="", on_progress=None, cancel=None):
        while cancel is not None and not cancel.is_set():
            time.sleep(0.01)
        raise Cancelled()

    monkeypatch.setattr(whats_new, "download", slow_cancel_download)
    dlg2 = WhatsNewDialog(None, Config(setup_done=True, builtin_model="gemma-4-e4b"))
    dlg2.action_btn.click()
    assert dlg2.downloading is True
    assert dlg2.keep_btn.text() == "Cancel download"
    dlg2.keep_btn.click()

    deadline = time.monotonic() + 3.0
    while dlg2.downloading and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert dlg2.downloading is False
    assert dlg2.chosen_id is None
    assert dlg2.keep_btn.text() == "Keep current model"
    dlg2.close()


def test_translator_dialog_has_subloc_models_button(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(whats_new, "models_dir", lambda: tmp_path / "models")
    cfg = Config(provider="builtin", builtin_model="gemma-4-e4b")
    dlg = TranslatorDialog(None, cfg, target_lang="ar")
    assert not dlg.subloc_models_btn.isHidden()
    assert dlg.subloc_models_btn.text() == "Subloc models…"

    class FakePicker:
        def __init__(self, parent, c):
            self.chosen_id = "subloc-gemma4-e4b-q6"

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(whats_new, "WhatsNewDialog", FakePicker)
    dlg.subloc_models_btn.click()
    assert dlg.model_combo.currentData() == "subloc-gemma4-e4b-q6"
    dlg._save()
    assert dlg.result_cfg.builtin_model == "subloc-gemma4-e4b-q6"
    assert dlg.result_cfg.seen_release_notice == CURRENT_MODEL_NOTICE
    dlg.close()
