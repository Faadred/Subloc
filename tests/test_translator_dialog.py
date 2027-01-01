"""Unit tests for TranslatorDialog (offscreen Qt)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QLineEdit

from subloc.config import Config
from subloc.ui import i18n
from subloc.ui.translator_dialog import (
    DEFAULT_AFTER,
    DEFAULT_BATCH,
    DEFAULT_BEFORE,
    DEFAULT_CTX,
    DEFAULT_PARALLEL,
    DEFAULT_TEMP,
    TranslatorDialog,
    _default_system_prompt,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_provider_toggle_switches_cards(qapp):
    cfg = Config(provider="builtin", builtin_model="gemma-4-e4b", server_url="http://localhost:1234")
    dlg = TranslatorDialog(None, cfg, target_lang="ar")
    assert not dlg.builtin_card_box.isHidden()
    assert dlg.server_card_box.isHidden()
    assert dlg.provider_builtin.selected
    assert not dlg.provider_server.selected

    dlg.provider_server.clicked.emit()
    assert dlg.builtin_card_box.isHidden()
    assert not dlg.server_card_box.isHidden()
    assert not dlg.provider_builtin.selected
    assert dlg.provider_server.selected

    # Parallel count stays synced when switching provider
    dlg.server_parallel.setCurrentIndex(dlg.server_parallel.findData(4))
    assert dlg.builtin_parallel.currentData() == 4
    dlg.provider_builtin.clicked.emit()
    assert dlg.builtin_parallel.currentData() == 4
    dlg.close()


def test_context_limit_and_parallel_update_total_hint(qapp):
    cfg = Config(provider="builtin", parallel=2)
    dlg = TranslatorDialog(None, cfg, target_lang="ar")
    assert "16,384" in dlg.ctx_total_hint.text()
    assert "8,192" in dlg.ctx_total_hint.text()
    assert "2" in dlg.ctx_total_hint.text()

    dlg.ctx_combo.setCurrentIndex(dlg.ctx_combo.findData(16384))
    assert "32,768" in dlg.ctx_total_hint.text()

    dlg.builtin_parallel.setCurrentIndex(dlg.builtin_parallel.findData(3))
    assert "49,152" in dlg.ctx_total_hint.text()
    assert "16,384" in dlg.ctx_total_hint.text()
    assert "3" in dlg.ctx_total_hint.text()
    dlg.close()


def test_custom_builtin_ctx_preserved(qapp):
    cfg = Config(provider="builtin", parallel=2)
    cfg.builtin_ctx = 12288
    dlg = TranslatorDialog(None, cfg, target_lang="ar")
    assert dlg.ctx_combo.currentData() == 12288
    assert "12,288" in dlg.ctx_total_hint.text()
    assert "24,576" in dlg.ctx_total_hint.text()
    dlg.close()


def test_dialogue_context_presets_and_custom_spinboxes(qapp):
    cfg = Config()
    dlg = TranslatorDialog(None, cfg, target_lang="ar")
    assert dlg.context_preset.currentData() == "standard"
    assert dlg.custom_ctx_row.isHidden()
    assert (dlg.batch_spin.value(), dlg.before_spin.value(), dlg.after_spin.value()) == (25, 8, 3)

    dlg.context_preset.setCurrentIndex(dlg.context_preset.findData("wide"))
    assert dlg.custom_ctx_row.isHidden()
    assert (dlg.batch_spin.value(), dlg.before_spin.value(), dlg.after_spin.value()) == (25, 16, 5)

    dlg.context_preset.setCurrentIndex(dlg.context_preset.findData("light"))
    assert dlg.custom_ctx_row.isHidden()
    assert (dlg.batch_spin.value(), dlg.before_spin.value(), dlg.after_spin.value()) == (15, 6, 2)

    dlg.context_preset.setCurrentIndex(dlg.context_preset.findData("custom"))
    assert not dlg.custom_ctx_row.isHidden()
    dlg.batch_spin.setValue(30)
    dlg.before_spin.setValue(12)
    dlg.after_spin.setValue(4)
    dlg._save()
    assert dlg.result_cfg.batch_size == 30
    assert dlg.result_cfg.context_before == 12
    assert dlg.result_cfg.context_after == 4


def test_system_prompt_default_override_and_reset(qapp):
    expected_default = _default_system_prompt("ar")
    cfg = Config()
    dlg = TranslatorDialog(None, cfg, target_lang="ar")
    assert dlg.adv_body.isHidden()
    assert dlg.prompt_edit.toPlainText() == expected_default
    assert dlg.prompt_status.text() == "Using default"
    assert not dlg.prompt_reset_btn.isEnabled()
    assert "{src}" in dlg.prompt_hint.text() and "{tgt}" in dlg.prompt_hint.text()
    assert "Extra translation instructions" in dlg.prompt_hint.text()

    # Toggle advanced open
    dlg.adv_btn.click()
    assert not dlg.adv_body.isHidden()

    # Unchanged default saves ""
    dlg._save()
    assert dlg.result_cfg.system_prompt_override == ""

    # Edited prompt marks Custom override and saves trimmed text
    dlg2 = TranslatorDialog(None, cfg, target_lang="ar")
    dlg2.prompt_edit.setPlainText("  Custom system prompt for anime.  ")
    assert dlg2.prompt_status.text() == "Custom override"
    assert dlg2.prompt_reset_btn.isEnabled()
    dlg2._save()
    assert dlg2.result_cfg.system_prompt_override == "Custom system prompt for anime."

    # Reset to default restores exact default and clears override on save
    dlg3 = TranslatorDialog(None, cfg, target_lang="ar")
    dlg3.prompt_edit.setPlainText("Another override")
    dlg3.prompt_reset_btn.click()
    assert dlg3.prompt_edit.toPlainText() == expected_default
    assert dlg3.prompt_status.text() == "Using default"
    assert not dlg3.prompt_reset_btn.isEnabled()
    dlg3._save()
    assert dlg3.result_cfg.system_prompt_override == ""


def test_cancel_leaves_cfg_untouched_and_save_updates_copy(qapp):
    cfg = Config(provider="builtin", builtin_model="gemma-4-e4b", server_url="http://localhost:1234", parallel=2)
    dlg = TranslatorDialog(None, cfg, target_lang="ar")
    dlg.provider_server.clicked.emit()
    dlg.url_edit.setText("http://127.0.0.1:9999")
    dlg.api_key_edit.setText("sk-secret")
    dlg.server_parallel.setCurrentIndex(dlg.server_parallel.findData(3))
    dlg.instructions_edit.setPlainText("Keep honorifics.")
    dlg.reject()
    assert dlg.result() == QDialog.DialogCode.Rejected
    assert cfg.provider == "builtin"
    assert cfg.server_url == "http://localhost:1234"
    assert cfg.parallel == 2

    dlg2 = TranslatorDialog(None, cfg, target_lang="ar")
    dlg2.provider_server.clicked.emit()
    dlg2.url_edit.setText("http://127.0.0.1:9999")
    dlg2.api_key_edit.setText("sk-secret")
    dlg2.server_parallel.setCurrentIndex(dlg2.server_parallel.findData(4))
    dlg2.temp_spin.setValue(0.45)
    dlg2.instructions_edit.setPlainText("Use casual tone.")
    dlg2._save()
    assert dlg2.result() == QDialog.DialogCode.Accepted
    # Original untouched
    assert cfg.provider == "builtin"
    assert cfg.server_url == "http://localhost:1234"
    assert cfg.parallel == 2
    # result_cfg updated
    out = dlg2.result_cfg
    assert out.provider == "server"
    assert out.server_url == "http://127.0.0.1:9999"
    assert out.server_api_key == "sk-secret"
    assert out.parallel == 4
    assert out.temperature == 0.45
    assert out.custom_instructions == "Use casual tone."


def test_reset_to_defaults_keeps_model_and_url(qapp):
    cfg = Config(provider="builtin", builtin_model="gemma-4-26b", server_url="http://example:8080")
    dlg = TranslatorDialog(None, cfg, target_lang="ar")
    dlg.ctx_combo.setCurrentIndex(dlg.ctx_combo.findData(32768))
    dlg.context_preset.setCurrentIndex(dlg.context_preset.findData("custom"))
    dlg.batch_spin.setValue(40)
    dlg.before_spin.setValue(20)
    dlg.after_spin.setValue(10)
    dlg.temp_spin.setValue(0.8)
    dlg.instructions_edit.setPlainText("Something custom")
    dlg.prompt_edit.setPlainText("Override prompt")

    dlg.reset_all_btn.click()
    assert dlg.ctx_combo.currentData() == DEFAULT_CTX
    assert dlg.context_preset.currentData() == "standard"
    assert (dlg.batch_spin.value(), dlg.before_spin.value(), dlg.after_spin.value()) == (
        DEFAULT_BATCH,
        DEFAULT_BEFORE,
        DEFAULT_AFTER,
    )
    assert dlg.temp_spin.value() == DEFAULT_TEMP
    assert dlg.instructions_edit.toPlainText() == ""
    assert dlg.prompt_edit.toPlainText() == _default_system_prompt("ar")
    assert dlg.model_combo.currentData() == "gemma-4-26b"
    assert dlg.url_edit.text() == "http://example:8080"


def test_api_key_toggle_and_engine_button_visibility(qapp):
    called = []
    cfg = Config(provider="server")
    dlg = TranslatorDialog(None, cfg, engine_versions="CUDA b11960", on_check_engine=lambda: called.append(True))
    assert not dlg.engine_btn.isHidden()
    assert dlg.engine_info.text() == "CUDA b11960"
    dlg.engine_btn.click()
    assert called == [True]

    assert dlg.api_key_edit.echoMode() == QLineEdit.EchoMode.Password
    dlg.api_key_toggle.click()
    assert dlg.api_key_edit.echoMode() == QLineEdit.EchoMode.Normal
    assert dlg.api_key_toggle.text() == "Hide"
    dlg.api_key_toggle.click()
    assert dlg.api_key_edit.echoMode() == QLineEdit.EchoMode.Password
    assert dlg.api_key_toggle.text() == "Show"
    dlg.close()

    dlg_no_cb = TranslatorDialog(None, cfg, on_check_engine=None)
    assert dlg_no_cb.engine_btn.isHidden()
    dlg_no_cb.close()


def test_closed_guard_ignores_late_test_result(qapp):
    cfg = Config(provider="server", server_url="http://localhost:1234")
    dlg = TranslatorDialog(None, cfg)
    dlg._test_req = 1
    dlg.test_btn.setEnabled(False)
    dlg.reject()
    assert dlg._closed is True
    dlg._on_test_result(1, True, "Should be ignored")
    assert not dlg.test_banner.isVisible()


def test_corrupt_and_none_config_fields_clamped_safely(qapp):
    cfg = Config(provider="builtin", parallel="bad")  # type: ignore[arg-type]
    cfg.builtin_ctx = 100
    cfg.batch_size = None  # type: ignore[assignment]
    cfg.context_before = "oops"  # type: ignore[assignment]
    cfg.context_after = True
    cfg.temperature = float("nan")
    dlg = TranslatorDialog(None, cfg, target_lang="ar")
    assert dlg.ctx_combo.currentData() == 2048
    assert dlg.builtin_parallel.currentData() == DEFAULT_PARALLEL
    assert dlg.batch_spin.value() == DEFAULT_BATCH
    assert dlg.before_spin.value() == DEFAULT_BEFORE
    assert dlg.after_spin.value() == DEFAULT_AFTER
    assert dlg.temp_spin.value() == DEFAULT_TEMP
    dlg.close()

    cfg2 = Config(provider="builtin")
    cfg2.builtin_ctx = "not-a-number"  # type: ignore[assignment]
    cfg2.temperature = float("inf")
    cfg2.batch_size = 999
    cfg2.context_before = -5
    cfg2.context_after = 99
    dlg2 = TranslatorDialog(None, cfg2, target_lang="ar")
    assert dlg2.ctx_combo.currentData() == DEFAULT_CTX
    assert dlg2.temp_spin.value() == DEFAULT_TEMP
    assert dlg2.batch_spin.value() == 60
    assert dlg2.before_spin.value() == 0
    assert dlg2.after_spin.value() == 15
    dlg2.close()


def test_connection_test_scrubs_api_key_from_errors(qapp, monkeypatch):
    import time

    from subloc.ui import translator_dialog as td

    secret = "sk-super-secret-token-123"

    class _FakeClient:
        def __init__(self, url, timeout=6, api_key=""):
            pass

        def list_models(self):
            raise RuntimeError(f"auth failed for {secret}")

    monkeypatch.setattr(td, "LMStudio", _FakeClient)
    cfg = Config(provider="server", server_url="http://127.0.0.1:1234")
    cfg.server_api_key = secret
    dlg = TranslatorDialog(None, cfg)
    emitted: list[tuple[int, bool, str]] = []
    dlg._bridge.test_done.connect(lambda req, ok, msg: emitted.append((req, ok, msg)))
    dlg._test_connection()
    deadline = time.monotonic() + 3.0
    while not emitted and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert emitted
    _, ok, msg = emitted[0]
    assert ok is False
    assert secret not in msg
    assert "***" in msg
    assert secret not in dlg.test_banner.text.text()
    assert "***" in dlg.test_banner.text.text()
    dlg.close()


def test_saving_builtin_with_empty_url_preserves_existing_server_url(qapp):
    cfg = Config(provider="builtin", server_url="http://saved.local:1234")
    dlg = TranslatorDialog(None, cfg)
    dlg.url_edit.setText("   ")
    dlg._save()
    assert dlg.result_cfg.server_url == "http://saved.local:1234"


@pytest.mark.parametrize(
    "lang,direction", [("en", Qt.LayoutDirection.LeftToRight), ("ar", Qt.LayoutDirection.RightToLeft)]
)
def test_ltr_and_rtl_layout_smoke(qapp, lang, direction):
    prev_lang = i18n.LANG
    prev_dir = qapp.layoutDirection()
    try:
        i18n.set_language(lang)
        qapp.setLayoutDirection(direction)
        cfg = Config(provider="builtin")
        dlg = TranslatorDialog(
            None, cfg, target_lang="ar", engine_versions="Vulkan b11457", on_check_engine=lambda: None
        )
        dlg.resize(720, 560)
        dlg.show()
        qapp.processEvents()
        dlg.adv_btn.click()
        qapp.processEvents()
        if lang == "ar":
            assert "تلميح:" in dlg.prompt_hint.text()
            assert "{src}" in dlg.prompt_hint.text() and "{tgt}" in dlg.prompt_hint.text()
        dlg.provider_server.clicked.emit()
        qapp.processEvents()
        assert dlg.width() <= 820
        dlg.close()
    finally:
        i18n.set_language(prev_lang)
        qapp.setLayoutDirection(prev_dir)


def test_default_open_size_scales_with_screen(qapp, monkeypatch):
    from types import SimpleNamespace

    from PySide6.QtCore import QRect

    class _FakeScreen:
        def __init__(self, w: int, h: int):
            self._rect = QRect(0, 0, w, h)

        def availableGeometry(self):
            return self._rect

    cfg = Config(provider="builtin")

    # 1920x1080 desktop monitor -> capped at generous 1040x860
    monkeypatch.setattr(QApplication, "primaryScreen", staticmethod(lambda: _FakeScreen(1920, 1080)))
    dlg_hd = TranslatorDialog(None, cfg, target_lang="ar")
    assert dlg_hd.width() == 1040
    assert dlg_hd.height() == 860
    assert dlg_hd.width() >= 900 and dlg_hd.height() >= 760
    dlg_hd.close()

    # Medium screen (1000x800) -> 88% of available geometry
    monkeypatch.setattr(QApplication, "primaryScreen", staticmethod(lambda: _FakeScreen(1000, 800)))
    dlg_mid = TranslatorDialog(None, cfg, target_lang="ar")
    assert dlg_mid.width() == 880
    assert dlg_mid.height() == 704
    dlg_mid.close()

    # Small screen (640x480) -> clamped to minimum size 720x560
    monkeypatch.setattr(QApplication, "primaryScreen", staticmethod(lambda: _FakeScreen(640, 480)))
    dlg_sm = TranslatorDialog(None, cfg, target_lang="ar")
    assert dlg_sm.width() == 720
    assert dlg_sm.height() == 560
    assert dlg_sm.minimumWidth() == 720 and dlg_sm.minimumHeight() == 560
    dlg_sm.close()

    # Fallback when no screen is reported
    monkeypatch.setattr(QApplication, "primaryScreen", staticmethod(lambda: None))
    dlg_none = TranslatorDialog(None, cfg, target_lang="ar")
    assert dlg_none.width() == 1040
    assert dlg_none.height() == 860
    dlg_none.close()

    # Parent's screen is preferred over primaryScreen
    monkeypatch.setattr(QApplication, "primaryScreen", staticmethod(lambda: _FakeScreen(640, 480)))
    fake_parent = SimpleNamespace(screen=lambda: _FakeScreen(1920, 1080))
    from PySide6.QtWidgets import QWidget

    parent = QWidget()
    monkeypatch.setattr(parent, "screen", fake_parent.screen)
    dlg_p = TranslatorDialog(parent, cfg, target_lang="ar")
    assert dlg_p.width() == 1040 and dlg_p.height() == 860
    dlg_p.close()
    parent.close()
