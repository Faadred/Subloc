"""Tests for visual, RTL, widget, line-editor, style-dialog, and setup wizard fixes."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QBuffer, QIODevice, QSize, Qt
from PySide6.QtGui import QFontDatabase, QImage, QKeyEvent
from PySide6.QtWidgets import QApplication, QSizePolicy, QWidget

from subloc.catalog import DEFAULT_SPEECH
from subloc.config import Config
from subloc.style import DEFAULT
from subloc.ui import i18n, theme
from subloc.ui.lines import LineEditor, LinesModel, LinesView, Row
from subloc.ui.setup import SetupWizard
from subloc.ui.style_dialog import StyleDialog
from subloc.ui.widgets import StageBox, TopBar


@pytest.fixture(scope="module")
def app():
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication([])
    assert isinstance(inst, QApplication)
    theme.load_fonts()
    inst.setStyleSheet(theme.stylesheet())
    return inst


def _sample_rows() -> list[Row]:
    return [
        Row(id=10, start=0.0, end=2.0, text="Hello there", translation="\u0645\u0631\u062d\u0628\u0627", speaker="S1"),
        Row(id=20, start=2.5, end=4.0, text="General Kenobi", translation=None, speaker="S2"),
        Row(
            id=30,
            start=5.0,
            end=7.0,
            text="Time to go",
            translation="\u0648\u0642\u062a \u0627\u0644\u0630\u0647\u0627\u0628",
            speaker="S1",
        ),
        Row(id=40, start=7.5, end=9.0, text="Wait for me", translation="", speaker="S3"),
    ]


def test_lines_model_filtering(app):
    m = LinesModel()
    rows = _sample_rows()
    m.set_rows(rows)
    assert m.rowCount() == 4
    assert m.untranslated_count() == 2
    assert m.row_of(20) == 1

    # Query matches text (case-insensitive)
    m.set_filter("kenobi")
    assert m.rowCount() == 1
    assert m.data(m.index(0), Qt.ItemDataRole.UserRole).id == 20
    assert m.row_of(10) is None
    assert m.row_of(20) == 0

    # Query matches translation
    m.set_filter("\u0645\u0631\u062d\u0628\u0627")
    assert m.rowCount() == 1
    assert m.data(m.index(0), Qt.ItemDataRole.UserRole).id == 10

    # Query matches speaker
    m.set_filter("s1")
    assert [m.data(m.index(i), Qt.ItemDataRole.UserRole).id for i in range(m.rowCount())] == [10, 30]

    # Untranslated only
    m.set_filter("", untranslated_only=True)
    assert [m.data(m.index(i), Qt.ItemDataRole.UserRole).id for i in range(m.rowCount())] == [20, 40]
    assert m.row_of(40) == 1

    # set_rows preserves filter and drops newly translated row
    updated = [
        Row(
            id=r.id,
            start=r.start,
            end=r.end,
            text=r.text,
            translation="done" if r.id == 20 else r.translation,
            speaker=r.speaker,
        )
        for r in rows
    ]
    m.set_rows(updated)
    assert m.untranslated_count() == 1
    assert [m.data(m.index(i), Qt.ItemDataRole.UserRole).id for i in range(m.rowCount())] == [40]
    assert m.row_of(20) is None
    assert m.row_of(40) == 0

    # Clear filter restores all rows
    m.set_filter("")
    assert m.rowCount() == 4


def test_lines_view_reset_clears_editing_id(app):
    m = LinesModel()
    m.set_rows(_sample_rows())
    view = LinesView(m)
    view.editable = True
    view.resize(400, 400)
    view.show()
    app.processEvents()

    view.open_editor(20)
    assert view.editing_id == 20

    # Filtering triggers model reset, which must clear editing_id cleanly
    m.set_filter("kenobi")
    assert view.editing_id is None

    # Clearing filter lets the row be re-opened cleanly
    m.set_filter("")
    view.open_editor(20)
    assert view.editing_id == 20

    # Shape-changing set_rows also clears editing_id
    m.set_rows(_sample_rows()[:2])
    assert view.editing_id is None
    view.close()


def test_line_editor_layout_and_shortcuts(app):
    parent = QWidget()
    row = Row(id=1, start=0.0, end=2.0, text="Hello", translation="Hi")
    ed = LineEditor(parent, row, rtl=False)
    ed.resize(340, LineEditor.EXTRA)
    ed.show()
    app.processEvents()

    assert ed.minimumSizeHint().width() <= 340
    assert ed.minimumSizeHint().height() <= LineEditor.EXTRA
    for b in ed.action_buttons:
        assert b.width() >= b.minimumSizeHint().width(), (
            f"{b.text()} clipped: {b.width()} < {b.minimumSizeHint().width()}"
        )
        assert b.geometry().right() <= ed.width(), f"{b.text()} overflows width {ed.width()}"

    saved: list[str] = []
    cancelled: list[bool] = []
    ed.save.connect(saved.append)
    ed.cancel.connect(lambda: cancelled.append(True))

    ed.box.setPlainText("Edited line")
    ev_save_ret = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    assert ed.eventFilter(ed.box, ev_save_ret) is True
    assert saved == ["Edited line"]

    ed.box.setPlainText("Edited again")
    ev_save_enter = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Enter, Qt.KeyboardModifier.ControlModifier)
    assert ed.eventFilter(ed.box, ev_save_enter) is True
    assert saved == ["Edited line", "Edited again"]

    ev_esc = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    assert ed.eventFilter(ed.box, ev_esc) is True
    assert cancelled == [True]
    ed.close()


def test_topbar_active_video_pill(app):
    bar = TopBar()
    assert "job" in bar.buttons
    assert not bar.buttons["job"].isVisible()

    clicked: list[bool] = []
    bar.open_job.connect(lambda: clicked.append(True))

    long_title = "Very Long Movie Title That Exceeds Limit.mkv"
    bar.set_active_video(long_title, "42%")
    bar.show()
    assert bar.buttons["job"].isVisible()
    assert bar.buttons["job"].toolTip() == long_title
    assert "\u2026" in bar.buttons["job"].text()
    assert "42%" in bar.buttons["job"].text()

    bar.select("job")
    assert bar.buttons["job"].isChecked()
    assert not bar.buttons["home"].isChecked()

    bar.buttons["job"].click()
    assert clicked == [True]

    bar.set_active_video(None)
    assert not bar.buttons["job"].isVisible()
    assert bar.buttons["job"].text() == ""


def _tiny_png() -> bytes:
    img = QImage(64, 36, QImage.Format.Format_RGB32)
    img.fill(Qt.GlobalColor.darkBlue)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


def test_style_dialog_writing_system_and_cached_resize(app, monkeypatch):
    parent = QWidget()
    renders = 0

    def fake_render(self):
        nonlocal renders
        renders += 1

    monkeypatch.setattr(StyleDialog, "_render", fake_render)

    dlg_ar = StyleDialog(parent, DEFAULT, None, 10.0, "hi", 0.0, "ar")
    assert dlg_ar.font_box.writingSystem() == QFontDatabase.WritingSystem.Arabic
    assert dlg_ar.outline_val.text() == f"{DEFAULT.outline:.1f} px"
    assert dlg_ar.shadow_val.text() == f"{DEFAULT.shadow:.1f} px"
    assert dlg_ar.box_opacity_val.text() == f"{round(DEFAULT.box_opacity * 100)}%"
    assert dlg_ar.margin_val.text() == f"{DEFAULT.margin} px"

    dlg_ar.outline.setValue(35)
    assert dlg_ar.outline_val.text() == "3.5 px"
    dlg_ar.shadow.setValue(22)
    assert dlg_ar.shadow_val.text() == "2.2 px"
    dlg_ar.box_opacity.setValue(75)
    assert dlg_ar.box_opacity_val.text() == "75%"
    dlg_ar.margin.setValue(90)
    assert dlg_ar.margin_val.text() == "90 px"

    # Initial render happened once; stop slider debounce before testing resize
    assert renders == 1
    dlg_ar.debounce.stop()
    dlg_ar._show_png(dlg_ar.request, _tiny_png())
    assert dlg_ar._last_pix is not None and not dlg_ar._last_pix.isNull()
    assert dlg_ar.image.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
    assert dlg_ar.image.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Ignored
    dlg_ar.resize(QSize(1300, 760))
    app.processEvents()
    dlg_ar.resize(QSize(1120, 640))
    app.processEvents()
    assert not dlg_ar.debounce.isActive()
    assert renders == 1

    dlg_ar.close()
    assert dlg_ar._closed is True

    dlg_en = StyleDialog(parent, DEFAULT, None, 10.0, "hi", 0.0, "en")
    assert dlg_en.font_box.writingSystem() == QFontDatabase.WritingSystem.Any
    dlg_en.close()

    dlg_ja = StyleDialog(parent, DEFAULT, None, 10.0, "hi", 0.0, "ja")
    assert dlg_ja.font_box.writingSystem() == QFontDatabase.WritingSystem.Any
    dlg_ja.close()


def test_setup_wizard_preserves_speech_model(app, monkeypatch, tmp_path: Path):
    monkeypatch.setenv("SUBLOC_DATA", str(tmp_path))
    # Prevent background hardware detection from running subprocesses in tests
    monkeypatch.setattr(
        "subloc.ui.setup.threading.Thread", lambda *a, **kw: type("T", (), {"start": lambda self: None})()
    )

    cfg_rerun = Config(setup_done=True, provider="builtin", speech_model="large-v3")
    wiz = SetupWizard(cfg=cfg_rerun)
    wiz._save()
    assert cfg_rerun.speech_model == "large-v3"
    wiz.close()

    cfg_fresh = Config(setup_done=False, provider="builtin", speech_model="medium")
    wiz_fresh = SetupWizard(cfg=cfg_fresh)
    wiz_fresh._save()
    assert cfg_fresh.speech_model == DEFAULT_SPEECH
    wiz_fresh.close()


def test_stage_box_paints_ltr_and_rtl(app):
    for direction in (Qt.LayoutDirection.LeftToRight, Qt.LayoutDirection.RightToLeft):
        for state, caption, value in (
            ("waiting", "1 \u00b7 Audio", "\u2014"),
            ("now", "2 \u00b7 Listening with a very long caption", "50%"),
            ("done", "3 \u00b7 Names", "Done"),
            ("failed", "4 \u00b7 Translating", "Error"),
        ):
            box = StageBox(caption)
            box.setLayoutDirection(direction)
            box.resize(150, 56)
            box.set(state, value)
            pix = box.grab()
            assert not pix.isNull()


def test_theme_stylesheet_check_and_rtl(monkeypatch):
    monkeypatch.setattr(i18n, "rtl", lambda: False)
    ltr_css = theme.stylesheet()
    assert "check-dark.svg" in ltr_css
    assert "right: 8px;" in ltr_css
    assert "padding-right: 26px;" in ltr_css

    monkeypatch.setattr(i18n, "rtl", lambda: True)
    rtl_css = theme.stylesheet()
    assert "check-dark.svg" in rtl_css
    assert "left: 8px;" in rtl_css
    assert "padding-left: 26px;" in rtl_css
