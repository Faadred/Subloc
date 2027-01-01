"""UI tests for Library Cards, 6-season Show Detail, opt-in posters, additional translation, and save_source_srt."""

import os
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QModelIndex, QRect, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication, QStyleOptionViewItem

from subloc import batch, config, library, posters, recent
from subloc.batch import Item
from subloc.config import Config
from subloc.library import Library, Video
from subloc.ui import app as ui_app
from subloc.ui import i18n, theme
from subloc.ui.app import MainWindow
from subloc.ui.library_cards import (
    CARD_H,
    CARD_PAD,
    CARD_W,
    ExistingSubtitlesDialog,
)
from subloc.ui.library_page import LibraryPage


@pytest.fixture(scope="module")
def qapp():
    inst = QApplication.instance() or QApplication([])
    assert isinstance(inst, QApplication)
    theme.load_fonts()
    inst.setStyleSheet(theme.stylesheet())
    return inst


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SUBLOC_DATA", str(data))
    monkeypatch.setattr(config, "data_dir", lambda: data)
    monkeypatch.setattr(library, "data_dir", lambda: data)
    monkeypatch.setattr(posters, "posters_dir", lambda: data / "library_posters")
    monkeypatch.setattr(recent, "_file", lambda: data / "recent.json")
    monkeypatch.setattr(batch, "_queue_file", lambda: data / "queue.json")
    monkeypatch.setattr(MainWindow, "check_engine", lambda self: None)
    monkeypatch.setattr(MainWindow, "_make_engine", lambda self: None)
    return data


def _touch(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _make_poster_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = QImage(120, 180, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.darkCyan)
    img.save(str(path))
    return path


def _build_six_season_library(tmp_path: Path, *, with_local_poster: bool = False) -> Library:
    root = tmp_path / "Media"
    videos: list[Video] = []
    folders: list[str] = [str(root)]

    show = root / "Epic Show"
    folders.append(str(show))
    if with_local_poster:
        _make_poster_png(show / "poster.png")

    # 6 seasons: S1 done (3/3), S2 partial (1/3), S3..S6 untranslated (0/3)
    done_per_season = [3, 1, 0, 0, 0, 0]
    for s_idx, done_n in enumerate(done_per_season, start=1):
        sf = show / f"Season {s_idx}"
        folders.append(str(sf))
        for ep in range(1, 4):
            vp = _touch(sf / f"Epic.S0{s_idx}E0{ep}.mkv")
            subs = ["ar"] if ep <= done_n else ["en"]
            videos.append(Video(str(vp), size=1_000_000, subs=subs, duration=2700.0))

    # Completed movie (no poster)
    movie_dir = root / "Done Movie (2022)"
    folders.append(str(movie_dir))
    mp = _touch(movie_dir / "Done.Movie.2022.mkv")
    videos.append(Video(str(mp), size=2_000_000, subs=["ar"], duration=7200.0))

    # Untranslated movie (no poster)
    movie2_dir = root / "Fresh Movie (2024)"
    folders.append(str(movie2_dir))
    mp2 = _touch(movie2_dir / "Fresh.Movie.2024.mkv")
    videos.append(Video(str(mp2), size=2_500_000, subs=[], duration=6400.0))

    return Library(roots=[str(root)], watch=False, videos=videos, folders=folders)


def test_cards_and_tree_view_switch_persists_in_config(qapp, isolated_env, tmp_path):
    lib = _build_six_season_library(tmp_path)
    library.save(lib)

    win = MainWindow()
    try:
        assert win.cfg.library_view == "cards"
        assert win.libp.view_mode == "cards"
        win.show_page("library")
        assert win.libp.body.currentWidget() is win.libp.cards_view

        # Switch to Tree via SegControl
        win.libp.view_toggle.keys["tree"].click()
        assert win.libp.view_mode == "tree"
        assert win.libp.body.currentWidget() is win.libp.tree
        assert Config.load().library_view == "tree"
        assert win.libp.poster_banner.isHidden()

        # Re-open window and verify Tree view restored
        win2 = MainWindow()
        try:
            assert win2.cfg.library_view == "tree"
            assert win2.libp.view_mode == "tree"
            win2.show_page("library")
            assert win2.libp.body.currentWidget() is win2.libp.tree

            # Switch back to Cards
            win2.libp.view_toggle.keys["cards"].click()
            assert Config.load().library_view == "cards"
            assert win2.libp.body.currentWidget() is win2.libp.cards_view
        finally:
            win2.close()
    finally:
        win.close()


def test_six_season_show_detail_pills_filtering_and_never_disabled_translate(qapp, isolated_env, tmp_path):
    lib = _build_six_season_library(tmp_path, with_local_poster=True)
    page = LibraryPage()
    page.set_view_mode("cards")
    page.set_poster_mode("none")
    page.set_library(lib, "ar")
    page.show()
    qapp.processEvents()

    # 3 entries: Done Movie, Epic Show, Fresh Movie
    assert page.cards_model.rowCount() == 3

    # Clicking Series card opens Show Detail view
    show_row = next(i for i, e in enumerate(page.cards_model.entries) if e.title == "Epic Show")
    page._card_clicked(page.cards_model.index(show_row, 0))
    assert page.in_detail()
    assert page.body.currentWidget() is page.detail_view

    # Season pills: All + Season 1..6 = 7 pills
    dv = page.detail_view
    assert len(dv.season_buttons) == 7
    assert dv.episodes.topLevelItemCount() == 18  # 6 * 3
    assert dv.primary_btn.isEnabled()
    assert "14" in dv.primary_btn.text()  # 18 - 4 done = 14 untranslated
    assert not dv.secondary_btn.isHidden()

    # Click Season 1 (3/3 DONE!) -> primary button MUST stay enabled as "Additional translation…"
    dv.season_buttons[1].click()
    assert dv.selected_season == 0
    assert dv.episodes.topLevelItemCount() == 3
    assert dv.primary_btn.isEnabled()
    assert dv.primary_btn.text() == "Additional translation…"
    assert dv.secondary_btn.isHidden()

    existing_emitted: list[list[str]] = []
    dv.translate_existing.connect(existing_emitted.append)
    dv.primary_btn.click()
    assert len(existing_emitted) == 1 and len(existing_emitted[0]) == 3

    # Click Season 2 (1/3 partial) -> primary translates 2 untranslated, secondary translates all 3
    dv.season_buttons[2].click()
    assert dv.episodes.topLevelItemCount() == 3
    assert dv.primary_btn.isEnabled()
    assert "2" in dv.primary_btn.text()
    assert not dv.secondary_btn.isHidden() and "3" in dv.secondary_btn.text()

    # Untranslated filter hides the 1 done episode in Season 2
    page._set_filter("missing")
    visible_eps = [
        dv.episodes.topLevelItem(i)
        for i in range(dv.episodes.topLevelItemCount())
        if not dv.episodes.topLevelItem(i).isHidden()
    ]
    assert len(visible_eps) == 2

    # Back returns to Cards grid
    dv.back_btn.click()
    assert not page.in_detail()
    assert page.body.currentWidget() is page.cards_view
    # Untranslated filter in Cards grid hides "Done Movie"
    assert [e.title for e in page.cards_model.entries] == ["Epic Show", "Fresh Movie (2024)"]

    # Clear filter and check completed movie card: Translate button stays ENABLED
    page._set_filter("all")
    done_row = next(i for i, e in enumerate(page.cards_model.entries) if "Done Movie" in e.title)
    page.cards_view.setCurrentIndex(page.cards_model.index(done_row, 0))
    page._selected()
    assert not page.open_btn.isHidden()
    assert page.translate_btn.isEnabled()
    assert page.translate_btn.text() == "Additional translation…"

    # Check Tree view on a completed video: Translate button ALSO stays ENABLED
    page.set_view_mode("tree")
    done_video_item = next(
        it
        for it in page._all_items()
        if it.data(0, Qt.ItemDataRole.UserRole)[0] == "video" and "Done.Movie" in it.text(0)
    )
    page.tree.setCurrentItem(done_video_item)
    done_video_item.setSelected(True)
    page._selected()
    assert page.translate_btn.isEnabled()
    assert page.translate_btn.text() == "Additional translation…"
    page.close()


def test_poster_banner_opt_in_and_decline_persistence(qapp, isolated_env, tmp_path, monkeypatch):
    lib = _build_six_season_library(tmp_path, with_local_poster=False)
    library.save(lib)

    win = MainWindow()
    try:
        win.show_page("library")
        win.show()
        qapp.processEvents()
        # library_posters defaults to "ask" and entries lack posters -> banner is visible
        assert win.cfg.library_posters == "ask"
        assert not win.libp.poster_banner.isHidden()

        # Decline -> "Use titles only" persists "none" and hides banner
        win.libp.poster_banner.titles_btn.click()
        assert win.cfg.library_posters == "none"
        assert Config.load().library_posters == "none"
        assert win.libp.poster_banner.isHidden()

        # Reset to "ask" -> banner returns; click "Fetch posters" -> persists "fetch" & fetches in background
        win.set_library_posters("ask")
        assert not win.libp.poster_banner.isHidden()

        fetched_titles: list[tuple[str, str]] = []
        done_ev = threading.Event()
        fake_poster = _make_poster_png(tmp_path / "fetched.png")

        def fake_fetch(title: str, kind: str, cancel=None):
            fetched_titles.append((title, kind))
            return fake_poster

        monkeypatch.setattr(posters, "fetch_poster", fake_fetch)
        win.bus.lib_posters_done.connect(lambda _f, _t, _s: done_ev.set())

        win.libp.poster_banner.fetch_btn.click()
        assert win.cfg.library_posters == "fetch"
        assert Config.load().library_posters == "fetch"
        assert win.libp.poster_banner.isHidden()

        assert win.poster_job is not None
        win.poster_job.join(timeout=5.0)
        qapp.processEvents()
        assert done_ev.is_set()
        assert len(fetched_titles) == 3
        assert len(win.libp.cards_model.extra_posters) == 3
        assert win.libp.poster_progress.isHidden()
        assert win.libp.posters_btn.isEnabled()
    finally:
        win.close()


def test_poster_banner_hidden_when_all_entries_have_local_posters(qapp, isolated_env, tmp_path):
    root = tmp_path / "Single"
    _make_poster_png(root / "poster.png")
    vp = _touch(root / "OnlyMovie.mkv")
    lib = Library(roots=[str(root)], videos=[Video(str(vp))], folders=[str(root)])

    page = LibraryPage()
    page.set_view_mode("cards")
    page.set_poster_mode("ask")
    page.set_library(lib, "ar")
    assert page.poster_banner.isHidden()
    page.close()


def test_title_only_and_poster_cards_paint_cleanly_ltr_and_rtl(qapp, isolated_env, tmp_path):
    lib = _build_six_season_library(tmp_path, with_local_poster=True)
    prev_lang = i18n.LANG
    prev_dir = qapp.layoutDirection()
    try:
        for lang, direction in (("en", Qt.LayoutDirection.LeftToRight), ("ar", Qt.LayoutDirection.RightToLeft)):
            i18n.set_language(lang)
            qapp.setLayoutDirection(direction)
            page = LibraryPage()
            page.set_view_mode("cards")
            page.set_poster_mode("none")
            page.set_library(lib, "ar")
            delegate = page.cards_view.itemDelegate()
            assert delegate is not None

            for row in range(page.cards_model.rowCount()):
                img = QImage(CARD_W + CARD_PAD * 2, CARD_H + CARD_PAD * 2, QImage.Format.Format_ARGB32)
                img.fill(Qt.GlobalColor.transparent)
                p = QPainter(img)
                opt = QStyleOptionViewItem()
                opt.rect = QRect(0, 0, img.width(), img.height())
                opt.widget = page.cards_view
                idx: QModelIndex = page.cards_model.index(row, 0)
                delegate.paint(p, opt, idx)
                p.end()
                assert not img.isNull()
                # Verify card actually painted non-transparent pixels
                assert img.pixelColor(img.width() // 2, img.height() // 2).alpha() > 0
            page.close()
    finally:
        i18n.set_language(prev_lang)
        qapp.setLayoutDirection(prev_dir)


def test_existing_subtitles_dialog_choices_and_queue_force_reset_and_item_opts(
    qapp, isolated_env, tmp_path, monkeypatch
):
    # 1. Test modal dialog buttons directly
    d1 = ExistingSubtitlesDialog(None, 1, "Arabic", "ar")
    d1.create_btn.click()
    assert d1.choice == (True, "subloc")

    d2 = ExistingSubtitlesDialog(None, 3, "Arabic", "ar")
    d2.replace_btn.click()
    assert d2.choice == (True, "")

    d3 = ExistingSubtitlesDialog(None, 2, "Arabic", "ar")
    d3.cancel_btn.click()
    assert d3.choice is None

    # 2. Test LibraryMixin.queue_existing_from_library + QueueMixin.add_to_queue resetting done/skipped + item_opts
    v1 = _touch(tmp_path / "ep1.mkv").resolve()
    v2 = _touch(tmp_path / "ep2.mkv").resolve()
    lib = Library(
        roots=[str(tmp_path)],
        videos=[Video(str(v1), subs=["ar"]), Video(str(v2), subs=["ar"])],
        folders=[str(tmp_path)],
    )
    library.save(lib)

    win = MainWindow()
    try:
        # Pre-seed queue with v1 done and v2 skipped
        win.queue = [Item(v1, status="done"), Item(v2, status="skipped", error="already done")]

        # Cancel does nothing
        monkeypatch.setattr(win, "_ask_existing_subtitles", lambda count, tgt: None)
        win.queue_existing_from_library([str(v1), str(v2)])
        assert [it.status for it in win.queue] == ["done", "skipped"]

        # Accept "Create additional translation" resets both items to waiting with force=True, output_tag="subloc"
        monkeypatch.setattr(win, "_ask_existing_subtitles", lambda count, tgt: (True, "subloc"))
        win.queue_existing_from_library([str(v1), str(v2)])
        assert [it.status for it in win.queue] == ["waiting", "waiting"]
        assert [it.error for it in win.queue] == ["", ""]
        assert [(it.force, it.output_tag) for it in win.queue] == [(True, "subloc"), (True, "subloc")]
        assert win.stack.currentWidget() is win.queuep

        # start_queue passes item_opts to run_batch
        captured: dict = {}
        done_ev = threading.Event()

        def fake_run_batch(videos, opt, rep=None, cancel=None, item_opts=None):
            captured["videos"] = videos
            captured["item_opts"] = item_opts
            done_ev.set()
            return []

        monkeypatch.setattr("subloc.ui.queue_ctl.run_batch", fake_run_batch)
        monkeypatch.setattr(win, "_take_gpu", lambda what: True)
        win.start_queue()
        assert done_ev.wait(timeout=5.0)
        qapp.processEvents()
        assert captured["item_opts"] == {v1: (True, "subloc"), v2: (True, "subloc")}
    finally:
        if win.queue_job is not None:
            win.queue_job.join(timeout=2.0)
        win.close()


def test_settings_save_source_srt_persists_and_wires_to_options(qapp, isolated_env):
    win = MainWindow()
    try:
        assert win.cfg.save_source_srt is False
        assert win.settingsp.save_source_srt.currentData() is False
        assert win.options().save_source_srt is False

        # Toggle On in SettingsPage
        idx_on = win.settingsp.save_source_srt.findData(True)
        assert idx_on >= 0
        win.settingsp.save_source_srt.setCurrentIndex(idx_on)
        assert win.cfg.save_source_srt is True
        assert Config.load().save_source_srt is True
        assert win.options().save_source_srt is True

        # Reload MainWindow and confirm restored
        win2 = MainWindow()
        try:
            assert win2.cfg.save_source_srt is True
            assert win2.settingsp.save_source_srt.currentData() is True
            assert win2.options().save_source_srt is True
        finally:
            win2.close()
    finally:
        win.close()


def test_ui_app_module_exposes_bus_poster_signals():
    assert hasattr(ui_app.Bus, "lib_poster")
    assert hasattr(ui_app.Bus, "lib_poster_progress")
    assert hasattr(ui_app.Bus, "lib_posters_done")


def test_poster_progress_bar_updates_and_hides(qapp, isolated_env, tmp_path):
    lib = _build_six_season_library(tmp_path, with_local_poster=False)
    page = LibraryPage()
    page.set_view_mode("cards")
    page.set_library(lib, "ar")
    page.show()
    qapp.processEvents()

    assert page.poster_progress.isHidden()
    assert page.posters_btn.isEnabled()

    page.set_poster_progress(0, 5, 0)
    assert not page.poster_progress.isHidden()
    assert page.poster_progress_bar.maximum() == 5
    assert page.poster_progress_bar.value() == 0
    assert page.poster_progress_lbl.text() == "Fetching posters… 0 of 5 (0 found)"
    assert not page.posters_btn.isEnabled()

    page.set_poster_progress(3, 5, 2)
    assert page.poster_progress_bar.value() == 3
    assert page.poster_progress_lbl.text() == "Fetching posters… 3 of 5 (2 found)"

    page.set_poster_progress(0, 0, 0)
    assert page.poster_progress.isHidden()
    assert page.posters_btn.isEnabled()
    assert page.poster_stop_btn.isEnabled()
    assert page.poster_stop_btn.text() == "Stop"
    page.close()


def test_poster_fetch_live_progress_stop_and_completion_toasts(qapp, isolated_env, tmp_path, monkeypatch):
    lib = _build_six_season_library(tmp_path, with_local_poster=False)
    library.save(lib)
    fake_poster = _make_poster_png(tmp_path / "hit.png")

    win = MainWindow()
    toasts: list[tuple[str, str]] = []
    monkeypatch.setattr(win, "toast", lambda text, kind="info", **kw: toasts.append((text, kind)))
    try:
        win.show_page("library")
        win.show()
        qapp.processEvents()

        # 1. Partial fetch (2 found, 1 miss) emits progress for every title and shows partial toast
        progress_events: list[tuple[int, int, int]] = []
        done_events: list[tuple[int, int, bool]] = []
        win.bus.lib_poster_progress.connect(lambda d, t, f: progress_events.append((d, t, f)))
        win.bus.lib_posters_done.connect(lambda f, t, s: done_events.append((f, t, s)))

        def partial_fetch(title: str, kind: str, cancel=None):
            return None if "Fresh" in title else fake_poster

        monkeypatch.setattr(posters, "fetch_poster", partial_fetch)
        win.fetch_library_posters(user_initiated=True)
        assert not win.libp.poster_progress.isHidden()
        assert win.poster_job is not None
        win.poster_job.join(timeout=5.0)
        qapp.processEvents()

        assert len(progress_events) == 3
        assert progress_events[-1] == (3, 3, 2)
        assert done_events[-1] == (2, 3, False)
        assert win.libp.poster_progress.isHidden()
        assert toasts[-1] == ("Fetched 2 of 3 posters", "ok")

        # 2. All found -> "Fetched all 3 posters"
        toasts.clear()
        monkeypatch.setattr(posters, "fetch_poster", lambda title, kind, cancel=None: fake_poster)
        win.fetch_library_posters(user_initiated=True)
        assert win.poster_job is not None
        win.poster_job.join(timeout=5.0)
        qapp.processEvents()
        assert toasts[-1] == ("Fetched all 3 posters", "ok")

        # 3. None found -> "No matching posters found for 3 titles"
        toasts.clear()
        monkeypatch.setattr(posters, "fetch_poster", lambda title, kind, cancel=None: None)
        win.fetch_library_posters(user_initiated=True)
        assert win.poster_job is not None
        win.poster_job.join(timeout=5.0)
        qapp.processEvents()
        assert toasts[-1] == ("No matching posters found for 3 titles", "info")

        # 4. Stop button sets cancel, disables stop button, and emits stopped toast
        toasts.clear()
        started = threading.Event()
        release = threading.Event()

        def blocking_fetch(title: str, kind: str, cancel=None):
            started.set()
            if cancel is not None:
                cancel.wait(timeout=3.0)
            release.wait(timeout=0.1)
            return None

        monkeypatch.setattr(posters, "fetch_poster", blocking_fetch)
        win.fetch_library_posters(user_initiated=True)
        assert started.wait(timeout=3.0)

        # Clicking fetch again while running shows info toast
        win.fetch_library_posters(user_initiated=True)
        assert toasts[-1] == ("Already fetching posters…", "info")

        # Click Stop button on the inline strip
        win.libp.poster_stop_btn.click()
        assert win.poster_cancel.is_set()
        assert not win.libp.poster_stop_btn.isEnabled()
        assert win.libp.poster_stop_btn.text() == "Stopping…"
        release.set()

        assert win.poster_job is not None
        win.poster_job.join(timeout=5.0)
        qapp.processEvents()
        assert win.libp.poster_progress.isHidden()
        assert toasts[-1] == ("Poster fetch stopped (0 of 3 found)", "warning")

        # 5. All titles already have posters -> info toast when user_initiated=True
        toasts.clear()
        monkeypatch.setattr(posters, "cached_poster", lambda title, kind: fake_poster)
        win.fetch_library_posters(user_initiated=True)
        assert toasts[-1] == ("All titles already have posters", "info")
    finally:
        win.close()


def test_new_poster_progress_strings_have_arabic_translations():
    keys = (
        "Fetching posters… {done} of {total} ({found} found)",
        "Already fetching posters…",
        "All titles already have posters",
        "Poster fetch stopped ({found} of {total} found)",
        "Fetched all {found} posters",
        "Fetched {found} of {total} posters",
        "No matching posters found for {total} titles",
    )
    for k in keys:
        assert k in i18n.AR and i18n.AR[k].strip()
