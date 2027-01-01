"""The Library: adding and removing folders, scans on a background thread, watching folders, opt-in posters,
and statuses after Subloc worked on a video.

Part of the main window (MainWindow in app.py inherits it).
"""

import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QDialog,
    QMessageBox,
)

from .. import library, posters, recent
from ..langs import LANGS
from .i18n import tr
from .library_cards import ExistingSubtitlesDialog

if TYPE_CHECKING:
    from .app import MainWindow


class LibraryMixin:
    lib_job: threading.Thread | None
    poster_job: threading.Thread | None

    def _library_changed(self: "MainWindow", save: bool = True) -> None:
        if save:
            library.save(self.lib)
        if self.stack.currentWidget() is self.libp:  # otherwise it's drawn when the page is shown
            self.libp.set_library(self.lib, self.home.tgt.currentData())

    def add_library_folder(self: "MainWindow", folder: str) -> None:
        folder = os.path.normpath(folder)
        if not library.add_root(self.lib, Path(folder)):
            msg = tr("{folder} is inside a folder that's already in the library.", folder=folder)
            self.toast(msg, "warning")
            return
        self._library_changed()
        self._scan(folder, deep=True)  # the first scan; after that only Refresh (or watching) reads it again

    def refresh_library(self: "MainWindow", folder: str) -> None:
        for f in [folder] if folder else self.lib.roots:
            self._scan(os.path.normpath(f), deep=True)

    def remove_library_root(self: "MainWindow", root: str) -> None:
        if QMessageBox.question(self, tr("Remove from library?"),
                                tr("{folder} won't be listed any more. Nothing is deleted from your disk.",
                                   folder=root)) != QMessageBox.StandardButton.Yes:  # fmt: skip
            return
        k = recent.key(root)
        self._scans = [s for s in self._scans if not library.inside(recent.key(s[0]), k)]
        library.remove_root(self.lib, root)
        self._library_changed()
        self._update_watcher()
        self.toast(tr("Removed from the library. Nothing was deleted from your disk."), "ok")

    def queue_from_library(
        self: "MainWindow",
        videos: list[str],
        *,
        force: bool = False,
        output_tag: str = "",
    ) -> None:
        self.add_to_queue([Path(v) for v in videos], force=force, output_tag=output_tag)
        self.show_page("queue")

    def _ask_existing_subtitles(self: "MainWindow", count: int, target: str) -> tuple[bool, str] | None:
        lang_name = tr(LANGS.get(target, target))
        dlg = ExistingSubtitlesDialog(self, count, lang_name, target)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            return dlg.choice
        return None

    def queue_existing_from_library(self: "MainWindow", videos: list[str]) -> None:
        if not videos:
            return
        target = self.home.tgt.currentData() or "ar"
        idx = self.lib.index()
        existing = sum(1 for p in videos if (v := idx.get(recent.key(p))) is not None and v.status(target) == "done")
        choice = self._ask_existing_subtitles(existing or len(videos), target)
        if choice is None:
            return
        force, output_tag = choice
        self.queue_from_library(videos, force=force, output_tag=output_tag)

    def set_library_view(self: "MainWindow", mode: str) -> None:
        self.cfg.library_view = mode if mode in ("cards", "tree") else "cards"
        self.cfg.save()

    def set_library_posters(self: "MainWindow", mode: str) -> None:
        mode = mode if mode in ("ask", "fetch", "none") else "ask"
        self.cfg.library_posters = mode
        self.cfg.save()
        self.libp.set_poster_mode(mode)
        if mode == "fetch":
            self.fetch_library_posters(user_initiated=True)
        elif mode == "none":
            self.stop_library_posters()

    def fetch_library_posters(self: "MainWindow", *, user_initiated: bool = False) -> None:
        if self.poster_job is not None:
            self.toast(tr("Already fetching posters…"), "info")
            return
        if self.cfg.library_posters != "fetch":
            self.cfg.library_posters = "fetch"
            self.cfg.save()
            self.libp.set_poster_mode("fetch")
        target = self.home.tgt.currentData() or "ar"
        entries = library.group_library(self.lib, target)
        missing = [
            (e.id, e.title, e.kind)
            for e in entries
            if not (e.local_poster and os.path.isfile(e.local_poster))
            and posters.cached_poster(e.title, e.kind) is None
        ]
        if not missing:
            self.libp.refresh_poster_banner()
            if user_initiated:
                self.toast(tr("All titles already have posters"), "info")
            return
        self.poster_cancel = threading.Event()
        cancel = self.poster_cancel
        bus = self.bus
        total = len(missing)
        self.libp.set_poster_progress(0, total, 0)

        def work() -> None:
            found = 0
            done = 0
            try:
                workers = min(3, total)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    it = iter(missing)
                    in_flight: dict[Future[Path | None], str] = {}

                    def submit_next() -> bool:
                        if cancel.is_set():
                            return False
                        try:
                            eid, title, kind = next(it)
                        except StopIteration:
                            return False
                        in_flight[pool.submit(posters.fetch_poster, title, kind, cancel)] = eid
                        return True

                    for _ in range(workers):
                        if not submit_next():
                            break

                    while in_flight:
                        completed, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                        for fut in completed:
                            eid = in_flight.pop(fut)
                            try:
                                hit = fut.result()
                            except Exception:
                                hit = None
                            done += 1
                            if hit is not None:
                                found += 1
                                bus.lib_poster.emit(eid, str(hit))
                            bus.lib_poster_progress.emit(done, total, found)
                            if not cancel.is_set():
                                submit_next()
            finally:
                bus.lib_posters_done.emit(found, total, cancel.is_set())

        job = threading.Thread(target=work, daemon=True)
        self.poster_job = job
        job.start()

    def stop_library_posters(self: "MainWindow") -> None:
        self.poster_cancel.set()
        if self.poster_job is not None:
            self.libp.poster_stop_btn.setEnabled(False)
            self.libp.poster_stop_btn.setText(tr("Stopping…"))

    def _on_lib_poster(self: "MainWindow", entry_id: str, path: str) -> None:
        self.libp.update_poster(entry_id, path)

    def _on_lib_poster_progress(self: "MainWindow", done: int, total: int, found: int) -> None:
        if self.poster_job is not None:
            self.libp.set_poster_progress(done, total, found)

    def _on_lib_posters_done(self: "MainWindow", found: int, total: int, stopped: bool) -> None:
        self.poster_job = None
        self.libp.set_poster_progress(0, 0, 0)
        self.libp.refresh_poster_banner()
        if stopped:
            self.toast(tr("Poster fetch stopped ({found} of {total} found)", found=found, total=total), "warning")
        elif found >= total:
            self.toast(tr("Fetched all {found} posters", found=found), "ok")
        elif found > 0:
            self.toast(tr("Fetched {found} of {total} posters", found=found, total=total), "ok")
        else:
            self.toast(tr("No matching posters found for {total} titles", total=total), "info")

    def _scan(self: "MainWindow", folder: str, deep: bool) -> None:
        if (folder, deep) not in self._scans:
            self._scans.append((folder, deep))
        self._next_scan()

    def _next_scan(self: "MainWindow") -> None:
        while self.lib_job is None and self._scans:
            folder, deep = self._scans.pop(0)
            if os.path.isdir(folder):
                self._start_scan(folder, deep)
            elif deep:  # unplugged drive or deleted: keep what the index knows
                msg = tr("{folder} can't be reached. Is the drive connected?", folder=folder)
                self.toast(msg, "warning", secs=7)

    def _start_scan(self: "MainWindow", folder: str, deep: bool) -> None:
        name = os.path.basename(folder.rstrip("\\/")) or folder
        bus, cancel, lib, last = self.bus, self.lib_cancel, self.lib, [0.0]

        def progress(stage: str, n: int, total: int) -> None:
            if time.time() - last[0] > 0.2:
                last[0] = time.time()
                bus.lib_progress.emit(
                    tr("Reading {folder}… {n} videos found", folder=name, n=n) if stage == "files"
                    else tr("Checking the subtitles inside new videos… {n} of {total}", n=n, total=total))  # fmt: skip

        def work() -> None:
            try:
                bus.lib_scanned.emit(library.scan_folder(folder, lib, deep, cancel, progress if deep else None))
            except Exception:  # stopped, or the folder vanished midway
                bus.lib_scanned.emit(None)

        if deep:
            self.libp.set_progress(tr("Reading {folder}…", folder=name))
        job = threading.Thread(target=work, daemon=True)
        self.lib_job = job
        job.start()

    def _on_lib_scanned(self: "MainWindow", s: library.Scan | None) -> None:
        self.lib_job = None
        self.libp.set_progress("")
        if s is not None and any(library.inside(recent.key(s.folder), recent.key(r)) for r in self.lib.roots):
            library.apply(self.lib, s)  # (skipped when its folder was removed from the library meanwhile)
            self._library_changed()
            self._update_watcher()
            if s.deep:  # a scan the user asked for (watching reads folders quietly)
                name = os.path.basename(s.folder.rstrip("\\/")) or s.folder
                self.toast(tr("{folder}: {n} videos found", folder=name, n=len(s.videos)), "ok")
            if self.cfg.library_posters == "fetch" and self.poster_job is None:
                self.fetch_library_posters()
        self._next_scan()

    def set_library_watch(self: "MainWindow", on: bool) -> None:
        self.lib.watch = on
        library.save(self.lib)
        self._update_watcher()

    def _update_watcher(self: "MainWindow") -> None:
        want = {recent.key(f): f for f in self.lib.folders if os.path.isdir(f)} if self.lib.watch else {}
        have = {recent.key(f): f for f in self.watcher.directories()}
        if old := [p for k, p in have.items() if k not in want]:
            self.watcher.removePaths(old)
        if new := [p for k, p in want.items() if k not in have]:
            self.watcher.addPaths(new)

    def _on_dir_changed(self: "MainWindow", folder: str) -> None:
        self._changed.add(os.path.normpath(folder))
        self._change_timer.start()

    def _flush_changes(self: "MainWindow") -> None:
        for folder in sorted(self._changed):
            self._scan(folder, deep=False)  # its own files, plus any new subfolders
        self._changed.clear()

    def _library_video_done(self: "MainWindow", video: Path) -> None:
        """Subloc wrote subtitles or progress next to a video: update its line in the library."""
        if library.refresh_video(self.lib, video):
            self._library_changed()
