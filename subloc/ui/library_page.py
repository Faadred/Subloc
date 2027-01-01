"""The Library screen: poster Cards view with Show Detail drill-down, plus the classic Tree view."""

import os
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, QModelIndex, QPoint, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import posters
from ..batch import natural
from ..langs import LANGS
from ..library import Library, LibraryEntry, Video, group_library
from ..recent import key
from . import icons
from . import theme as t
from .i18n import tr
from .library_cards import (
    ROLE_ENTRY,
    STATUS,
    CardsModel,
    PosterBanner,
    PosterCache,
    PosterCardDelegate,
    ShowDetailView,
    fmt_size,
)
from .pages import SegControl
from .widgets import fmt_time, label

ROLE = Qt.ItemDataRole.UserRole  # ("folder" | "video", path)


class _Node:
    def __init__(self, path: str):
        self.path = path
        self.folders: dict[str, _Node] = {}
        self.videos: list[Video] = []


class LibraryPage(QWidget):
    add_folder = Signal(str)
    refresh = Signal(str)  # a folder; "" = every library folder
    remove_root = Signal(str)
    watch = Signal(bool)
    open_video = Signal(str)
    translate = Signal(list)  # untranslated video paths to put in the queue
    translate_existing = Signal(list)  # video paths where subtitles already exist -> show choice dialog
    reveal = Signal(str)
    view_changed = Signal(str)  # "cards" | "tree"
    poster_mode_changed = Signal(str)  # "fetch" | "none"
    fetch_posters = Signal()
    stop_posters = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        self.lib = Library()
        self.target = "ar"
        self.view_mode = "cards"  # "cards" | "tree"
        self.poster_mode = "ask"  # "ask" | "fetch" | "none"
        self.scope: dict[str, list[Video]] = {}  # folder key → every video under it
        self._entries: list[LibraryEntry] = []
        self._active_show_id: str | None = None
        self.built = False

        self.poster_cache = PosterCache()
        self.cards_model = CardsModel(self.poster_cache, self)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 18)
        lay.setSpacing(12)

        # ---- Header toolbar
        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(label("Library", "title"))
        head.addSpacing(4)
        self.summary = label("", "muted")
        head.addWidget(self.summary)
        head.addStretch()

        self.search = QLineEdit()
        self.search.addAction(icons.icon("search", t.FAINT), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setPlaceholderText(tr("Search"))
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(190)
        self.search.textChanged.connect(self._apply_filter)

        self.filter = SegControl([("all", "All"), ("missing", "Untranslated")])
        self.missing_only = False
        self.filter.changed.connect(self._set_filter)

        self.view_toggle = SegControl([("cards", "Cards"), ("tree", "Tree")])
        self.view_toggle.changed.connect(self._on_view_toggled)

        self.posters_btn = QPushButton(tr("Posters"))
        self.posters_btn.setObjectName("postersBtn")
        self.posters_btn.setIcon(icons.icon("film", t.TEXT))
        self.posters_btn.setToolTip(tr("Fetch cover posters or switch to titles only"))
        pmenu = QMenu(self.posters_btn)
        pmenu.addAction(tr("Fetch missing posters"), self.fetch_posters.emit)
        pmenu.addAction(tr("Use titles only"), lambda: self.poster_mode_changed.emit("none"))
        self.posters_btn.setMenu(pmenu)

        self.watch_box = QCheckBox("Watch for changes")
        self.watch_box.setObjectName("watch")
        self.watch_box.setToolTip(
            "Update the list by itself when videos are added, removed or renamed in these "
            "folders. Network drives may not report changes."
        )
        self.watch_box.toggled.connect(self.watch.emit)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setIcon(icons.icon("refresh-cw", t.TEXT))
        self.refresh_btn.setToolTip("Read every library folder again")
        self.refresh_btn.clicked.connect(lambda: self.refresh.emit(""))

        self.add_btn = QPushButton("Add folder…")
        self.add_btn.setObjectName("primary")
        self.add_btn.setIcon(icons.icon("folder-plus", t.ACCENT_INK))
        self.add_btn.clicked.connect(self.choose_folder)

        for w in (
            self.search,
            self.filter,
            self.view_toggle,
            self.posters_btn,
            self.watch_box,
            self.refresh_btn,
            self.add_btn,
        ):
            head.addWidget(w)
        lay.addLayout(head)

        self.progress = label("", "muted")
        self.progress.hide()
        lay.addWidget(self.progress)

        # ---- Inline poster fetch progress strip
        self.poster_progress = QFrame(self)
        self.poster_progress.setObjectName("posterProgress")
        pplay = QHBoxLayout(self.poster_progress)
        pplay.setContentsMargins(14, 9, 14, 9)
        pplay.setSpacing(12)
        pp_icon = QLabel()
        pp_icon.setPixmap(icons.pixmap("film", t.ACCENT, 16))
        self.poster_progress_lbl = label("", "muted")
        self.poster_progress_lbl.setStyleSheet(f"color: {t.TEXT};")
        self.poster_progress_bar = QProgressBar()
        self.poster_progress_bar.setObjectName("posterProgressBar")
        self.poster_progress_bar.setTextVisible(False)
        self.poster_progress_bar.setFixedHeight(8)
        self.poster_progress_bar.setMinimumWidth(140)
        self.poster_stop_btn = QPushButton(tr("Stop"))
        self.poster_stop_btn.setObjectName("posterStop")
        self.poster_stop_btn.setIcon(icons.icon("square", t.TEXT, 12))
        self.poster_stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.poster_stop_btn.clicked.connect(self.stop_posters.emit)
        pplay.addWidget(pp_icon)
        pplay.addWidget(self.poster_progress_lbl)
        pplay.addWidget(self.poster_progress_bar, 1)
        pplay.addWidget(self.poster_stop_btn)
        self.poster_progress.hide()
        lay.addWidget(self.poster_progress)

        # ---- Opt-in poster suggestion banner (Cards grid view only)
        self.poster_banner = PosterBanner(self)
        self.poster_banner.fetch_clicked.connect(lambda: self.poster_mode_changed.emit("fetch"))
        self.poster_banner.titles_only_clicked.connect(lambda: self.poster_mode_changed.emit("none"))
        self.poster_banner.hide()
        lay.addWidget(self.poster_banner)

        # ---- Stacked body: 0 = empty, 1 = cards grid, 2 = show detail, 3 = tree
        self.body = QStackedWidget()

        empty = QWidget()
        el = QVBoxLayout(empty)
        el.addStretch(2)
        intro = (
            "Point Subloc at the folders where you keep movies, series or anime. It finds every video inside "
            "them, in all subfolders, and shows which ones still need subtitles."
        )
        hero, about = label("Add your video folders", "hero"), label(intro, "muted")
        hero.setAlignment(Qt.AlignmentFlag.AlignCenter)
        about.setAlignment(Qt.AlignmentFlag.AlignCenter)
        about.setWordWrap(True)
        about.setFixedWidth(560)
        el.addWidget(hero)
        centred = QHBoxLayout()  # centred with stretches: an aligned layout item would ignore the wrapped height
        centred.addStretch()
        centred.addWidget(about)
        centred.addStretch()
        el.addLayout(centred)
        el.addSpacing(10)
        first = QPushButton("Add folder…")
        first.setObjectName("primary")
        first.setIcon(icons.icon("folder-plus", t.ACCENT_INK))
        first.clicked.connect(self.choose_folder)
        el.addWidget(first, 0, Qt.AlignmentFlag.AlignHCenter)
        el.addStretch(3)
        self.body.addWidget(empty)  # index 0

        # Cards view (index 1)
        self.cards_view = QListView()
        self.cards_view.setObjectName("libraryCards")
        self.cards_view.setModel(self.cards_model)
        self.cards_view.setItemDelegate(PosterCardDelegate(self.cards_model, self.cards_view))
        self.cards_view.setViewMode(QListView.ViewMode.IconMode)
        self.cards_view.setResizeMode(QListView.ResizeMode.Adjust)
        self.cards_view.setMovement(QListView.Movement.Static)
        self.cards_view.setWrapping(True)
        self.cards_view.setUniformItemSizes(True)
        self.cards_view.setSpacing(4)
        self.cards_view.setMouseTracking(True)
        self.cards_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.cards_view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.cards_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.cards_view.customContextMenuRequested.connect(self._cards_menu)
        self.cards_view.clicked.connect(self._card_clicked)
        self.cards_view.doubleClicked.connect(self._card_double_clicked)
        self.cards_view.selectionModel().selectionChanged.connect(lambda *_: self._selected())
        self.body.addWidget(self.cards_view)  # index 1

        # Show detail view (index 2)
        self.detail_view = ShowDetailView(self.poster_cache, self)
        self.detail_view.back.connect(self.close_detail)
        self.detail_view.open_video.connect(self.open_video.emit)
        self.detail_view.translate_videos.connect(self.translate.emit)
        self.detail_view.translate_existing.connect(self.translate_existing.emit)
        self.detail_view.reveal.connect(self.reveal.emit)
        self.detail_view.refresh_folder.connect(self.refresh.emit)
        self.detail_view.selection_changed.connect(self._selected)
        self.body.addWidget(self.detail_view)  # index 2

        # Tree view (index 3)
        self.tree = QTreeWidget()
        self.tree.setObjectName("library")
        self.tree.setColumnCount(4)
        self.tree.setHeaderLabels([tr("Name"), tr("Subtitles"), tr("Length"), tr("Size")])
        h = self.tree.header()
        h.setStretchLastSection(False)
        h.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):
            h.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setUniformRowHeights(True)
        self.tree.setIndentation(20)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.tree.itemDoubleClicked.connect(self._double_clicked)
        self.tree.itemSelectionChanged.connect(self._selected)
        self.body.addWidget(self.tree)  # index 3

        lay.addWidget(self.body, 1)

        # ---- Bottom selection & action bar
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.selection = label("", "muted")
        bar.addWidget(self.selection, 1)
        self.open_btn = QPushButton("Open")
        self.open_btn.setIcon(icons.icon("square-play", t.TEXT))
        self.open_btn.clicked.connect(self._open_selected)
        self.translate_all_btn = QPushButton("")
        self.translate_all_btn.clicked.connect(self._translate_all_selected)
        self.translate_btn = QPushButton("")
        self.translate_btn.setObjectName("primary")
        self.translate_btn.setIcon(icons.icon("captions", t.ACCENT_INK))
        self.translate_btn.clicked.connect(self._translate_selected)
        bar.addWidget(self.open_btn)
        bar.addWidget(self.translate_all_btn)
        bar.addWidget(self.translate_btn)
        lay.addLayout(bar)
        self.set_library(self.lib, self.target)

    # ---------- view / poster mode state

    def set_view_mode(self, mode: str) -> None:
        self.view_mode = mode if mode in ("cards", "tree") else "cards"
        self.view_toggle.select(self.view_mode)
        if self.view_mode == "tree":
            self._active_show_id = None
        self._sync_stack()
        self._selected()

    def _on_view_toggled(self, mode: str) -> None:
        self.set_view_mode(mode)
        self.view_changed.emit(self.view_mode)

    def set_poster_mode(self, mode: str) -> None:
        self.poster_mode = mode if mode in ("ask", "fetch", "none") else "ask"
        self.cards_model.poster_mode = self.poster_mode
        self.cards_view.viewport().update()
        if self.in_detail() and self.detail_view.entry is not None:
            self.detail_view.poster_mode = self.poster_mode
            self.detail_view.refresh_poster()
        self.refresh_poster_banner()

    def update_poster(self, entry_id: str, path: str) -> None:
        self.cards_model.set_poster_path(entry_id, path)
        if self.detail_view.entry is not None and self.detail_view.entry.id == entry_id:
            self.detail_view.extra_posters = self.cards_model.extra_posters
            self.detail_view.refresh_poster()
        self.refresh_poster_banner()

    def in_detail(self) -> bool:
        return self._active_show_id is not None and self.body.currentWidget() is self.detail_view

    def open_show(self, entry: LibraryEntry) -> None:
        self._active_show_id = entry.id
        self.detail_view.set_show(
            entry,
            self.target,
            self.poster_mode,
            self.cards_model.extra_posters,
            preserve_season=False,
        )
        self.detail_view.set_filter(self.search.text(), self.missing_only)
        self._sync_stack()
        self._selected()

    def close_detail(self) -> None:
        self._active_show_id = None
        self._sync_stack()
        self._selected()

    def _has_missing_posters(self) -> bool:
        for e in self._entries:
            if e.local_poster and os.path.isfile(e.local_poster):
                continue
            if self.cards_model.extra_posters.get(e.id) and os.path.isfile(self.cards_model.extra_posters[e.id]):
                continue
            if posters.cached_poster(e.title, e.kind) is not None:
                continue
            return True
        return False

    def refresh_poster_banner(self) -> None:
        in_cards_grid = bool(self.lib.roots) and self.view_mode == "cards" and self._active_show_id is None
        show_banner = in_cards_grid and self.poster_mode == "ask" and self._has_missing_posters()
        self.poster_banner.setVisible(show_banner)

    def _sync_stack(self) -> None:
        has_roots = bool(self.lib.roots)
        for w in (self.search, self.filter, self.view_toggle, self.watch_box, self.refresh_btn, self.add_btn):
            w.setVisible(has_roots)
        self.posters_btn.setVisible(has_roots and self.view_mode == "cards")
        if not has_roots:
            self._active_show_id = None
            self.body.setCurrentIndex(0)
        elif self.view_mode == "tree":
            self.body.setCurrentWidget(self.tree)
        elif self._active_show_id is not None:
            self.body.setCurrentWidget(self.detail_view)
        else:
            self.body.setCurrentWidget(self.cards_view)
        self.refresh_poster_banner()

    # ---------- data

    def set_library(self, lib: Library, target: str) -> None:
        self.lib, self.target = lib, target
        self.watch_box.blockSignals(True)
        self.watch_box.setChecked(lib.watch)
        self.watch_box.blockSignals(False)
        self._entries = group_library(lib, target)
        self._rebuild_tree()
        self._rebuild_cards()
        if self._active_show_id is not None:
            cur_show = next((e for e in self._entries if e.id == self._active_show_id), None)
            if cur_show is not None:
                self.detail_view.set_show(
                    cur_show,
                    self.target,
                    self.poster_mode,
                    self.cards_model.extra_posters,
                    preserve_season=True,
                )
                self.detail_view.set_filter(self.search.text(), self.missing_only)
            else:
                self._active_show_id = None
        self._sync_stack()
        done = sum(v.status(target) == "done" for v in lib.videos)
        self.summary.setText(tr("{n} videos · {d} done", n=len(lib.videos), d=done) if lib.roots else "")
        self._selected()

    def set_progress(self, text: str) -> None:
        self.progress.setText(text)
        self.progress.setVisible(bool(text))
        self.refresh_btn.setEnabled(not text)

    def set_poster_progress(self, done: int, total: int, found: int) -> None:
        if total <= 0:
            self.poster_progress.hide()
            self.posters_btn.setEnabled(True)
            self.poster_stop_btn.setEnabled(True)
            self.poster_stop_btn.setText(tr("Stop"))
            return
        self.poster_progress_bar.setRange(0, total)
        self.poster_progress_bar.setValue(max(0, min(done, total)))
        self.poster_progress_lbl.setText(
            tr("Fetching posters… {done} of {total} ({found} found)", done=done, total=total, found=found)
        )
        self.poster_progress.show()
        self.posters_btn.setEnabled(False)

    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Choose a library folder"))
        if folder:
            self.add_folder.emit(folder)

    def _filtered_entries(self) -> list[LibraryEntry]:
        text = self.search.text().strip().lower()
        out: list[LibraryEntry] = []
        for e in self._entries:
            if self.missing_only and e.missing_count(self.target) == 0:
                continue
            if text:
                clean = posters.clean_media_title(e.title).lower()
                hay = f"{clean} {e.title.lower()}"
                if text not in hay and not any(text in v.name.lower() for v in e.videos):
                    continue
            out.append(e)
        return out

    def _rebuild_cards(self) -> None:
        sel = self._selected_card_entry()
        selected_id = sel.id if sel is not None else None
        filtered = self._filtered_entries()
        self.cards_model.set_entries(filtered, self.target, self.poster_mode)
        if selected_id is not None:
            for row, e in enumerate(filtered):
                if e.id == selected_id:
                    idx = self.cards_model.index(row, 0)
                    self.cards_view.selectionModel().setCurrentIndex(
                        idx, QItemSelectionModel.SelectionFlag.ClearAndSelect
                    )
                    break

    def _rebuild_tree(self) -> None:
        tree = self.tree
        expanded = set()
        selected = ""
        if self.built:
            for it in self._all_items():
                if it.isExpanded():
                    expanded.add(key(it.data(0, ROLE)[1]))
            cur = tree.currentItem()
            selected = key(cur.data(0, ROLE)[1]) if cur else ""
        scroll = tree.verticalScrollBar().value()
        tree.clear()
        self.scope = {}

        roots = sorted(self.lib.roots, key=natural)
        nodes = {key(r): _Node(r) for r in roots}
        for v in self.lib.videos:
            k = key(v.path)
            root = next((r for r in roots if k.startswith(key(r).rstrip(os.sep) + os.sep)), None)
            if root is None:
                continue
            node = nodes[key(root)]
            here = root
            for part in Path(os.path.relpath(v.path, root)).parts[:-1]:
                here = os.path.join(here, part)
                node = node.folders.setdefault(part, _Node(here))
            node.videos.append(v)

        bold = QFont(tree.font())
        bold.setWeight(QFont.Weight.DemiBold)

        def make(node: _Node, name: str) -> tuple[QTreeWidgetItem, list[Video]]:
            item = QTreeWidgetItem([name, "", "", ""])
            item.setData(0, ROLE, ("folder", node.path))
            item.setToolTip(0, node.path)
            item.setFont(0, bold)
            under: list[Video] = []
            children = []
            for sub in sorted(node.folders, key=natural):
                child, vids = make(node.folders[sub], sub)
                children.append(child)
                under += vids
            for v in sorted(node.videos, key=lambda v: natural(v.name)):
                children.append(self._video_item(v))
                under.append(v)
            item.addChildren(children)
            done = sum(v.status(self.target) == "done" for v in under)
            item.setText(1, tr("{d} of {n} done", d=done, n=len(under)) if under else tr("No videos found"))
            item.setForeground(1, QColor(t.OK if under and done == len(under) else t.MUTED))
            length = sum(v.duration for v in under)
            item.setText(2, fmt_time(length) if length else "")
            item.setText(3, fmt_size(sum(v.size for v in under)) if under else "")
            for c in (2, 3):
                item.setForeground(c, QColor(t.FAINT))
            self.scope[key(node.path)] = under
            return item, under

        for r in roots:
            item, _ = make(nodes[key(r)], r)
            tree.addTopLevelItem(item)
            item.setExpanded(not self.built or key(r) in expanded)
        if self.built:
            for it in self._all_items():
                k = key(it.data(0, ROLE)[1])
                if k in expanded:
                    it.setExpanded(True)
                if k == selected:
                    tree.setCurrentItem(it)
        self.built = True
        self._apply_tree_filter()
        tree.verticalScrollBar().setValue(scroll)

    def _video_item(self, v: Video) -> QTreeWidgetItem:
        status = v.status(self.target)
        text, color = STATUS[status]
        if status == "partial":
            text = tr(text, p=round(v.progress * 100))
        elif status == "other":
            lang = v.other_language(self.target)
            text = tr("Has {lang} subtitles", lang=tr(LANGS[lang])) if lang in LANGS else tr("Has subtitles")
        else:
            text = tr(text)
        item = QTreeWidgetItem([v.name, text, fmt_time(v.duration) if v.duration else "", fmt_size(v.size)])
        item.setData(0, ROLE, ("video", v.path))
        item.setToolTip(0, v.path)
        item.setForeground(1, QColor(color))
        for c in (2, 3):
            item.setForeground(c, QColor(t.FAINT))
        return item

    def _roots(self) -> list[QTreeWidgetItem]:
        items = (self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount()))
        return [it for it in items if it is not None]

    def _all_items(self) -> list[QTreeWidgetItem]:
        out: list[QTreeWidgetItem] = []
        stack = self._roots()
        while stack:
            it = stack.pop()
            out.append(it)
            stack += [c for c in (it.child(i) for i in range(it.childCount())) if c is not None]
        return out

    # ---------- filter

    def _set_filter(self, mode: str) -> None:
        self.missing_only = mode == "missing"
        self._apply_filter()

    def _apply_filter(self, *_) -> None:
        self._apply_tree_filter()
        self._rebuild_cards()
        if self.detail_view.entry is not None:
            self.detail_view.set_filter(self.search.text(), self.missing_only)
        self._selected()

    def _apply_tree_filter(self) -> None:
        text = self.search.text().strip().lower()
        statuses = {key(v.path): v.status(self.target) for v in self.lib.videos} if self.missing_only else {}

        def show(item: QTreeWidgetItem, name_ok: bool) -> bool:
            kind, path = item.data(0, ROLE)
            name_ok = name_ok or not text or text in item.text(0).lower()
            if kind == "video":
                ok = name_ok and (not self.missing_only or statuses.get(key(path)) != "done")
            else:
                ok = False
                for child in (item.child(i) for i in range(item.childCount())):
                    if child is not None:
                        ok = show(child, name_ok) or ok
                if text and ok:
                    item.setExpanded(True)
            item.setHidden(not ok and (bool(text) or self.missing_only))
            return ok

        for root in self._roots():
            show(root, False)

    # ---------- cards interaction

    def _selected_card_entry(self) -> LibraryEntry | None:
        sel = self.cards_view.selectionModel()
        if sel is None:
            return None
        indexes = sel.selectedIndexes()
        if not indexes:
            return None
        return indexes[0].data(ROLE_ENTRY)

    def _card_clicked(self, index: QModelIndex) -> None:
        entry: LibraryEntry | None = index.data(ROLE_ENTRY)
        if entry is None:
            return
        if entry.kind == "series":
            self.open_show(entry)
        else:
            self._selected()

    def _card_double_clicked(self, index: QModelIndex) -> None:
        entry: LibraryEntry | None = index.data(ROLE_ENTRY)
        if entry is None:
            return
        if entry.kind == "movie" and entry.videos:
            self.open_video.emit(entry.videos[0].path)
        elif entry.kind == "series":
            self.open_show(entry)

    def _cards_menu(self, pos: QPoint) -> None:
        idx = self.cards_view.indexAt(pos)
        if not idx.isValid():
            return
        entry: LibraryEntry | None = idx.data(ROLE_ENTRY)
        if entry is None:
            return
        menu = QMenu(self)
        if entry.kind == "series":
            menu.addAction(tr("Open show"), lambda: self.open_show(entry))
            missing = [v for v in entry.videos if v.status(self.target) != "done"]
            if missing:
                menu.addAction(
                    tr("Translate {n} untranslated", n=len(missing)),
                    lambda: self.translate.emit([v.path for v in missing]),
                )
                if len(missing) < len(entry.videos):
                    menu.addAction(
                        tr("Translate all ({n})…", n=len(entry.videos)),
                        lambda: self.translate_existing.emit([v.path for v in entry.videos]),
                    )
            elif entry.videos:
                menu.addAction(
                    tr("Additional translation…"),
                    lambda: self.translate_existing.emit([v.path for v in entry.videos]),
                )
            menu.addAction(tr("Show in folder"), lambda: self.reveal.emit(entry.folder))
            menu.addSeparator()
            menu.addAction(tr("Refresh this folder"), lambda: self.refresh.emit(entry.folder))
            if any(key(r) == key(entry.folder) for r in self.lib.roots):
                menu.addAction(tr("Remove from library"), lambda: self.remove_root.emit(entry.folder))
        elif entry.videos:
            v = entry.videos[0]
            menu.addAction(tr("Open"), lambda: self.open_video.emit(v.path))
            if v.status(self.target) == "done":
                menu.addAction(tr("Additional translation…"), lambda: self.translate_existing.emit([v.path]))
            else:
                menu.addAction(tr("Translate"), lambda: self.translate.emit([v.path]))
            menu.addAction(tr("Show in folder"), lambda: self.reveal.emit(v.path))
            menu.addSeparator()
            menu.addAction(tr("Refresh this folder"), lambda: self.refresh.emit(entry.folder))
            same_root = sum(1 for other in self._entries if key(other.folder) == key(entry.folder))
            if same_root == 1 and any(key(r) == key(entry.folder) for r in self.lib.roots):
                menu.addAction(tr("Remove from library"), lambda: self.remove_root.emit(entry.folder))
        menu.exec(self.cards_view.viewport().mapToGlobal(pos))

    # ---------- selection and actions (unified across Cards, Show Detail, and Tree)

    def _current(self) -> tuple[str, str] | None:
        it = self.tree.currentItem()
        return it.data(0, ROLE) if it and it.isSelected() else None

    def _videos_of(self, cur: tuple[str, str] | None) -> list[Video]:
        if cur is None:
            return self.lib.videos
        kind, path = cur
        if kind == "video":
            v = self.lib.index().get(key(path))
            return [v] if v else []
        return self.scope.get(key(path), [])

    def _missing_in(self, videos: list[Video]) -> list[Video]:
        return [v for v in videos if v.status(self.target) != "done"]

    def _active_selection_context(self) -> tuple[str, list[Video], Video | None]:
        """Return (label_where, scoped_videos, single_video_or_none) for the active view."""
        if not self.lib.roots:
            return "", [], None
        if self.view_mode == "tree":
            cur = self._current()
            videos = self._videos_of(cur)
            if cur is None:
                return tr("Everything"), videos, None
            if cur[0] == "video":
                v = videos[0] if videos else None
                return (v.name if v else os.path.basename(cur[1])), videos, v
            return (os.path.basename(cur[1].rstrip("\\/")) or cur[1]), videos, None
        if self.in_detail():
            sel_ep = self.detail_view.selected_video()
            if sel_ep is not None:
                return sel_ep.name, [sel_ep], sel_ep
            where, vids = self.detail_view.active_scope()
            return where, vids, None
        # Cards grid
        entry = self._selected_card_entry()
        if entry is not None:
            title = posters.clean_media_title(entry.title)
            if entry.kind == "movie" and entry.videos:
                return title, entry.videos, entry.videos[0]
            return title, entry.videos, None
        return tr("Everything"), self.lib.videos, None

    def _selected(self) -> None:
        where, videos, single = self._active_selection_context()
        missing = self._missing_in(videos)
        done = len(videos) - len(missing)
        where_iso = f"\u2068{where}\u2069" if where else ""
        self.selection.setText(
            tr("{where} · {d} of {n} done", where=where_iso, d=done, n=len(videos)) if videos else ""
        )
        self.open_btn.setVisible(single is not None)

        if not videos or (self.in_detail() and single is None):
            self.translate_btn.hide()
            self.translate_all_btn.hide()
            return

        self.translate_btn.show()
        self.translate_btn.setEnabled(True)  # NEVER disabled for already-translated videos
        if single is not None:
            if missing:
                self.translate_btn.setText(tr("Translate"))
            else:
                self.translate_btn.setText(tr("Additional translation…"))
            self.translate_all_btn.hide()
        elif missing:
            self.translate_btn.setText(tr("Translate {n} untranslated", n=len(missing)))
            if done > 0:
                self.translate_all_btn.setText(tr("Translate all ({n})…", n=len(videos)))
                self.translate_all_btn.setEnabled(True)
                self.translate_all_btn.show()
            else:
                self.translate_all_btn.hide()
        else:
            self.translate_btn.setText(tr("Additional translation…"))
            self.translate_all_btn.hide()

    def _open_selected(self) -> None:
        _, _, single = self._active_selection_context()
        if single is not None:
            self.open_video.emit(single.path)

    def _translate_selected(self) -> None:
        _, videos, _ = self._active_selection_context()
        if not videos:
            return
        missing = self._missing_in(videos)
        if missing:
            self.translate.emit([v.path for v in missing])
        else:
            self.translate_existing.emit([v.path for v in videos])

    def _translate_all_selected(self) -> None:
        _, videos, _ = self._active_selection_context()
        if videos:
            self.translate_existing.emit([v.path for v in videos])

    def _double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        kind, path = item.data(0, ROLE)
        if kind == "video":
            self.open_video.emit(path)

    def _menu(self, pos: QPoint) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return
        kind, path = item.data(0, ROLE)
        menu = QMenu(self)
        if kind == "video":
            menu.addAction(tr("Open"), lambda: self.open_video.emit(path))
        videos = self._videos_of((kind, path))
        missing = self._missing_in(videos)
        if kind == "video":
            if missing:
                menu.addAction(tr("Translate"), lambda: self.translate.emit([path]))
            elif videos:
                menu.addAction(tr("Additional translation…"), lambda: self.translate_existing.emit([path]))
        else:
            if missing:
                menu.addAction(
                    tr("Translate {n} untranslated", n=len(missing)),
                    lambda: self.translate.emit([v.path for v in missing]),
                )
                if len(missing) < len(videos):
                    menu.addAction(
                        tr("Translate all ({n})…", n=len(videos)),
                        lambda: self.translate_existing.emit([v.path for v in videos]),
                    )
            elif videos:
                menu.addAction(
                    tr("Additional translation…"),
                    lambda: self.translate_existing.emit([v.path for v in videos]),
                )
        menu.addAction(tr("Show in folder"), lambda: self.reveal.emit(path))
        if kind == "folder":
            menu.addSeparator()
            menu.addAction(tr("Refresh this folder"), lambda: self.refresh.emit(path))
            if any(key(r) == key(path) for r in self.lib.roots):
                menu.addAction(tr("Remove from library"), lambda: self.remove_root.emit(path))
        menu.exec(self.tree.viewport().mapToGlobal(pos))
