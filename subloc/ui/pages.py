"""The four screens: Home (new project + recent ones), Job (ready → working → done/review), Queue, Settings."""

from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any, ClassVar

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from ..batch import VIDEO_EXT
from ..langs import LANGS
from ..recent import Recent, thumb_path
from ..recent import key as recent_key
from ..service import version
from . import icons
from . import theme as t
from .i18n import UI_LANGS, rtl, tr
from .lines import LinesModel, LinesView
from .player import Player
from .player import available as player_available
from .widgets import (
    Arrow,
    Banner,
    BrandMark,
    DropStrip,
    FramePreview,
    IconText,
    RouteBar,
    RouteField,
    StageStrip,
    Timeline,
    fmt_time,
    label,
)


def ui_lang() -> str:
    from . import i18n

    return i18n.LANG


SOURCE_LANGS = ["ko", "ja", "en", "ru", "tr", "zh", "es", "fr", "de", "it", "pt", "hi", "th", "vi", "id", "tl", "ar"]
TARGET_LANGS = [(c, LANGS[c]) for c in SOURCE_LANGS]  # subtitles in any language that can be spoken
SPEECH = [
    ("tinyasr", "Fast (TinyASR)"),
    ("large-v3", "Best (Whisper)"),
    ("medium", "Balanced (Whisper)"),
    ("small", "Light (Whisper)"),
]


def page() -> QWidget:
    w = QWidget()
    w.setObjectName("page")
    return w


class FitCombo(QComboBox):
    """QComboBox whose popup widens to fit its longest item without eliding."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.view().setTextElideMode(Qt.TextElideMode.ElideNone)

    def showPopup(self) -> None:
        fm = self.view().fontMetrics()
        widest = max((fm.horizontalAdvance(self.itemText(i)) for i in range(self.count())), default=0) + 44
        self.view().setMinimumWidth(max(self.width(), widest))
        super().showPopup()


def combo(items: Sequence[tuple[Any, str]]) -> QComboBox:
    c = FitCombo()
    c.setCursor(Qt.CursorShape.PointingHandCursor)
    for data, text in items:
        c.addItem(text, data)
    return c


def select_data(c: QComboBox, data) -> None:
    i = c.findData(data)
    if i < 0 and isinstance(data, str) and data.isdigit():
        i = c.findData(int(data))
    if i >= 0:
        c.setCurrentIndex(i)


# ---------------------------------------------------------------- Home


class HomePage(QWidget):
    """New project on top (drop or choose), the videos opened before underneath."""

    files = Signal(list)  # list[Path]
    open_recent = Signal(str)
    reveal_recent = Signal(str)
    remove_recent = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        self.setAcceptDrops(True)
        self.thumbs: dict[str, QPixmap | None] = {}
        self.live: tuple[str, float] | None = None  # (video key, translated share) of the running job

        outer = QHBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 16)
        holder = QWidget()
        holder.setMaximumWidth(1040)
        col = QVBoxLayout(holder)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(12)
        outer.addStretch(1)
        outer.addWidget(holder, 30)
        outer.addStretch(1)

        col.addWidget(label("New project", "title"))
        self.drop = DropStrip()
        self.drop.clicked.connect(self.choose_videos)
        self.drop.video_btn.clicked.connect(self.choose_videos)
        self.drop.folder_btn.clicked.connect(self.choose_folder)
        col.addWidget(self.drop)

        self.src = combo([(None, "Detect automatically"), ("mixed", "Mixed (changes during video)")]
                         + [(c, LANGS[c]) for c in SOURCE_LANGS])  # fmt: skip
        self.tgt = combo(TARGET_LANGS)
        self.speech = combo(SPEECH)
        self.model = combo([(None, "Use the model loaded in LM Studio")])
        spoken = RouteField("Spoken language", self.src)
        self.route = RouteBar(
            [spoken, Arrow(), RouteField("Subtitles in", self.tgt), RouteField("Speech", self.speech),
             RouteField("Translator", self.model)], [3, 0, 3, 3, 5])  # fmt: skip
        col.addWidget(self.route)

        col.addSpacing(14)
        head = QHBoxLayout()
        head.addWidget(label("Recent projects", "title"))
        head.addSpacing(8)
        self.count = label("", "muted")
        head.addWidget(self.count)
        head.addStretch()
        col.addLayout(head)
        self.list = QListWidget()
        self.list.setStyleSheet(
            f"QListWidget {{ background: {t.SURFACE}; border: 1px solid {t.LINE}; border-radius: 12px; padding: 6px; }}"
        )
        self.list.setItemDelegate(RecentDelegate(self))
        self.list.setMouseTracking(True)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # rows elide to fit
        self.list.setCursor(Qt.CursorShape.PointingHandCursor)
        self.list.itemClicked.connect(lambda it: self.open_recent.emit(it.data(Qt.ItemDataRole.UserRole).video))
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        col.addWidget(self.list, 1)
        self.empty = label("Videos you open are listed here, so you can come back to them any time.", "faint")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setMinimumHeight(120)
        col.addWidget(self.empty, 1)

        trust = QHBoxLayout()
        trust.setSpacing(22)
        trust.addStretch()
        for icon_name, text in (("lock", "Runs on this PC — nothing is uploaded"),
                                ("captions", "Subtitles are saved next to your video"),
                                ("refresh-cw", "Stop anytime — it picks up where it left off")):  # fmt: skip
            trust.addWidget(IconText(icon_name, text, t.FAINT, "faint"))
        trust.addStretch()
        col.addLayout(trust)
        self.set_recent([])

    # ---------- choosing / dropping

    def choose_videos(self) -> None:
        exts = " ".join(f"*{x}" for x in sorted(VIDEO_EXT))
        paths, _ = QFileDialog.getOpenFileNames(self, tr("Choose videos"), "", f"Videos ({exts});;All files (*)")
        if paths:
            self.files.emit([Path(x) for x in paths])

    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Choose a folder"))
        if folder:
            self.files.emit([Path(folder)])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.drop.set_hover(True)

    def dragLeaveEvent(self, e):
        self.drop.set_hover(False)

    def dropEvent(self, e):
        self.drop.set_hover(False)
        paths = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.files.emit(paths)

    # ---------- recent projects

    def set_recent(self, items: list[Recent]) -> None:
        self.list.clear()
        for r in items:
            it = QListWidgetItem()
            it.setData(Qt.ItemDataRole.UserRole, r)
            it.setToolTip(r.video)
            self.list.addItem(it)
        self.list.setVisible(bool(items))
        self.empty.setVisible(not items)
        self.count.setText(tr("{n} videos", n=len(items)) if items else "")

    def thumb(self, video: str) -> QPixmap | None:
        k = recent_key(video)
        if k not in self.thumbs:
            path = thumb_path(video)
            self.thumbs[k] = QPixmap(str(path)) if path.exists() else None
        return self.thumbs[k]

    def thumb_ready(self, video: str) -> None:
        self.thumbs.pop(recent_key(video), None)
        self.list.viewport().update()

    def set_live(self, video: str | None, share: float = 0.0) -> None:
        """Show the running job's progress on its row (video None = nothing running)."""
        self.live = (recent_key(video), share) if video else None
        self.list.viewport().update()

    def _menu(self, pos: QPoint) -> None:
        it = self.list.itemAt(pos)
        if it is None:
            return
        r: Recent = it.data(Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        menu.addAction(tr("Open"), lambda: self.open_recent.emit(r.video))
        menu.addAction(tr("Show in folder"), lambda: self.reveal_recent.emit(r.video)).setEnabled(r.path.exists())
        menu.addSeparator()
        menu.addAction(tr("Remove from list"), lambda: self.remove_recent.emit(r.video))
        menu.exec(self.list.viewport().mapToGlobal(pos))

    def set_models(self, models: list[tuple[str, str]], loaded: str | None, saved: str | None) -> None:
        self.model.blockSignals(True)
        self.model.clear()
        self.model.addItem(
            tr("Loaded in LM Studio · {model}", model=loaded) if loaded else tr("Use the model loaded in LM Studio"),
            None,
        )
        for mid, text in models:
            self.model.addItem(text, mid)
        select_data(self.model, saved)
        self.model.blockSignals(False)


def _when(ts: float) -> str:
    if not ts:
        return ""
    d = datetime.fromtimestamp(ts)
    days = (date.today() - d.date()).days
    if days == 0:
        return tr("Today {t}", t=d.strftime("%H:%M"))
    if days == 1:
        return tr("Yesterday {t}", t=d.strftime("%H:%M"))
    return "\u2066" + d.strftime("%Y-%m-%d") + "\u2069"  # isolated: Arabic next to it would flip the parts


def folder_label(video: Path) -> str:
    """The folder line under a recent project's name (tools/make_screenshots.py swaps in demo folders)."""
    return str(video.parent)


def _text_dir(text: str) -> Qt.LayoutDirection:
    """File names keep their own direction: an English name stays left-to-right in the Arabic interface."""
    rtl_text = any("֐" <= ch <= "ࣿ" for ch in text)
    return Qt.LayoutDirection.RightToLeft if rtl_text else Qt.LayoutDirection.LeftToRight


class RecentDelegate(QStyledItemDelegate):
    """A recent project: thumbnail (with how much is translated along its bottom), name, folder, status, details."""

    STATUS: ClassVar[dict[str, tuple[str, str]]] = {
        "done": ("Done", t.OK),
        "partial": ("{p}% translated", t.ACCENT),
        "heard": ("Not translated yet", t.MUTED),
        "new": ("Not started", t.FAINT),
        "missing": ("File not found", t.ERR),
        "live": ("Working…", t.ACCENT),
    }

    def __init__(self, home: "HomePage"):
        super().__init__(home)
        self.home = home

    def sizeHint(self, option, index) -> QSize:
        return QSize(0, 84)  # full width comes from the list

    def paint(self, p: QPainter, option, index) -> None:
        item: Recent | None = index.data(Qt.ItemDataRole.UserRole)
        if item is None:
            return
        r = QRectF(option.rect.adjusted(6, 3, -6, -3))
        mirrored = option.widget is not None and option.widget.isRightToLeft()

        def m(rect: QRectF) -> QRectF:  # same place, measured from the other side in Arabic
            if not mirrored:
                return rect
            return QRectF(r.left() + r.right() - rect.right(), rect.top(), rect.width(), rect.height())

        left, right = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignRight
        lead, trail = (right, left) if mirrored else (left, right)
        absolute = Qt.AlignmentFlag.AlignAbsolute | Qt.AlignmentFlag.AlignVCenter

        status = item.status()
        share = item.progress
        live = self.home.live
        if live and live[0] == recent_key(item.video):
            status, share = "live", live[1]
        text, color = self.STATUS[status]
        text = tr(text, p=round(share * 100)) if status == "partial" else tr(text)

        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if option.state & QStyle.StateFlag.State_MouseOver:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.SURFACE_2))
            p.drawRoundedRect(r, 8, 8)
        faded = status == "missing"
        if faded:
            p.setOpacity(0.5)

        # thumbnail, cropped to 16:9
        thumb = m(QRectF(r.left() + 10, r.top() + (r.height() - 63) / 2, 112, 63))
        clip = QPainterPath()
        clip.addRoundedRect(thumb, 6, 6)
        p.save()
        p.setClipPath(clip)
        p.fillRect(thumb, QColor("#16191d"))
        pix = self.home.thumb(item.video)
        if pix and not pix.isNull():
            pw, ph = pix.width(), pix.height()
            aspect = thumb.width() / thumb.height()
            src = (QRectF((pw - ph * aspect) / 2, 0, ph * aspect, ph) if pw / ph > aspect
                   else QRectF(0, (ph - pw / aspect) / 2, pw, pw / aspect))  # fmt: skip
            p.drawPixmap(thumb, pix, src)
        else:  # two subtitle lines, like the app icon
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.SURFACE_3))
            c = thumb.center()
            p.drawRoundedRect(QRectF(c.x() - 26, c.y() + 6, 52, 5), 2.5, 2.5)
            p.drawRoundedRect(QRectF(c.x() - 16, c.y() + 15, 32, 5), 2.5, 2.5)
        if status in ("partial", "done", "live") and share > 0:
            bar = QRectF(thumb.left(), thumb.bottom() - 4, thumb.width(), 4)
            p.fillRect(bar, QColor(0, 0, 0, 150))
            fw = bar.width() * share  # fills from the reading side
            fill = QRectF(bar.right() - fw if mirrored else bar.left(), bar.top(), fw, bar.height())
            p.fillRect(fill, QColor(t.OK if status == "done" else t.ACCENT))
        p.restore()

        # status pill and details on the trailing side
        p.setFont(t.font(8.5, QFont.Weight.Medium))
        pw = p.fontMetrics().horizontalAdvance(text) + 18
        pill = m(QRectF(r.right() - 14 - pw, r.top() + 15, pw, 22))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(t.qcolor(color, 0.14))
        p.drawRoundedRect(pill, 11, 11)
        p.setPen(QColor(color))
        p.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)

        details = [tr(LANGS.get(item.target or "", item.target or ""))] if item.target and item.lines else []
        if item.duration:
            details.append(fmt_time(item.duration))
        details.append(_when(item.opened))
        side_w = 260.0
        p.setFont(t.font(9))
        p.setPen(QColor(t.MUTED))
        if mirrored:
            p.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        p.drawText(m(QRectF(r.right() - 14 - side_w, r.top() + 44, side_w, 20)), trail | absolute,
                   "  ·  ".join(d for d in details if d))  # fmt: skip

        # name and folder on the leading side
        x = r.left() + 10 + 112 + 16
        w = max(60.0, r.right() - 14 - side_w - 12 - x)
        name, folder = item.path.name, folder_label(item.path)
        p.setFont(t.font(10.5, QFont.Weight.Medium))
        p.setPen(QColor(t.TEXT))
        p.setLayoutDirection(_text_dir(name))
        p.drawText(m(QRectF(x, r.top() + 15, w, 22)), lead | absolute,
                   p.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, int(w)))  # fmt: skip
        p.setFont(t.font(9))
        p.setPen(QColor(t.FAINT))
        p.setLayoutDirection(_text_dir(folder))
        p.drawText(m(QRectF(x, r.top() + 42, w, 20)), lead | absolute,
                   p.fontMetrics().elidedText(folder, Qt.TextElideMode.ElideMiddle, int(w)))  # fmt: skip
        p.setOpacity(1.0)
        p.setPen(QColor("#1f2226"))
        p.drawLine(QPointF(r.left() + 8, r.bottom()), QPointF(r.right() - 8, r.bottom()))
        p.restore()


# ---------------------------------------------------------------- Job


class SegControl(QFrame):
    changed = Signal(str)

    def __init__(self, items: list[tuple[str, str]]):
        super().__init__()
        self.setObjectName("segGroup")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self.group = QButtonGroup(self)
        self.keys: dict[str, QPushButton] = {}
        for i, (key, text) in enumerate(items):
            b = QPushButton(text)
            self.keys[key] = b
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setChecked(i == 0)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.changed.emit(k))
            self.group.addButton(b)
            lay.addWidget(b)

    def set_text(self, key: str, text: str) -> None:
        self.keys[key].setText(text)

    def select(self, key: str) -> None:
        if key in self.keys:
            self.keys[key].setChecked(True)


class JobPage(QWidget):
    back = Signal()
    start = Signal()
    stop = Signal()
    play = Signal()  # play/pause inside the app
    open_external = Signal()  # open in the user's own player
    watch = Signal()  # watch while it works
    show_files = Signal()
    edit_style = Signal()
    export = Signal(str)  # "ass" | "srt_as" | "burn"
    redo = Signal(str)  # "retranslate" | "retranscribe:<model>" | "ready"
    shift_timing = Signal()
    seek = Signal(float)
    name_clicked = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- left column
        left_w = QWidget()
        left = QVBoxLayout(left_w)
        left.setContentsMargins(20, 18, 20, 18)
        left.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.back_btn = QPushButton()
        self.back_btn.setObjectName("ghost")
        self.back_btn.setIcon(QIcon(str(t.FONTS_DIR.parent / ("chevron-right.svg" if rtl() else "chevron-left.svg"))))
        self.back_btn.setIconSize(QSize(16, 16))
        self.back_btn.setFixedSize(30, 30)
        self.back_btn.setToolTip("Back to Home")
        self.back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_btn.clicked.connect(self.back.emit)
        head.addWidget(self.back_btn)
        self.title = label("", "title")
        self.title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.meta = label("", "mono")
        head.addWidget(self.title, 1)
        head.addWidget(self.meta)
        left.addLayout(head)
        # The screen: a still frame (before/while working) or the built-in player.
        self.preview = FramePreview()
        self.player = Player()
        self.display = QStackedWidget()
        self.display.addWidget(self.preview)
        self.display.addWidget(self.player)
        left.addWidget(self.display, 1)

        # per-file choices (ready state only)
        self.choices = QFrame()
        self.choices.setObjectName("card")
        grid = QGridLayout(self.choices)
        grid.setContentsMargins(14, 10, 14, 10)
        grid.setHorizontalSpacing(14)
        self.source = QComboBox()
        self.source.setObjectName("boxed")
        self.audio = QComboBox()
        self.audio.setObjectName("boxed")
        self.source_lbl = label("Make subtitles from", "fieldLabel")
        self.audio_lbl = label("Audio track", "fieldLabel")
        grid.addWidget(self.source_lbl, 0, 0)
        grid.addWidget(self.source, 1, 0)
        grid.addWidget(self.audio_lbl, 0, 1)
        grid.addWidget(self.audio, 1, 1)
        self.choice_hint = label("", "faint")
        self.choice_hint.setWordWrap(True)
        grid.addWidget(self.choice_hint, 2, 0, 1, 2)
        left.addWidget(self.choices)

        # per-video optional context note (visible in ready state even with 1 audio / 0 subs)
        self.note_row = QFrame()
        self.note_row.setObjectName("card")
        note_lay = QHBoxLayout(self.note_row)
        note_lay.setContentsMargins(14, 8, 14, 8)
        note_lay.setSpacing(10)
        note_lay.addWidget(label("Context note (optional)", "fieldLabel"))
        self.video_note = QLineEdit()
        self.video_note.setPlaceholderText("Optional context note for this video (e.g. genre, tone, relationships)…")
        self.video_note.setClearButtonEnabled(True)
        note_lay.addWidget(self.video_note, 1)
        left.addWidget(self.note_row)

        self.stages = StageStrip()
        left.addWidget(self.stages)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.seek.emit)
        left.addWidget(self.timeline)
        self.banner = Banner()
        left.addWidget(self.banner)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("primary")
        self.start_btn.setMinimumWidth(130)
        self.start_btn.clicked.connect(self.start.emit)
        self.play_btn = QPushButton("Play with subtitles")
        self.play_btn.setIcon(icons.icon("play", t.ACCENT_INK))
        self.play_btn.setObjectName("primary")
        self.play_btn.setMinimumWidth(190)
        self.play_btn.clicked.connect(self.play.emit)
        self.watch_btn = QPushButton("Watch while it works")
        self.watch_btn.setIcon(icons.icon("monitor-play", t.TEXT))
        self.watch_btn.clicked.connect(self.watch.emit)
        self.external_btn = QPushButton("Open in my player")
        self.external_btn.setIcon(icons.icon("external-link"))
        self.external_btn.setObjectName("ghost")
        self.external_btn.clicked.connect(self.open_external.emit)
        self.style_btn = QPushButton("Subtitle style…")
        self.style_btn.setIcon(icons.icon("palette", t.TEXT))
        self.style_btn.clicked.connect(self.edit_style.emit)
        self.export_btn = QPushButton("Export")
        self.export_btn.setIcon(icons.icon("download", t.TEXT))
        menu = QMenu(self.export_btn)
        menu.addAction("Styled subtitles (.ass)", lambda: self.export.emit("ass"))
        menu.addAction("Save subtitles as…", lambda: self.export.emit("srt_as"))
        menu.addSeparator()
        menu.addAction("Video with subtitles burned in…", lambda: self.export.emit("burn"))
        self.export_btn.setMenu(menu)
        self.export_btn.setProperty("menu", True)
        self.redo_btn = QPushButton("Redo")
        self.redo_btn.setIcon(icons.icon("refresh-cw", t.TEXT))
        rmenu = QMenu(self.redo_btn)
        rmenu.addAction("Re-translate only", lambda: self.redo.emit("retranslate"))
        rmenu.addSeparator()
        rmenu.addAction("Listen & translate again · Fast (TinyASR)", lambda: self.redo.emit("retranscribe:tinyasr"))
        rmenu.addAction("Listen & translate again · Best (Whisper)", lambda: self.redo.emit("retranscribe:large-v3"))
        rmenu.addSeparator()
        rmenu.addAction("Choose tracks & start over", lambda: self.redo.emit("ready"))
        rmenu.addSeparator()
        rmenu.addAction("Shift subtitle timing…", self.shift_timing.emit)
        self.redo_btn.setMenu(rmenu)
        self.redo_btn.setProperty("menu", True)
        self.eta = label("", "muted")
        self.files_btn = QPushButton("Show files")
        self.files_btn.setIcon(icons.icon("folder-open"))
        self.files_btn.setObjectName("ghost")
        self.files_btn.clicked.connect(self.show_files.emit)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("ghost")
        self.stop_btn.setIcon(icons.icon("square"))
        self.stop_btn.clicked.connect(self.stop.emit)
        for w in (self.start_btn, self.play_btn, self.watch_btn, self.style_btn, self.export_btn, self.redo_btn):
            actions.addWidget(w)
        actions.addStretch()
        actions.addWidget(self.eta)
        actions.addWidget(self.external_btn)
        actions.addWidget(self.files_btn)
        actions.addWidget(self.stop_btn)
        left.addLayout(actions)
        root.addWidget(left_w, 135)

        sep = QFrame()
        sep.setFixedWidth(1)
        sep.setStyleSheet(f"background: {t.LINE};")
        root.addWidget(sep)

        # ---- right column: lines + names
        right_w = QWidget()
        right = QVBoxLayout(right_w)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        rhead = QHBoxLayout()
        rhead.setContentsMargins(18, 12, 14, 12)
        rhead.addWidget(label("Lines", "title"))
        self.count = label("", "muted")
        rhead.addSpacing(8)
        rhead.addWidget(self.count)
        rhead.addStretch()
        self.mode = SegControl([("both", "Both"), ("original", "Original"), ("translation", "Translation")])
        rhead.addWidget(self.mode)
        right.addLayout(rhead)
        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background: {t.LINE};")
        right.addWidget(line)
        self.filter_bar = QFrame()
        self.filter_bar.setStyleSheet(f"QFrame {{ background: {t.SURFACE}; border-bottom: 1px solid {t.LINE}; }}")
        fbar = QHBoxLayout(self.filter_bar)
        fbar.setContentsMargins(12, 8, 12, 8)
        fbar.setSpacing(8)
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search lines…")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.addAction(icons.icon("search", t.MUTED), QLineEdit.ActionPosition.LeadingPosition)
        self.search_box.textChanged.connect(self._apply_filter)
        self.untranslated_btn = QPushButton("Untranslated")
        self.untranslated_btn.setObjectName("chip")
        self.untranslated_btn.setCheckable(True)
        self.untranslated_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.untranslated_btn.setVisible(False)
        self.untranslated_btn.toggled.connect(self._apply_filter)
        fbar.addWidget(self.search_box, 1)
        fbar.addWidget(self.untranslated_btn)
        right.addWidget(self.filter_bar)
        self.lines = LinesModel()
        self.view = LinesView(self.lines)
        self.mode.changed.connect(self._set_mode)
        right.addWidget(self.view, 1)

        self.names = QFrame()
        self.names.setStyleSheet(f"QFrame#names {{ background: {t.SURFACE}; border-top: 1px solid {t.LINE}; }}")
        self.names.setObjectName("names")
        nl = QVBoxLayout(self.names)
        nl.setContentsMargins(18, 10, 18, 12)
        nh = QHBoxLayout()
        nh.addWidget(label("Names in this series", "title"))
        nh.addStretch()
        nh.addWidget(label("click one to change it everywhere", "faint"))
        nl.addLayout(nh)
        self.name_area = QScrollArea()
        self.name_area.setWidgetResizable(True)
        self.name_area.setFrameShape(QFrame.Shape.NoFrame)
        self.name_area.setMaximumHeight(84)
        self.name_area.setStyleSheet("QScrollArea { background: transparent; }")
        self.name_area.viewport().setAutoFillBackground(False)
        self.name_holder = QWidget()
        self.name_holder.setObjectName("nameHolder")
        self.name_holder.setStyleSheet("QWidget#nameHolder { background: transparent; }")
        self.name_flow = FlowLayout(self.name_holder)
        self.name_area.setWidget(self.name_holder)
        nl.addWidget(self.name_area)
        right.addWidget(self.names)
        root.addWidget(right_w, 100)

    def _set_mode(self, mode: str) -> None:
        self.lines.mode = mode
        self.view.doItemsLayout()
        self.view.viewport().update()

    def _apply_filter(self, *_args: object) -> None:
        self.lines.set_filter(self.search_box.text(), self.untranslated_btn.isChecked())
        self.update_filter_ui()

    def update_filter_ui(self) -> None:
        untranslated = self.lines.untranslated_count()
        self.untranslated_btn.setVisible(untranslated > 0 or self.untranslated_btn.isChecked())

    def reset_filter(self) -> None:
        self.search_box.blockSignals(True)
        self.untranslated_btn.blockSignals(True)
        self.search_box.clear()
        self.untranslated_btn.setChecked(False)
        self.search_box.blockSignals(False)
        self.untranslated_btn.blockSignals(False)
        self.lines.set_filter("", False)
        self.update_filter_ui()

    # ---------- states

    def set_state(self, state: str) -> None:
        """ready | working | done | failed"""
        ready, working, done = state == "ready", state == "working", state == "done"
        self.choices.setVisible(ready and (self.source.count() > 1 or self.audio.count() > 1))
        self.note_row.setVisible(ready)
        self.start_btn.setVisible(ready or state == "failed")
        self.start_btn.setText(tr("Start") if ready else tr("Try again"))
        self.stop_btn.setVisible(working)
        self.watch_btn.setVisible(working and player_available())
        self.external_btn.setVisible(done)
        for w in (self.play_btn, self.style_btn, self.export_btn, self.redo_btn, self.files_btn):
            w.setVisible(done)
        self.stages.setVisible(not done)
        self.view.editable = done
        self.lines.working = working
        self.names.setVisible(done and self.name_flow.count() > 0)
        self.timeline.show_heard = not done
        self.timeline.title = tr("Translated") if done else tr("Progress across the video")
        self.timeline.update()
        if not done:
            self.view.close_editor()

    def set_names(self, pairs: list[tuple[str, str]]) -> None:
        while self.name_flow.count():
            item = self.name_flow.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()
        for src, tgt in pairs:
            b = QPushButton(f"{src}  {'←' if rtl() else '→'}  {tgt}")  # arrow points to the translation
            b.setObjectName("chip")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, s=src: self.name_clicked.emit(s))
            self.name_flow.addWidget(b)
        QTimer.singleShot(0, self._fit_names)  # after the layout has given the area its width

    def _fit_names(self) -> None:
        """Size the name area to its chips (up to three rows, then it scrolls)."""
        width = max(200, self.name_area.viewport().width())
        h = self.name_flow.heightForWidth(width)
        self.name_holder.setMinimumHeight(h)
        self.name_area.setFixedHeight(min(h, 96) + 2)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QTimer.singleShot(0, self._fit_names)


# ---------------------------------------------------------------- Queue


class QueuePage(QWidget):
    add = Signal()
    start = Signal()
    stop = Signal()
    clear = Signal()
    open_item = Signal(int)
    reveal_item = Signal(int)
    remove_item = Signal(int)

    STATUS: ClassVar[dict[str, tuple[str, str]]] = {
        "waiting": ("Waiting", t.FAINT),
        "listening": ("Listening…", t.ACCENT),
        "listened": ("Heard — waiting to translate", t.MUTED),
        "translating": ("Translating…", t.ACCENT),
        "done": ("Done", t.OK),
        "skipped": ("Already done", t.MUTED),
        "failed": ("Failed", t.ERR),
        "stopped": ("Stopped", t.MUTED),
    }

    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 22)
        lay.setSpacing(14)
        head = QHBoxLayout()
        head.addWidget(label("Queue", "title"))
        self.summary = label("Drop several videos or a whole folder on the Home screen.", "muted")
        head.addWidget(self.summary)
        head.addStretch()
        self.add_btn = QPushButton("Add videos…")
        self.add_btn.setIcon(icons.icon("list-plus", t.TEXT))
        self.add_btn.clicked.connect(self.add.emit)
        self.clear_btn = QPushButton("Clear finished")
        self.clear_btn.setObjectName("ghost")
        self.clear_btn.clicked.connect(self.clear.emit)
        self.start_btn = QPushButton("Start queue")
        self.start_btn.setObjectName("primary")
        self.start_btn.setIcon(icons.icon("play", t.ACCENT_INK))
        self.start_btn.clicked.connect(self.start.emit)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setIcon(icons.icon("square", t.TEXT))
        self.stop_btn.clicked.connect(self.stop.emit)
        # Not remembered between sessions on purpose: a forgotten "Shut down" must not end a later run.
        self.when_done = combo([("nothing", "Do nothing"), ("sleep", "Sleep"), ("shutdown", "Shut down")])
        self.when_done.setObjectName("boxed")
        self.when_done.setToolTip("What the PC does once every video in the queue is finished")
        for w in (self.add_btn, self.clear_btn, label("When it's done:", "muted"), self.when_done, self.stop_btn,
                  self.start_btn):  # fmt: skip
            head.addWidget(w)
        lay.addLayout(head)
        hint = label("Every video is listened to first, then all are translated — names stay the same across "
                     "episodes in a folder.", "faint")  # fmt: skip
        lay.addWidget(hint)
        self.list = QListWidget()
        self.list.setStyleSheet(
            f"QListWidget {{ background: {t.SURFACE}; border: 1px solid {t.LINE}; border-radius: 12px; padding: 6px; }}"
        )
        self.list.setItemDelegate(QueueDelegate(self.list))
        self.list.setMouseTracking(True)
        self.list.setToolTip("Double-click a finished video to review it")
        self.list.itemDoubleClicked.connect(lambda it: self.open_item.emit(self.list.row(it)))
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        lay.addWidget(self.list, 1)
        self.running = False
        self.set_running(False)

    def _menu(self, pos: QPoint) -> None:
        it = self.list.itemAt(pos)
        if it is None:
            return
        row = self.list.row(it)
        menu = QMenu(self)
        menu.addAction(tr("Open"), lambda: self.open_item.emit(row))
        menu.addAction(tr("Show in folder"), lambda: self.reveal_item.emit(row))
        menu.addSeparator()
        menu.addAction(tr("Remove from queue"), lambda: self.remove_item.emit(row)).setEnabled(not self.running)
        menu.exec(self.list.viewport().mapToGlobal(pos))

    def set_items(self, items: list[tuple[str, str, str]], progress: dict[int, float] | None = None) -> None:
        """(file name, status, detail); progress: row → 0..1 for the item being worked on."""
        progress = progress or {}
        if self.list.count() != len(items):
            self.list.clear()
            for _ in items:
                self.list.addItem(QListWidgetItem())
        for i, (name, status, detail) in enumerate(items):
            text, color = self.STATUS.get(status, (status, t.MUTED))
            if detail.lower() == text.lower():
                detail = ""
            text, detail = tr(text), tr(detail)
            it = self.list.item(i)
            it.setData(Qt.ItemDataRole.UserRole, (name, text, color, detail, progress.get(i)))
            it.setToolTip(detail or text)
        self.list.viewport().update()
        waiting = sum(1 for _, s, _ in items if s in ("waiting", "stopped"))  # stopped ones continue on Start
        done = sum(1 for _, s, _ in items if s in ("done", "skipped"))
        self.summary.setText(
            tr("{n} videos · {d} done · {w} waiting", n=len(items), d=done, w=waiting)
            if items
            else tr("Drop several videos or a whole folder on the Home screen.")
        )

    def set_running(self, running: bool) -> None:
        self.running = running
        self.start_btn.setVisible(not running)
        self.stop_btn.setVisible(running)
        self.add_btn.setEnabled(not running)
        self.clear_btn.setEnabled(not running)


class QueueDelegate(QStyledItemDelegate):
    """A queue row: status pill, file name, detail, and a thin progress bar while it's being worked on."""

    def sizeHint(self, option, index) -> QSize:
        return QSize(option.rect.width(), 58)

    def paint(self, p: QPainter, option, index) -> None:
        data = index.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        name, text, color, detail, progress = data
        r = option.rect.adjusted(6, 2, -6, -2)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if option.state & QStyle.StateFlag.State_MouseOver:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.SURFACE_2))
            p.drawRoundedRect(QRectF(r), 8, 8)
        p.setFont(t.font(8.5, QFont.Weight.Medium))
        fm = p.fontMetrics()
        mirrored = option.widget is not None and option.widget.isRightToLeft()
        pw = fm.horizontalAdvance(text) + 18
        pill = QRectF(r.right() - 10 - pw if mirrored else r.left() + 10, r.top() + 10, pw, 20)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(t.qcolor(color, 0.14))
        p.drawRoundedRect(pill, 10, 10)
        p.setPen(QColor(color))
        p.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)
        name_w = r.width() - 300
        x = r.left() + 150  # names in one column whatever the status (pill sits left or right of it)
        p.setFont(t.font(10, QFont.Weight.Medium))
        p.setPen(QColor(t.TEXT))
        lead = (
            Qt.AlignmentFlag.AlignRight if mirrored else Qt.AlignmentFlag.AlignLeft
        ) | Qt.AlignmentFlag.AlignAbsolute
        p.drawText(QRect(x, r.top() + 8, name_w, 22), lead | Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, name_w))  # fmt: skip
        if detail:
            p.setFont(t.font(9))
            p.setPen(QColor(t.ERR if color == t.ERR else t.MUTED))
            p.drawText(QRect(x, r.top() + 30, name_w, 20), lead | Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(detail, Qt.TextElideMode.ElideRight, name_w))  # fmt: skip
        if progress is not None:
            bar = QRectF(r.left() + 20 if mirrored else r.right() - 130, r.top() + 18, 110, 4)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.SURFACE_3))
            p.drawRoundedRect(bar, 2, 2)
            p.setBrush(QColor(t.ACCENT))
            p.drawRoundedRect(QRectF(bar.left(), bar.top(), bar.width() * max(0.02, progress), 4), 2, 2)
            p.setFont(t.font(8, family=t.MONO))
            p.setPen(QColor(t.MUTED))
            p.drawText(QRectF(bar.left(), bar.bottom() + 4, bar.width(), 14), Qt.AlignmentFlag.AlignRight,
                       f"{progress:.0%}")  # fmt: skip
        p.setPen(QColor("#1f2226"))
        p.drawLine(r.left() + 8, r.bottom(), r.right() - 8, r.bottom())
        p.restore()


# ---------------------------------------------------------------- Settings


GITHUB = "https://github.com/Faadred/Subloc"


class SettingsPage(QWidget):
    changed = Signal()
    edit_style = Signal()
    language = Signal(str)
    run_setup = Signal()
    configure_translator = Signal()
    shortcuts = Signal()
    check_updates = Signal()
    find_models = Signal()
    check_engine = Signal()
    open_link = Signal(str)
    get_voices = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        self._voices_ready = False
        wrap = QVBoxLayout(self)
        wrap.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        body = QWidget()
        body.setObjectName("page")
        outer = QVBoxLayout(body)
        outer.setContentsMargins(28, 22, 28, 22)
        outer.setSpacing(16)
        outer.addWidget(label("Settings", "title"))
        scroll.setWidget(body)
        wrap.addWidget(scroll)

        card = QFrame()
        card.setObjectName("card")
        form = QGridLayout(card)
        form.setContentsMargins(20, 18, 20, 18)
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(14)

        def add_row(grid: QGridLayout, title: str, hint: str, widget: QWidget) -> None:
            r = grid.rowCount()
            box = QVBoxLayout()
            box.setSpacing(2)
            box.addWidget(label(title))
            h = label(hint, "faint")
            h.setWordWrap(True)
            box.addWidget(h)
            grid.addLayout(box, r, 0)
            grid.addWidget(widget, r, 1, Qt.AlignmentFlag.AlignVCenter)

        def row(title: str, hint: str, widget: QWidget) -> None:
            add_row(form, title, hint, widget)

        self.lang = QComboBox()
        self.lang.setObjectName("boxed")
        for code, name in UI_LANGS:
            self.lang.addItem(name, code)
        select_data(self.lang, ui_lang())
        self.lang.currentIndexChanged.connect(lambda *_: self.language.emit(self.lang.currentData()))
        row("Interface language", "The app restarts its window to switch.", self.lang)
        self.translator_info = label("", "muted")
        self.translator_info.setWordWrap(True)
        self.translator_btn = QPushButton("Translator settings…")
        self.translator_btn.setIcon(icons.icon("settings", t.TEXT))
        self.translator_btn.clicked.connect(self.configure_translator.emit)
        setup = QPushButton("Run setup again…")
        setup.setObjectName("ghost")
        setup.clicked.connect(self.run_setup.emit)
        tbtns = QHBoxLayout()
        tbtns.setContentsMargins(0, 0, 0, 0)
        tbtns.setSpacing(8)
        tbtns.addWidget(self.translator_btn)
        tbtns.addWidget(setup)
        tbtns.addStretch()
        tb = QVBoxLayout()
        tb.setContentsMargins(0, 0, 0, 0)
        tb.setSpacing(6)
        tb.addWidget(self.translator_info)
        tb.addLayout(tbtns)
        tbw = QWidget()
        tbw.setLayout(tb)
        row(
            "Translator",
            "Choose built-in or external server, context limits, and translation instructions.",
            tbw,
        )
        self.speech = combo(SPEECH)
        self.speech.setObjectName("boxed")
        self.speech.currentIndexChanged.connect(lambda *_: self.changed.emit())
        row(
            "Speech recognition",
            "Fast (TinyASR) runs on any PC (~35 MB per extra language). Whisper large-v3 (3.1 GB) is more accurate "
            "on whispers and noisy audio; downloads automatically on first use.",
            self.speech,
        )
        style = QPushButton("Change…")
        style.setIcon(icons.icon("palette", t.TEXT))
        style.clicked.connect(self.edit_style.emit)
        self.style_name = label("", "muted")
        sb = QHBoxLayout()
        sb.addWidget(self.style_name)
        sb.addWidget(style)
        sbw = QWidget()
        sbw.setLayout(sb)
        row("Subtitle look", "Used for styled .ass subtitles and burned-in videos. Plain .srt files are always "
            "saved too.", sbw)  # fmt: skip
        self.intro = QComboBox()
        self.intro.setObjectName("boxed")
        self.intro.addItem("On", "on")
        self.intro.addItem("Off", "off")
        self.intro.currentIndexChanged.connect(lambda *_: self.changed.emit())
        row("Opening animation", "The short logo animation when Subloc starts. A click skips it.", self.intro)
        self.update_check = QComboBox()
        self.update_check.setObjectName("boxed")
        self.update_check.addItem("Only when I ask", "manual")
        self.update_check.addItem("Once a day at start-up", "daily")
        self.update_check.currentIndexChanged.connect(lambda *_: self.changed.emit())
        row("Check for updates", "Asks GitHub whether a newer Subloc exists. Nothing else is sent.", self.update_check)
        form.setColumnStretch(0, 3)
        form.setColumnStretch(1, 2)
        outer.addWidget(card)

        extras_card = QFrame()
        extras_card.setObjectName("card")
        extras_lay = QVBoxLayout(extras_card)
        extras_lay.setContentsMargins(20, 14, 20, 14)
        extras_lay.setSpacing(12)
        self.extras_btn = QPushButton("Extra features")
        self.extras_btn.setObjectName("ghost")
        self.extras_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.extras_btn.setStyleSheet(
            f"QPushButton {{ text-align: {'right' if rtl() else 'left'}; font-weight: 600; font-size: 10.5pt;"
            f" padding: 4px 0; border: none; background: transparent; color: {t.TEXT}; }}"
            f"QPushButton:hover {{ color: {t.ACCENT}; }}"
        )
        self.extras_btn.setIcon(self._chevron_icon(False))
        self.extras_btn.clicked.connect(self._toggle_extras)
        ehead = QHBoxLayout()
        ehead.addWidget(self.extras_btn)
        ehint = label("Optional — off by default, downloaded only when you ask.", "faint")
        ehint.setWordWrap(True)
        ehead.addWidget(ehint, 1)
        extras_lay.addLayout(ehead)

        self.extras_body = QWidget()
        extra_form = QGridLayout(self.extras_body)
        extra_form.setContentsMargins(0, 6, 0, 4)
        extra_form.setHorizontalSpacing(24)
        extra_form.setVerticalSpacing(14)
        self.glossary = QComboBox()
        self.glossary.setObjectName("boxed")
        self.glossary.addItem("Off", False)
        self.glossary.addItem("On", True)
        self.glossary.currentIndexChanged.connect(lambda *_: self.changed.emit())
        add_row(
            extra_form,
            "Keep names consistent",
            "Finds names first so each is spelled the same way in every line and episode.",
            self.glossary,
        )
        self.voices = QComboBox()
        self.voices.setObjectName("boxed")
        self.voices.addItem("Off", False)
        self.voices.addItem("On", True)
        self.voices.currentIndexChanged.connect(lambda *_: self._update_scene_pass())
        self.voices.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.voices_get = QPushButton("")
        self.voices_get.setIcon(icons.icon("download", t.TEXT))
        self.voices_get.clicked.connect(self.get_voices.emit)
        vb = QHBoxLayout()
        vb.setContentsMargins(0, 0, 0, 0)
        vb.addWidget(self.voices)
        vb.addWidget(self.voices_get)
        vbw = QWidget()
        vbw.setLayout(vb)
        add_row(
            extra_form,
            "Speakers and voices",
            "Marks who speaks each line and whether the voice is a man's or a woman's "
            "(shown in the lines). Runs on this PC after listening.",
            vbw,
        )
        self.scene_pass = QComboBox()
        self.scene_pass.setObjectName("boxed")
        self.scene_pass.addItem("While translating", False)
        self.scene_pass.addItem("Read each scene first (slower, experimental)", True)
        self.scene_pass.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.scene_pass_off = label("Off", "muted")
        spb = QHBoxLayout()
        spb.setContentsMargins(0, 0, 0, 0)
        spb.addWidget(self.scene_pass_off)
        spb.addWidget(self.scene_pass)
        spw = QWidget()
        spw.setLayout(spb)
        add_row(
            extra_form,
            "Who is spoken to",
            'With speakers and voices: decides who each line is said to, for the right "you" '
            "(man, woman, several). Reading each scene first finds a listener for more lines "
            "but is slower and, in tests so far, not more accurate.",
            spw,
        )
        self.save_source_srt = FitCombo()
        self.save_source_srt.setObjectName("boxed")
        self.save_source_srt.addItem("Off (translated file only)", False)
        self.save_source_srt.addItem("On (also save original language)", True)
        self.save_source_srt.currentIndexChanged.connect(lambda *_: self.changed.emit())
        add_row(
            extra_form,
            "Save original-language SRT",
            "Also save a separate .srt transcript in the video's original spoken language next to the "
            "translated subtitles.",
            self.save_source_srt,
        )
        extra_form.setColumnStretch(0, 3)
        extra_form.setColumnStretch(1, 2)
        self.extras_body.setVisible(False)
        extras_lay.addWidget(self.extras_body)
        outer.addWidget(extras_card)
        self._update_scene_pass()

        outer.addWidget(self._about())
        outer.addStretch()

    @staticmethod
    def _chevron_icon(expanded: bool) -> QIcon:
        name = "chevron.svg" if expanded else ("chevron-left.svg" if rtl() else "chevron-right.svg")
        return QIcon(str(t.FONTS_DIR.parent / name))

    def _toggle_extras(self) -> None:
        expanded = self.extras_body.isHidden()
        self.extras_body.setVisible(expanded)
        self.extras_btn.setIcon(self._chevron_icon(expanded))

    def _update_scene_pass(self) -> None:
        active = self._voices_ready and bool(self.voices.currentData())
        self.scene_pass.setVisible(active)
        self.scene_pass_off.setVisible(not active)

    def show_voices(self, state: str, detail: str = "") -> None:
        """state: ready (the On/Off choice) | missing (a Download button) | downloading (progress in the button)."""
        self._voices_ready = state == "ready"
        self.voices.setVisible(state == "ready")
        self.voices_get.setVisible(state != "ready")
        self.voices_get.setEnabled(state == "missing")
        self.voices_get.setText(detail)
        self._update_scene_pass()

    def show_engine(self, versions: str, text: str = "", busy: bool = False) -> None:
        """Kept for compatibility; engine version/updates now live in Translator settings."""

    def show_update(self, text: str = "", busy: bool = False) -> None:
        """The Check for updates button shows the download's progress while an update downloads."""
        self.update_button.setText(text or tr("Check for updates"))
        self.update_button.setEnabled(not busy)

    def _about(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        lay = QHBoxLayout(card)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(18)
        lay.addWidget(BrandMark(56), 0, Qt.AlignmentFlag.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(4)
        head = QHBoxLayout()
        name = label("Subloc", "brand")
        name.setStyleSheet("font-size: 19pt;")
        head.addWidget(name)
        head.addSpacing(6)
        head.addWidget(label(tr("Version {v}", v=version()), "muted"), 0, Qt.AlignmentFlag.AlignBottom)
        head.addStretch()
        col.addLayout(head)
        col.addWidget(label("Subtitles for any video, made on your own PC."))
        col.addWidget(label("Free and open source (GPL-3.0). Your videos and subtitles never leave this computer.",
                            "faint"))  # fmt: skip
        col.addSpacing(8)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        for text, icon_name, tip, action in (
            ("GitHub", "external-link", "Opens the project page on GitHub", lambda: self.open_link.emit(GITHUB)),
            ("Licences", "info", "The licences of Subloc and of what it uses",
             lambda: self.open_link.emit(f"{GITHUB}/blob/main/THIRD_PARTY_NOTICES.md")),
            ("Keyboard shortcuts", "keyboard", "", self.shortcuts.emit),
            ("Check for updates", "refresh-cw", "Asks GitHub for the newest version, only when you press it.",
             self.check_updates.emit),
        ):  # fmt: skip
            b = QPushButton(text)
            b.setIcon(icons.icon(icon_name, t.TEXT))
            if tip:
                b.setToolTip(tip)
            b.clicked.connect(action)
            buttons.addWidget(b)
            if text == "Check for updates":
                self.update_button = b
        buttons.addStretch()
        col.addLayout(buttons)
        lay.addLayout(col, 1)
        return card


# ---------------------------------------------------------------- small flow layout for name chips


class FlowLayout(QLayout):
    def __init__(self, parent=None, spacing: int = 6):
        super().__init__(parent)
        self.items: list = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, i):
        return self.items[i] if 0 <= i < len(self.items) else None

    def takeAt(self, i):
        return self.items.pop(i) if 0 <= i < len(self.items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._place(QRect(0, 0, width, 0), dry=True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, dry=False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        s = QSize()
        for it in self.items:
            s = s.expandedTo(it.minimumSize())
        return s

    def _place(self, rect: QRect, dry: bool) -> int:
        x, y, line_h = rect.x(), rect.y(), 0
        for it in self.items:
            w = it.sizeHint()
            if x + w.width() > rect.right() and line_h:
                x, y, line_h = rect.x(), y + line_h + self.spacing(), 0
            if not dry:
                it.setGeometry(QRect(QPoint(x, y), w))
            x += w.width() + self.spacing()
            line_h = max(line_h, w.height())
        return y + line_h - rect.y()
