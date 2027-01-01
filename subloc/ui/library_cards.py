"""Library Cards view, opt-in poster banner, Show Detail view (with season pills), and existing-subtitles dialog."""

import os

from PySide6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QPersistentModelIndex,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QTextOption,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import posters
from ..langs import LANGS
from ..library import LibraryEntry, SeasonGroup, Video
from ..recent import key
from . import icons
from . import theme as t
from .i18n import rtl, tr
from .widgets import fmt_time, label

ROLE_ENTRY = Qt.ItemDataRole.UserRole
ROLE_VIDEO = Qt.ItemDataRole.UserRole  # ("video", path)
_INVALID_INDEX = QModelIndex()

CARD_W = 188
CARD_H = 286
CARD_PAD = 7
CARD_RADIUS = 12

STATUS = {
    "done": ("Done", t.OK),
    "partial": ("{p}% translated", t.ACCENT),
    "heard": ("Not translated yet", t.MUTED),
    "other": ("Has {lang} subtitles", t.MUTED),
    "none": ("No subtitles", t.FAINT),
}


def fmt_size(n: float) -> str:
    """'1.4 GB', kept left-to-right in the Arabic interface (it would read 'GB 1.4' otherwise)."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return "\u2066" + (f"{n:.1f} {unit}" if unit in ("GB", "TB") else f"{n:.0f} {unit}") + "\u2069"
        n /= 1024
    return ""


def _text_dir(text: str) -> Qt.LayoutDirection:
    for ch in text:
        if "\u0590" <= ch <= "\u08ff" or "\ufb50" <= ch <= "\ufdff" or "\ufe70" <= ch <= "\ufeff":
            return Qt.LayoutDirection.RightToLeft
        if ch.isalpha():
            return Qt.LayoutDirection.LeftToRight
    return Qt.LayoutDirection.RightToLeft if rtl() else Qt.LayoutDirection.LeftToRight


def _dot_icon(color: str, diameter: int = 8) -> QIcon:
    pm = QPixmap(diameter * 2, diameter * 2)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawEllipse(QRectF(2, 2, diameter * 2 - 4, diameter * 2 - 4))
    p.end()
    pm.setDevicePixelRatio(2.0)
    return QIcon(pm)


def _cover_crop(pm: QPixmap, target_w: int, target_h: int) -> QPixmap:
    if pm.isNull() or target_w <= 0 or target_h <= 0:
        return QPixmap()
    scaled = pm.scaled(
        target_w,
        target_h,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    x = max(0, (scaled.width() - target_w) // 2)
    y = max(0, (scaled.height() - target_h) // 2)
    return scaled.copy(x, y, min(target_w, scaled.width()), min(target_h, scaled.height()))


def _media_subtitle(entry: LibraryEntry) -> str:
    if entry.kind == "movie":
        return tr("Movie")
    named = [s for s in entry.seasons if s.name]
    if len(named) > 1:
        return tr("{n} seasons", n=len(named))
    if len(named) == 1:
        return tr("1 season · {n} episodes", n=entry.total_count)
    return tr("{n} episodes", n=entry.total_count)


def _entry_progress(entry: LibraryEntry, target: str) -> float:
    if not entry.videos:
        return 0.0
    total = len(entry.videos)
    done = entry.done_count(target)
    if done >= total:
        return 1.0
    part = sum(v.progress for v in entry.videos if v.status(target) == "partial")
    frac = (done + part) / total
    if frac > 0:
        return max(0.06, min(1.0, frac))
    return 0.0


def entry_poster_path(entry: LibraryEntry, poster_mode: str, extra: dict[str, str] | None = None) -> str:
    """Resolve poster image path for an entry without touching the network."""
    if entry.local_poster and os.path.isfile(entry.local_poster):
        return entry.local_poster
    if poster_mode == "none":
        return ""
    if extra:
        hit = extra.get(entry.id, "")
        if hit and os.path.isfile(hit):
            return hit
    cached = posters.cached_poster(entry.title, entry.kind)
    return str(cached) if cached is not None else ""


class PosterCache:
    """Bounded in-memory cache of cover-cropped poster QPixmaps."""

    def __init__(self, limit: int = 240):
        self._limit = limit
        self._items: dict[tuple[str, float, int, int], QPixmap] = {}

    def get(self, path: str, width: int, height: int) -> QPixmap | None:
        if not path:
            return None
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return None
        cache_key = (path, mtime, width, height)
        if cache_key in self._items:
            return self._items[cache_key]
        raw = QPixmap(path)
        if raw.isNull():
            return None
        cropped = _cover_crop(raw, width, height)
        if len(self._items) >= self._limit:
            self._items.clear()
        self._items[cache_key] = cropped
        return cropped

    def invalidate(self, path: str = "") -> None:
        if not path:
            self._items.clear()
            return
        self._items = {k: v for k, v in self._items.items() if k[0] != path}


def _wrap_elided_lines(text: str, fm, max_w: int, max_lines: int) -> list[str]:
    """Word-wrap text into at most `max_lines` lines, eliding the last line if needed."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = ""
    i = 0
    while i < len(words):
        word = words[i]
        cand = f"{cur} {word}".strip()
        if fm.horizontalAdvance(cand) <= max_w:
            cur = cand
            i += 1
        elif not cur:
            lines.append(fm.elidedText(word, Qt.TextElideMode.ElideRight, max_w))
            i += 1
            if len(lines) == max_lines:
                return lines
        else:
            if len(lines) == max_lines - 1:
                rest = f"{cur} {' '.join(words[i:])}".strip()
                lines.append(fm.elidedText(rest, Qt.TextElideMode.ElideRight, max_w))
                return lines
            lines.append(cur)
            cur = ""
    if cur:
        if len(lines) == max_lines - 1:
            lines.append(fm.elidedText(cur, Qt.TextElideMode.ElideRight, max_w))
        else:
            lines.append(cur)
    return lines[:max_lines]


class CardsModel(QAbstractListModel):
    def __init__(self, cache: PosterCache, parent: QWidget | None = None):
        super().__init__(parent)
        self.cache = cache
        self.entries: list[LibraryEntry] = []
        self.target = "ar"
        self.poster_mode = "ask"
        self.extra_posters: dict[str, str] = {}

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = _INVALID_INDEX) -> int:
        return 0 if parent.isValid() else len(self.entries)

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self.entries)):
            return None
        entry = self.entries[index.row()]
        if role == ROLE_ENTRY:
            return entry
        if role == Qt.ItemDataRole.DisplayRole:
            return posters.clean_media_title(entry.title)
        if role == Qt.ItemDataRole.ToolTipRole:
            done, total = entry.done_count(self.target), entry.total_count
            return f"{posters.clean_media_title(entry.title)}\n{tr('{d} of {n} done', d=done, n=total)}\n{entry.folder}"
        return None

    def set_entries(self, entries: list[LibraryEntry], target: str, poster_mode: str) -> None:
        self.beginResetModel()
        self.entries = list(entries)
        self.target = target
        self.poster_mode = poster_mode
        self.endResetModel()

    def poster_for(self, entry: LibraryEntry) -> str:
        return entry_poster_path(entry, self.poster_mode, self.extra_posters)

    def set_poster_path(self, entry_id: str, path: str) -> None:
        self.extra_posters[entry_id] = path
        self.cache.invalidate(path)
        for row, e in enumerate(self.entries):
            if e.id == entry_id:
                idx = self.index(row, 0)
                self.dataChanged.emit(idx, idx)
                break


class PosterCardDelegate(QStyledItemDelegate):
    """Cinema 2:3 poster card with clean title-only typographic fallback, status pill, and progress bar."""

    def __init__(self, model: CardsModel, parent: QWidget | None = None):
        super().__init__(parent)
        self._cards_model = model

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> QSize:
        return QSize(CARD_W + CARD_PAD * 2, CARD_H + CARD_PAD * 2)

    def paint(self, p: QPainter, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex) -> None:
        entry: LibraryEntry | None = index.data(ROLE_ENTRY)
        if entry is None:
            return
        r = option.rect.adjusted(CARD_PAD, CARD_PAD, -CARD_PAD, -CARD_PAD)
        rf = QRectF(r)
        mirrored = option.widget is not None and option.widget.isRightToLeft()
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)

        target = self._cards_model.target
        status = entry.status(target)
        done = entry.done_count(target)
        total = entry.total_count
        title = posters.clean_media_title(entry.title)
        media_lbl = _media_subtitle(entry)
        frac = _entry_progress(entry, target)

        poster_path = self._cards_model.poster_for(entry)
        dpr = max(1.0, p.device().devicePixelRatioF()) if p.device() else 1.0
        pm = self._cards_model.cache.get(poster_path, round(r.width() * dpr), round(r.height() * dpr))

        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        clip = QPainterPath()
        clip.addRoundedRect(rf, CARD_RADIUS, CARD_RADIUS)
        p.save()
        p.setClipPath(clip)

        if pm is not None and not pm.isNull():
            self._paint_poster_card(p, r, pm, title, media_lbl, status, done, total, frac, mirrored)
        else:
            self._paint_title_card(p, r, title, media_lbl, status, done, total, frac, mirrored)

        if hovered and not selected:
            p.fillRect(r, QColor(255, 255, 255, 10))
        p.restore()

        # Crisp card border
        if selected:
            pen = QPen(QColor(t.ACCENT), 2.0)
        elif hovered:
            pen = QPen(QColor("#b89535"), 1.5)
        else:
            pen = QPen(QColor(t.LINE), 1.0)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(rf.adjusted(0.5, 0.5, -0.5, -0.5), CARD_RADIUS, CARD_RADIUS)
        p.restore()

    def _draw_status_pill(
        self, p: QPainter, r: QRect, status: str, done: int, total: int, mirrored: bool, top_offset: int
    ) -> None:
        if status == "done":
            pill_text = tr("Done")
            bg = QColor(t.OK)
            bg.setAlpha(225)
            fg = QColor("#071c11")
            border = None
        elif status == "partial":
            pill_text = f"\u2066{done}/{total}\u2069"
            bg = QColor(t.ACCENT)
            bg.setAlpha(235)
            fg = QColor(t.ACCENT_INK)
            border = None
        else:
            pill_text = tr("Untranslated")
            bg = QColor(t.BG)
            bg.setAlpha(195)
            fg = QColor(t.MUTED)
            border = QColor(t.LINE)

        p.setFont(t.font(8, QFont.Weight.DemiBold))
        fm = p.fontMetrics()
        pw = min(r.width() - 20, fm.horizontalAdvance(pill_text) + 16)
        ph = 20
        px = r.right() - 10 - pw if mirrored else r.left() + 10
        py = r.top() + top_offset
        pill = QRectF(px, py, pw, ph)
        p.setPen(QPen(border, 1.0) if border else Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(pill, 10, 10)
        p.setPen(fg)
        p.drawText(pill, Qt.AlignmentFlag.AlignCenter, fm.elidedText(pill_text, Qt.TextElideMode.ElideRight, pw - 8))

    def _draw_progress_bar(self, p: QPainter, r: QRect, status: str, frac: float, mirrored: bool) -> None:
        bar = QRectF(r.left() + 12, r.bottom() - 14, r.width() - 24, 4)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 36))
        p.drawRoundedRect(bar, 2, 2)
        if frac > 0:
            fill_w = bar.width() * frac
            fill_x = bar.right() - fill_w if mirrored else bar.left()
            p.setBrush(QColor(t.OK if status == "done" else t.ACCENT))
            p.drawRoundedRect(QRectF(fill_x, bar.top(), fill_w, 4), 2, 2)

    def _paint_poster_card(
        self,
        p: QPainter,
        r: QRect,
        pm: QPixmap,
        title: str,
        media_lbl: str,
        status: str,
        done: int,
        total: int,
        frac: float,
        mirrored: bool,
    ) -> None:
        p.drawPixmap(r, pm)

        # Top subtle scrim so status pill always reads cleanly
        top_grad = QLinearGradient(0, r.top(), 0, r.top() + 50)
        top_grad.setColorAt(0.0, QColor(13, 14, 16, 150))
        top_grad.setColorAt(1.0, QColor(13, 14, 16, 0))
        p.fillRect(QRect(r.left(), r.top(), r.width(), 50), top_grad)

        # Bottom dark scrim
        scrim_h = 124
        bot_grad = QLinearGradient(0, r.bottom() - scrim_h, 0, r.bottom())
        bot_grad.setColorAt(0.0, QColor(13, 14, 16, 0))
        bot_grad.setColorAt(0.35, QColor(13, 14, 16, 175))
        bot_grad.setColorAt(0.75, QColor(13, 14, 16, 232))
        bot_grad.setColorAt(1.0, QColor(13, 14, 16, 248))
        p.fillRect(QRect(r.left(), r.bottom() - scrim_h, r.width(), scrim_h + 1), bot_grad)

        self._draw_status_pill(p, r, status, done, total, mirrored, top_offset=10)

        lead = (
            Qt.AlignmentFlag.AlignRight if mirrored else Qt.AlignmentFlag.AlignLeft
        ) | Qt.AlignmentFlag.AlignAbsolute
        text_w = r.width() - 24
        tx = r.left() + 12

        # Media-type badge above progress bar
        p.setFont(t.font(8.5, QFont.Weight.Medium))
        p.setPen(QColor("#c7ccd2"))
        p.setLayoutDirection(Qt.LayoutDirection.RightToLeft if mirrored else Qt.LayoutDirection.LeftToRight)
        p.drawText(
            QRect(tx, r.bottom() - 36, text_w, 16),
            lead | Qt.AlignmentFlag.AlignVCenter,
            p.fontMetrics().elidedText(media_lbl, Qt.TextElideMode.ElideRight, text_w),
        )

        # Title (1-2 wrapped lines above media label)
        p.setFont(t.font(10, QFont.Weight.DemiBold))
        fm = p.fontMetrics()
        lines = _wrap_elided_lines(title, fm, text_w, 2)
        lh = fm.height()
        base_y = r.bottom() - 38 - len(lines) * lh
        p.setPen(QColor(t.TEXT))
        p.setLayoutDirection(_text_dir(title))
        for idx_line, line_txt in enumerate(lines):
            rect = QRect(tx, base_y + idx_line * lh, text_w, lh + 1)
            p.drawText(rect, lead | Qt.AlignmentFlag.AlignVCenter, line_txt)

        self._draw_progress_bar(p, r, status, frac, mirrored)

    def _paint_title_card(
        self,
        p: QPainter,
        r: QRect,
        title: str,
        media_lbl: str,
        status: str,
        done: int,
        total: int,
        frac: float,
        mirrored: bool,
    ) -> None:
        # Cinema typographic gradient surface
        bg = QLinearGradient(r.left(), r.top(), r.right(), r.bottom())
        bg.setColorAt(0.0, QColor("#1f2329"))
        bg.setColorAt(0.55, QColor("#15181d"))
        bg.setColorAt(1.0, QColor("#101216"))
        p.fillRect(r, bg)

        # Subtle warm amber highlight wash near the top edge
        glow = QLinearGradient(0, r.top(), 0, r.top() + 56)
        glow.setColorAt(0.0, t.qcolor(t.ACCENT, 0.10))
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(QRect(r.left(), r.top(), r.width(), 56), glow)

        # Thin amber top accent bar
        p.fillRect(QRect(r.left(), r.top(), r.width(), 3), QColor(t.ACCENT))

        self._draw_status_pill(p, r, status, done, total, mirrored, top_offset=13)

        # Centered word-wrapped cinema title
        text_w = r.width() - 28
        tx = r.left() + 14
        p.setFont(t.font(12, QFont.Weight.DemiBold))
        fm = p.fontMetrics()
        lines = _wrap_elided_lines(title, fm, text_w, 3)
        lh = fm.height() + 2
        block_h = len(lines) * lh
        area_top = r.top() + 48
        area_bot = r.bottom() - 78
        start_y = area_top + max(0, (area_bot - area_top - block_h) // 2)
        p.setPen(QColor(t.TEXT))
        p.setLayoutDirection(_text_dir(title))
        for idx_line, line_txt in enumerate(lines):
            p.drawText(
                QRect(tx, start_y + idx_line * lh, text_w, lh),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                line_txt,
            )

        # Subtle divider rule below title
        rule_y = min(area_bot - 4, start_y + block_h + 10)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(t.qcolor(t.ACCENT, 0.45))
        p.drawRoundedRect(QRectF(r.center().x() - 14, rule_y, 28, 2), 1, 1)

        # Bottom metadata: media type + translated/total count
        p.setLayoutDirection(Qt.LayoutDirection.RightToLeft if mirrored else Qt.LayoutDirection.LeftToRight)
        p.setFont(t.font(8.5, QFont.Weight.Medium))
        p.setPen(QColor(t.MUTED))
        p.drawText(
            QRect(tx, r.bottom() - 56, text_w, 18),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            p.fontMetrics().elidedText(media_lbl, Qt.TextElideMode.ElideRight, text_w),
        )

        count_txt = tr("{d} of {n} done", d=done, n=total)
        p.setFont(t.font(8, QFont.Weight.Normal))
        p.setPen(QColor(t.OK if status == "done" else t.FAINT))
        p.drawText(
            QRect(tx, r.bottom() - 38, text_w, 16),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            p.fontMetrics().elidedText(count_txt, Qt.TextElideMode.ElideRight, text_w),
        )

        self._draw_progress_bar(p, r, status, frac, mirrored)


class PosterBanner(QFrame):
    """Opt-in poster suggestion banner shown in Cards view when library_posters == 'ask' and posters are missing."""

    fetch_clicked = Signal()
    titles_only_clicked = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("posterBanner")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(12)

        ic = QLabel()
        ic.setPixmap(icons.pixmap("film", t.ACCENT, 18))
        lay.addWidget(ic)

        self.msg = label(
            tr("Some titles don't have cover posters yet. Fetch posters automatically, or show titles only?"),
            "muted",
        )
        self.msg.setWordWrap(True)
        self.msg.setStyleSheet(f"color: {t.TEXT};")
        lay.addWidget(self.msg, 1)

        self.titles_btn = QPushButton(tr("Use titles only"))
        self.titles_btn.setObjectName("ghost")
        self.titles_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.titles_btn.clicked.connect(self.titles_only_clicked.emit)

        self.fetch_btn = QPushButton(tr("Fetch posters"))
        self.fetch_btn.setObjectName("primary")
        self.fetch_btn.setIcon(icons.icon("download", t.ACCENT_INK))
        self.fetch_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.fetch_btn.clicked.connect(self.fetch_clicked.emit)

        lay.addWidget(self.titles_btn)
        lay.addWidget(self.fetch_btn)


class _PosterThumb(QWidget):
    """76x114 poster thumbnail or clean mini typographic title block for Show Detail."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(76, 114)
        self._pm: QPixmap | None = None
        self._title = ""

    def set_poster(self, pm: QPixmap | None, title: str) -> None:
        self._pm = pm
        self._title = title
        self.update()

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = self.rect()
        rf = QRectF(r)
        clip = QPainterPath()
        clip.addRoundedRect(rf, 8, 8)
        p.save()
        p.setClipPath(clip)
        if self._pm is not None and not self._pm.isNull():
            p.drawPixmap(r, self._pm)
        else:
            bg = QLinearGradient(0, 0, r.width(), r.height())
            bg.setColorAt(0.0, QColor("#20242b"))
            bg.setColorAt(1.0, QColor("#121418"))
            p.fillRect(r, bg)
            p.fillRect(QRect(0, 0, r.width(), 3), QColor(t.ACCENT))
            p.setFont(t.font(8.5, QFont.Weight.DemiBold))
            p.setPen(QColor(t.TEXT))
            opt = QTextOption(Qt.AlignmentFlag.AlignCenter)
            opt.setWrapMode(QTextOption.WrapMode.WordWrap)
            p.drawText(QRectF(6, 10, r.width() - 12, r.height() - 20), self._title, opt)
        p.restore()
        p.setPen(QPen(QColor(t.LINE), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(rf.adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)


class _ThinBar(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(6)
        self.setMaximumWidth(320)
        self._frac = 0.0
        self._done = False

    def set_value(self, frac: float, done: bool) -> None:
        self._frac = max(0.0, min(1.0, frac))
        self._done = done
        self.update()

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(t.SURFACE_3))
        p.drawRoundedRect(r, 3, 3)
        if self._frac > 0:
            fw = r.width() * self._frac
            fx = r.right() - fw if self.isRightToLeft() else r.left()
            p.setBrush(QColor(t.OK if self._done else t.ACCENT))
            p.drawRoundedRect(QRectF(fx, r.top(), fw, r.height()), 3, 3)


class ShowDetailView(QWidget):
    """Drill-down screen for a Series entry with season pills (great for 6+ season shows) and episode list."""

    back = Signal()
    open_video = Signal(str)
    translate_videos = Signal(list)  # missing videos -> queue directly
    translate_existing = Signal(list)  # already-translated / all videos -> confirm choice dialog
    reveal = Signal(str)
    refresh_folder = Signal(str)
    selection_changed = Signal()

    def __init__(self, cache: PosterCache, parent: QWidget | None = None):
        super().__init__(parent)
        self._cache = cache
        self.entry: LibraryEntry | None = None
        self.target = "ar"
        self.poster_mode = "ask"
        self.extra_posters: dict[str, str] = {}
        self.selected_season: int | None = None  # None = All seasons
        self._search_text = ""
        self._missing_only = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # ---- Header card
        header = QFrame()
        header.setObjectName("card")
        hlay = QHBoxLayout(header)
        hlay.setContentsMargins(16, 14, 16, 14)
        hlay.setSpacing(16)

        self.back_btn = QPushButton(tr("Back"))
        self.back_btn.setObjectName("ghost")
        self.back_btn.setIcon(QIcon(str(t.FONTS_DIR.parent / ("chevron-right.svg" if rtl() else "chevron-left.svg"))))
        self.back_btn.setIconSize(QSize(15, 15))
        self.back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_btn.clicked.connect(self.back.emit)

        left_col = QVBoxLayout()
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(8)
        left_col.addWidget(self.back_btn, 0, Qt.AlignmentFlag.AlignTop)
        left_col.addStretch()
        hlay.addLayout(left_col)

        self.thumb = _PosterThumb()
        hlay.addWidget(self.thumb, 0, Qt.AlignmentFlag.AlignVCenter)

        info = QVBoxLayout()
        info.setContentsMargins(0, 2, 0, 2)
        info.setSpacing(6)
        lead_align = (
            Qt.AlignmentFlag.AlignRight if rtl() else Qt.AlignmentFlag.AlignLeft
        ) | Qt.AlignmentFlag.AlignAbsolute
        self.title_lbl = label("", "title")
        self.title_lbl.setStyleSheet("font-size: 15pt; font-weight: 600;")
        self.title_lbl.setWordWrap(True)
        self.title_lbl.setAlignment(lead_align | Qt.AlignmentFlag.AlignVCenter)
        self.stats_lbl = label("", "muted")
        self.stats_lbl.setAlignment(lead_align | Qt.AlignmentFlag.AlignVCenter)
        self.bar = _ThinBar()
        self.folder_lbl = label("", "faint")
        self.folder_lbl.setAlignment(lead_align | Qt.AlignmentFlag.AlignVCenter)
        self.folder_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        info.addWidget(self.title_lbl)
        info.addWidget(self.stats_lbl)
        info.addWidget(self.bar)
        info.addWidget(self.folder_lbl)
        hlay.addLayout(info, 1)

        acts = QVBoxLayout()
        acts.setContentsMargins(0, 0, 0, 0)
        acts.setSpacing(8)
        acts.addStretch()
        self.primary_btn = QPushButton("")
        self.primary_btn.setObjectName("primary")
        self.primary_btn.setIcon(icons.icon("captions", t.ACCENT_INK))
        self.primary_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.primary_btn.clicked.connect(self._on_primary)

        self.secondary_btn = QPushButton("")
        self.secondary_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.secondary_btn.clicked.connect(self._on_secondary)

        util_row = QHBoxLayout()
        util_row.setSpacing(6)
        self.folder_btn = QPushButton(tr("Show in folder"))
        self.folder_btn.setObjectName("ghost")
        self.folder_btn.setIcon(icons.icon("folder-open", t.MUTED, 14))
        self.folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder_btn.clicked.connect(lambda: self.reveal.emit(self.entry.folder) if self.entry else None)
        util_row.addStretch()
        util_row.addWidget(self.folder_btn)

        acts.addWidget(self.primary_btn)
        acts.addWidget(self.secondary_btn)
        acts.addLayout(util_row)
        acts.addStretch()
        hlay.addLayout(acts)
        lay.addWidget(header)

        # ---- Season pills bar (horizontal scrollable)
        self.season_scroll = QScrollArea()
        self.season_scroll.setObjectName("seasonScroll")
        self.season_scroll.setWidgetResizable(True)
        self.season_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.season_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.season_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.season_scroll.setFixedHeight(44)
        self.season_scroll.setStyleSheet("QScrollArea#seasonScroll { background: transparent; }")
        self.season_holder = QWidget()
        self.season_holder.setStyleSheet("background: transparent;")
        self.season_lay = QHBoxLayout(self.season_holder)
        self.season_lay.setContentsMargins(0, 2, 0, 6)
        self.season_lay.setSpacing(8)
        self.season_scroll.setWidget(self.season_holder)
        self.season_group = QButtonGroup(self)
        self.season_group.setExclusive(True)
        self.season_buttons: list[QPushButton] = []
        lay.addWidget(self.season_scroll)

        # ---- Episode list
        self.episodes = QTreeWidget()
        self.episodes.setObjectName("library")
        self.episodes.setRootIsDecorated(False)
        self.episodes.setColumnCount(4)
        self.episodes.setHeaderLabels([tr("Name"), tr("Subtitles"), tr("Length"), tr("Size")])
        eh = self.episodes.header()
        eh.setStretchLastSection(False)
        eh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):
            eh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.episodes.setUniformRowHeights(True)
        self.episodes.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.episodes.customContextMenuRequested.connect(self._menu)
        self.episodes.itemDoubleClicked.connect(self._double_clicked)
        self.episodes.itemSelectionChanged.connect(self.selection_changed.emit)
        lay.addWidget(self.episodes, 1)

    def set_show(
        self,
        entry: LibraryEntry,
        target: str,
        poster_mode: str,
        extra_posters: dict[str, str],
        *,
        preserve_season: bool = False,
    ) -> None:
        prev_season_name = (
            self.entry.seasons[self.selected_season].name
            if preserve_season
            and self.entry is not None
            and self.selected_season is not None
            and 0 <= self.selected_season < len(self.entry.seasons)
            else None
        )
        self.entry = entry
        self.target = target
        self.poster_mode = poster_mode
        self.extra_posters = extra_posters

        if preserve_season and prev_season_name is not None:
            match = next((i for i, s in enumerate(entry.seasons) if s.name == prev_season_name), None)
            self.selected_season = match
        elif not preserve_season:
            self.selected_season = None

        self._refresh_header()
        self._rebuild_seasons()
        self._rebuild_episodes()
        self._update_actions()
        self.selection_changed.emit()

    def set_filter(self, search_text: str, missing_only: bool) -> None:
        self._search_text = search_text.strip().lower()
        self._missing_only = missing_only
        self._apply_episode_filter()

    def refresh_poster(self) -> None:
        if self.entry is None:
            return
        self._update_thumb()

    def _update_thumb(self) -> None:
        if self.entry is None:
            return
        title = posters.clean_media_title(self.entry.title)
        path = entry_poster_path(self.entry, self.poster_mode, self.extra_posters)
        pm = self._cache.get(path, 152, 228) if path else None
        self.thumb.set_poster(pm, title)

    def _refresh_header(self) -> None:
        assert self.entry is not None
        e = self.entry
        title = posters.clean_media_title(e.title)
        self.title_lbl.setText(title)
        done, total = e.done_count(self.target), e.total_count
        named = [s for s in e.seasons if s.name]
        if len(named) > 1:
            self.stats_lbl.setText(tr("{s} seasons · {d} of {n} translated", s=len(named), d=done, n=total))
        else:
            self.stats_lbl.setText(tr("{d} of {n} translated", d=done, n=total))
        self.bar.set_value(_entry_progress(e, self.target), e.status(self.target) == "done")
        self.folder_lbl.setText(f"\u2066{e.folder}\u2069")
        self.folder_lbl.setToolTip(e.folder)
        self._update_thumb()

    def _clear_season_pills(self) -> None:
        for b in self.season_buttons:
            self.season_group.removeButton(b)
            b.deleteLater()
        self.season_buttons.clear()
        while self.season_lay.count():
            item = self.season_lay.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.deleteLater()

    def _rebuild_seasons(self) -> None:
        assert self.entry is not None
        self._clear_season_pills()
        seasons = self.entry.seasons
        show_pills = len(seasons) > 1 or (len(seasons) == 1 and bool(seasons[0].name))
        self.season_scroll.setVisible(show_pills)
        if not show_pills:
            self.selected_season = None
            return

        # "All" pill
        all_btn = QPushButton(tr("All"))
        all_btn.setObjectName("seasonPill")
        all_btn.setCheckable(True)
        all_btn.setChecked(self.selected_season is None)
        all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        all_btn.clicked.connect(lambda _=False: self.select_season(None))
        self.season_group.addButton(all_btn)
        self.season_lay.addWidget(all_btn)
        self.season_buttons.append(all_btn)

        for idx, s in enumerate(seasons):
            done = s.done_count(self.target)
            total = s.total_count
            if total and done >= total:
                dot_color = t.OK
            elif done > 0 or s.partial_count(self.target) > 0:
                dot_color = t.ACCENT
            else:
                dot_color = t.FAINT
            sname = tr("Specials") if s.name == "Specials" else (s.name or tr("Season {n}", n=idx + 1))
            pill_text = f" \u2068{sname}\u2069 · \u2066{done}/{total}\u2069"
            btn = QPushButton(pill_text)
            btn.setObjectName("seasonPill")
            btn.setIcon(_dot_icon(dot_color))
            btn.setIconSize(QSize(8, 8))
            btn.setCheckable(True)
            btn.setChecked(self.selected_season == idx)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self.select_season(i))
            self.season_group.addButton(btn)
            self.season_lay.addWidget(btn)
            self.season_buttons.append(btn)

        self.season_lay.addStretch()

    def select_season(self, index: int | None) -> None:
        self.selected_season = index
        for i, btn in enumerate(self.season_buttons):
            want = (i == 0 and index is None) or (index is not None and i == index + 1)
            btn.setChecked(want)
        self._rebuild_episodes()
        self._update_actions()
        self.selection_changed.emit()

    def active_scope(self) -> tuple[str, list[Video]]:
        if self.entry is None:
            return "", []
        if self.selected_season is not None and 0 <= self.selected_season < len(self.entry.seasons):
            s: SeasonGroup = self.entry.seasons[self.selected_season]
            sname = tr("Specials") if s.name == "Specials" else (s.name or posters.clean_media_title(self.entry.title))
            return sname, list(s.videos)
        return posters.clean_media_title(self.entry.title), list(self.entry.videos)

    def selected_video(self) -> Video | None:
        if self.entry is None:
            return None
        it = self.episodes.currentItem()
        if it is None or not it.isSelected():
            return None
        data = it.data(0, ROLE_VIDEO)
        if not data:
            return None
        k = key(data[1])
        return next((v for v in self.entry.videos if key(v.path) == k), None)

    def _rebuild_episodes(self) -> None:
        self.episodes.clear()
        _, vids = self.active_scope()
        for v in vids:
            self.episodes.addTopLevelItem(self._episode_item(v))
        self._apply_episode_filter()

    def _episode_item(self, v: Video) -> QTreeWidgetItem:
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
        item.setData(0, ROLE_VIDEO, ("video", v.path))
        item.setToolTip(0, v.path)
        item.setForeground(1, QColor(color))
        for c in (2, 3):
            item.setForeground(c, QColor(t.FAINT))
        return item

    def _apply_episode_filter(self) -> None:
        if self.entry is None:
            return
        by_key = {key(v.path): v for v in self.entry.videos}
        for i in range(self.episodes.topLevelItemCount()):
            it = self.episodes.topLevelItem(i)
            if it is None:
                continue
            _, path = it.data(0, ROLE_VIDEO)
            v = by_key.get(key(path))
            ok_text = not self._search_text or self._search_text in it.text(0).lower()
            ok_status = not self._missing_only or (v is not None and v.status(self.target) != "done")
            it.setHidden(not (ok_text and ok_status))

    def _update_actions(self) -> None:
        _, vids = self.active_scope()
        missing = [v for v in vids if v.status(self.target) != "done"]
        done_count = len(vids) - len(missing)
        if not vids:
            self.primary_btn.hide()
            self.secondary_btn.hide()
            return
        self.primary_btn.show()
        self.primary_btn.setEnabled(True)
        if missing:
            self.primary_btn.setText(tr("Translate {n} untranslated", n=len(missing)))
            if done_count > 0:
                self.secondary_btn.setText(tr("Translate all ({n})…", n=len(vids)))
                self.secondary_btn.setEnabled(True)
                self.secondary_btn.show()
            else:
                self.secondary_btn.hide()
        else:
            self.primary_btn.setText(tr("Additional translation…"))
            self.secondary_btn.hide()

    def _on_primary(self) -> None:
        _, vids = self.active_scope()
        if not vids:
            return
        missing = [v for v in vids if v.status(self.target) != "done"]
        if missing:
            self.translate_videos.emit([v.path for v in missing])
        else:
            self.translate_existing.emit([v.path for v in vids])

    def _on_secondary(self) -> None:
        _, vids = self.active_scope()
        if vids:
            self.translate_existing.emit([v.path for v in vids])

    def _double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        _, path = item.data(0, ROLE_VIDEO)
        self.open_video.emit(path)

    def _menu(self, pos: QPoint) -> None:
        item = self.episodes.itemAt(pos)
        if item is None or self.entry is None:
            return
        _, path = item.data(0, ROLE_VIDEO)
        v = next((ep for ep in self.entry.videos if key(ep.path) == key(path)), None)
        menu = QMenu(self)
        menu.addAction(tr("Open"), lambda: self.open_video.emit(path))
        if v is not None and v.status(self.target) == "done":
            menu.addAction(tr("Additional translation…"), lambda: self.translate_existing.emit([path]))
        else:
            menu.addAction(tr("Translate"), lambda: self.translate_videos.emit([path]))
        menu.addAction(tr("Show in folder"), lambda: self.reveal.emit(path))
        menu.exec(self.episodes.viewport().mapToGlobal(pos))


class ExistingSubtitlesDialog(QDialog):
    """Modal choice dialog when the user asks to translate video(s) that already have target subtitles."""

    def __init__(self, parent: QWidget | None, count: int, target_lang_name: str, target_code: str = "ar"):
        super().__init__(parent)
        self.setWindowTitle(tr("Subtitles already exist"))
        self.setModal(True)
        self.setMinimumWidth(460)
        self.choice: tuple[bool, str] | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(12)

        heading = (
            tr("This video already has {lang} subtitles.", lang=target_lang_name)
            if count == 1
            else tr("{n} videos already have {lang} subtitles.", n=count, lang=target_lang_name)
        )
        h_lbl = label(heading, "title")
        h_lbl.setWordWrap(True)
        lay.addWidget(h_lbl)

        body = label(
            tr(
                "You can create an additional translation saved as {pattern} alongside the existing file, "
                "or replace the existing subtitles.",
                pattern=f"\u2066.{target_code}.subloc.srt\u2069",
            ),
            "muted",
        )
        body.setWordWrap(True)
        lay.addWidget(body)
        lay.addSpacing(6)

        btns = QVBoxLayout()
        btns.setSpacing(8)
        self.create_btn = QPushButton(tr("Create additional translation"))
        self.create_btn.setObjectName("primary")
        self.create_btn.setIcon(icons.icon("captions", t.ACCENT_INK))
        self.create_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.create_btn.clicked.connect(self._pick_additional)

        self.replace_btn = QPushButton(tr("Replace existing subtitles"))
        self.replace_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.replace_btn.clicked.connect(self._pick_replace)

        self.cancel_btn = QPushButton(tr("Cancel"))
        self.cancel_btn.setObjectName("ghost")
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.clicked.connect(self.reject)

        btns.addWidget(self.create_btn)
        btns.addWidget(self.replace_btn)
        btns.addWidget(self.cancel_btn)
        lay.addLayout(btns)

    def _pick_additional(self) -> None:
        self.choice = (True, "subloc")
        self.accept()

    def _pick_replace(self) -> None:
        self.choice = (True, "")
        self.accept()
