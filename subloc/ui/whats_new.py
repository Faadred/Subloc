"""One-time upgrade prompt and Subloc-tuned model picker (Subloc-Gemma4-E4B Q4_K_M / Q6_K)."""

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import hardware
from ..catalog import TRANSLATORS
from ..config import Config, models_dir
from ..download import Cancelled, download
from . import icons
from . import theme as t
from .i18n import tr, translate_tree
from .setup import Card
from .widgets import Banner, label

CURRENT_MODEL_NOTICE = "subloc-gemma4-e4b-v1"
SUBLOC_MODEL_IDS = ("subloc-gemma4-e4b", "subloc-gemma4-e4b-q6")


def should_show_model_notice(cfg: Config) -> bool:
    """True only for existing users who finished Setup before Subloc-Gemma4-E4B and haven't seen this notice."""
    if not cfg.setup_done:
        return False
    if cfg.seen_release_notice == CURRENT_MODEL_NOTICE:
        return False
    model = str(cfg.builtin_model or "").strip()
    if model in SUBLOC_MODEL_IDS:
        return False
    return not (model and Path(model).stem.lower().startswith("subloc-gemma4-e4b"))


def _is_installed(model_id: str) -> bool:
    m = TRANSLATORS[model_id]
    return (models_dir() / "llm" / (m.local or m.file)).exists()


class _Bridge(QObject):
    progress = Signal(float, str)
    done = Signal(str, str)  # chosen_id, error ("" = ok, "stopped" = cancelled)


class WhatsNewDialog(QDialog):
    """Highlights Subloc-Gemma4-E4B (Q4_K_M & Q6_K) and lets users download & switch in one click."""

    def __init__(self, parent: QWidget | None = None, cfg: Config | None = None):
        super().__init__(parent)
        self.setWindowTitle("What's new in Subloc")
        self.resize(660, 580)
        self.setMinimumSize(560, 500)
        self.setStyleSheet(f"QDialog {{ background: {t.BG}; }}")

        self._cfg = cfg or Config.load()
        self.chosen_id: str | None = None
        self.selected_id: str = "subloc-gemma4-e4b"
        self.downloading = False
        self._close_after_cancel = False
        self.cancel = threading.Event()
        self.bridge = _Bridge(self)
        self.bridge.progress.connect(self._on_progress)
        self.bridge.done.connect(self._on_done)

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 22)
        root.setSpacing(14)

        # Eyebrow badge
        badge_row = QHBoxLayout()
        badge = label("What's new in Subloc", "tag")
        badge.setStyleSheet(
            f"color: {t.ACCENT_INK}; background: {t.ACCENT}; border-radius: 9px;"
            f" padding: 3px 10px; font-size: 8.5pt; font-weight: 600;"
        )
        badge_row.addWidget(badge)
        badge_row.addStretch()
        root.addLayout(badge_row)

        # Title
        title = label("Try Subloc-Gemma4-E4B", "hero")
        root.addWidget(title)

        # Concise highlights card
        info_card = QFrame()
        info_card.setObjectName("card")
        info_lay = QVBoxLayout(info_card)
        info_lay.setContentsMargins(16, 12, 16, 12)
        info_lay.setSpacing(7)
        for bullet in (
            "Fine-tuned specifically for Subloc subtitles on 44,000+ multilingual lines into natural Arabic.",
            "Higher accuracy and complete lines without cut-offs or missing clauses.",
            "Runs 100% locally on your PC — your existing model stays untouched.",
        ):
            row = QHBoxLayout()
            row.setSpacing(8)
            dot = label("•", "accent")
            dot.setStyleSheet(f"color: {t.ACCENT}; font-weight: 700;")
            txt = label(bullet, "muted")
            txt.setWordWrap(True)
            row.addWidget(dot, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(txt, 1)
            info_lay.addLayout(row)
        root.addWidget(info_card)

        # Two selectable variant cards
        m_q4 = TRANSLATORS["subloc-gemma4-e4b"]
        m_q6 = TRANSLATORS["subloc-gemma4-e4b-q6"]
        q4_state = (
            tr("Already downloaded on this PC.")
            if _is_installed("subloc-gemma4-e4b")
            else tr("Best choice for most PCs.")
        )
        q6_state = (
            tr("Already downloaded on this PC.")
            if _is_installed("subloc-gemma4-e4b-q6")
            else tr("Extra precision when you have 8 GB+ VRAM.")
        )

        self.card_q4 = Card(
            "Subloc-Gemma4-E4B (Q4_K_M)",
            [
                tr("Fast and balanced · about {n} GB · 6 GB+ GPU", n=f"{m_q4.size_gb:.1f}"),
                q4_state,
            ],
            tr("Recommended"),
        )
        self.card_q6 = Card(
            "Subloc-Gemma4-E4B (Q6_K)",
            [
                tr("Higher precision · about {n} GB · 8 GB+ GPU", n=f"{m_q6.size_gb:.1f}"),
                q6_state,
            ],
        )
        self.card_q4.clicked.connect(lambda: self._select("subloc-gemma4-e4b"))
        self.card_q6.clicked.connect(lambda: self._select("subloc-gemma4-e4b-q6"))
        root.addWidget(self.card_q4)
        root.addWidget(self.card_q6)

        # Status banner & progress bar
        self.status_banner = Banner()
        root.addWidget(self.status_banner)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setStyleSheet(
            f"QProgressBar {{ background: {t.SURFACE_3}; border: none; border-radius: 3px; }}"
            f"QProgressBar::chunk {{ background: {t.ACCENT}; border-radius: 3px; }}"
        )
        self.progress_bar.hide()
        root.addWidget(self.progress_bar)

        root.addStretch()

        # Footer buttons
        btns = QHBoxLayout()
        btns.setSpacing(10)
        self.keep_btn = QPushButton("Keep current model")
        self.keep_btn.setObjectName("ghost")
        self.keep_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.keep_btn.clicked.connect(self._on_keep_or_cancel)
        self.action_btn = QPushButton()
        self.action_btn.setObjectName("primary")
        self.action_btn.setMinimumWidth(180)
        self.action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.action_btn.clicked.connect(self._on_action)
        btns.addWidget(self.keep_btn)
        btns.addStretch()
        btns.addWidget(self.action_btn)
        root.addLayout(btns)

        translate_tree(self)
        self._select("subloc-gemma4-e4b")

    def _select(self, model_id: str) -> None:
        if self.downloading:
            return
        self.selected_id = model_id
        self.card_q4.set_selected(model_id == "subloc-gemma4-e4b")
        self.card_q6.set_selected(model_id == "subloc-gemma4-e4b-q6")
        if _is_installed(model_id):
            self.action_btn.setText(tr("Switch to this model"))
            self.action_btn.setIcon(icons.icon("check", t.ACCENT_INK))
        else:
            self.action_btn.setText(tr("Download && switch"))
            self.action_btn.setIcon(icons.icon("download", t.ACCENT_INK))

    def _on_action(self) -> None:
        if self.downloading:
            return
        model_id = self.selected_id
        m = TRANSLATORS[model_id]
        dest = models_dir() / "llm" / (m.local or m.file)
        if dest.exists():
            self.chosen_id = model_id
            self.accept()
            return

        free = hardware.free_disk_gb(models_dir())
        if free < m.size_gb + 1:
            self.status_banner.say(
                tr("Not enough free disk space. Free at least {n} GB and try again.", n=f"{m.size_gb + 1 - free:.0f}"),
                "error",
            )
            return

        self.downloading = True
        self._close_after_cancel = False
        self.cancel.clear()
        self.card_q4.setEnabled(False)
        self.card_q6.setEnabled(False)
        self.action_btn.setEnabled(False)
        self.keep_btn.setText(tr("Cancel download"))
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.status_banner.say(tr("Downloading… {d}", d=f"0.0 / {m.size_gb:.1f} GB"), "info")

        bridge, cancel = self.bridge, self.cancel

        def work() -> None:
            try:
                download(
                    m.url,
                    dest,
                    sha256=m.sha256,
                    on_progress=lambda done, total: bridge.progress.emit(
                        done / max(total, 1), f"{done / 1e9:.1f} / {total / 1e9:.1f} GB"
                    ),
                    cancel=cancel,
                )
                bridge.done.emit(model_id, "")
            except Cancelled:
                bridge.done.emit("", "stopped")
            except Exception as e:
                bridge.done.emit("", str(e) or type(e).__name__)

        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, frac: float, detail: str) -> None:
        self.progress_bar.setValue(int(frac * 1000))
        self.status_banner.say(tr("Downloading… {d}", d=detail), "info")

    def _on_done(self, model_id: str, err: str) -> None:
        self.downloading = False
        self.card_q4.setEnabled(True)
        self.card_q6.setEnabled(True)
        self.action_btn.setEnabled(True)
        self.keep_btn.setEnabled(True)
        self.keep_btn.setText(tr("Keep current model"))
        self.progress_bar.hide()

        if err == "stopped":
            if self._close_after_cancel:
                self.chosen_id = None
                super().reject()
                return
            self.status_banner.say(tr("Download stopped. You can continue later — finished parts are kept."), "info")
            self._select(self.selected_id)
            return
        if err:
            self.status_banner.say(tr(err), "error")
            self._select(self.selected_id)
            return

        self.chosen_id = model_id
        self.accept()

    def _on_keep_or_cancel(self) -> None:
        if self.downloading:
            self._close_after_cancel = False
            self.cancel.set()
            self.keep_btn.setEnabled(False)
            self.status_banner.say(tr("Stopping…"), "info")
            return
        self.chosen_id = None
        super().reject()

    def reject(self) -> None:
        if self.downloading:
            self._close_after_cancel = True
            self.cancel.set()
            self.keep_btn.setEnabled(False)
            self.status_banner.say(tr("Stopping…"), "info")
            return
        self.chosen_id = None
        super().reject()

    def closeEvent(self, event) -> None:
        if self.downloading:
            self._close_after_cancel = True
            self.cancel.set()
            self.keep_btn.setEnabled(False)
            self.status_banner.say(tr("Stopping…"), "info")
            event.ignore()
            return
        super().closeEvent(event)
