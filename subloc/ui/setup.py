"""First-run setup: language → translator → install → done. Re-runnable from Settings."""

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import FROZEN, cuda, hardware, tinyasr
from ..catalog import DEFAULT_SPEECH, DEFAULT_TRANSLATOR, SPEECH, TRANSLATORS, TranslatorModel
from ..config import Config, models_dir
from ..download import Cancelled, download
from ..llm import LMStudio
from . import theme as t
from .i18n import UI_LANGS, tr, translate_tree
from .widgets import Banner, BrandMark, label


class _Bus(QObject):
    hw = Signal(object)
    test = Signal(bool, str)
    progress = Signal(str, float, str)  # item key, 0..1, detail
    item_done = Signal(str, str)  # item key, error ("" = ok)
    all_done = Signal()


class Card(QFrame):
    """A selectable option card (radio-like)."""

    clicked = Signal()

    def __init__(self, title: str, lines: list[str], tag: str = ""):
        super().__init__()
        self.setObjectName("optcard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.selected = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(4)
        head = QHBoxLayout()
        head.addWidget(label(title, "title"))
        head.addStretch()
        self.tag = label(tag, "tag")
        self.tag.setVisible(bool(tag))
        head.addWidget(self.tag)
        lay.addLayout(head)
        for ln in lines:
            w = label(ln, "muted")
            w.setWordWrap(True)
            lay.addWidget(w)
        self._style()

    def set_selected(self, on: bool) -> None:
        self.selected = on
        self._style()

    def _style(self) -> None:
        border = t.ACCENT if self.selected else t.LINE
        bg = "#1d1b14" if self.selected else t.SURFACE
        self.setStyleSheet(
            f"#optcard {{ background: {bg}; border: 1px solid {border}; border-radius: 12px; }}"
            f"#tag {{ color: {t.ACCENT_INK}; background: {t.ACCENT}; border-radius: 8px; padding: 2px 8px;"
            f" font-size: 8.5pt; font-weight: 600; }}"
        )

    def mousePressEvent(self, e):
        self.clicked.emit()


class Step(QWidget):
    """Numbered progress dots across the top of the wizard."""

    def __init__(self, n: int):
        super().__init__()
        self.n, self.i = n, 0
        self.setFixedHeight(10)

    def set(self, i: int) -> None:
        self.i = i
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = 28
        gap = 8
        total = self.n * w + (self.n - 1) * gap
        x = (self.width() - total) / 2
        for k in range(self.n):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.ACCENT if k <= self.i else t.SURFACE_3))
            p.drawRoundedRect(int(x), 3, w, 4, 2, 2)
            x += w + gap


class SetupWizard(QDialog):
    language_changed = Signal(str)  # the app rebuilds the wizard in the new language

    def __init__(self, parent=None, cfg: Config | None = None):
        super().__init__(parent)
        self.setWindowTitle(tr("Setup"))
        self.resize(980, 680)
        self.setStyleSheet(f"QDialog {{ background: {t.BG}; }}")
        self.cfg = cfg or Config.load()
        self.bus = _Bus()
        self.hw: hardware.Hardware | None = None
        self.provider = self.cfg.provider if self.cfg.setup_done else "builtin"
        self.custom_model: Path | None = None
        self.chosen: TranslatorModel | None = None  # a model found on Hugging Face (downloaded in Install)
        self.cancel = threading.Event()
        self.installing = False
        self.rows_holder: QWidget | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(36, 26, 36, 26)
        root.setSpacing(18)
        self.steps = Step(4)
        root.addWidget(self.steps)
        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)
        nav = QHBoxLayout()
        self.back_btn = QPushButton(tr("Back"))
        self.back_btn.setObjectName("ghost")
        self.back_btn.clicked.connect(self.back)
        self.next_btn = QPushButton(tr("Next"))
        self.next_btn.setObjectName("primary")
        self.next_btn.setMinimumWidth(150)
        self.next_btn.clicked.connect(self.next)
        nav.addWidget(self.back_btn)
        nav.addStretch()
        nav.addWidget(self.next_btn)
        root.addLayout(nav)

        self.stack.addWidget(self._page_welcome())
        self.stack.addWidget(self._page_translator())
        self.stack.addWidget(self._page_install())
        self.stack.addWidget(self._page_done())

        self.bus.hw.connect(self._on_hw)
        self.bus.test.connect(self._on_test)
        self.bus.progress.connect(self._on_progress)
        self.bus.item_done.connect(self._on_item_done)
        self.bus.all_done.connect(self._on_all_done)
        translate_tree(self)
        self._go(0)
        threading.Thread(target=lambda: self.bus.hw.emit(hardware.detect()), daemon=True).start()

    # ---------------------------------------------------------------- pages

    def _page_welcome(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addStretch()
        mark = BrandMark(40)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(mark)
        brand = label("Subloc", "brand")
        brand.setStyleSheet("font-size: 24pt;")  # sized to the bigger mark on this page
        row.addWidget(brand)
        row.addStretch()
        lay.addLayout(row)
        title = label("Subtitles for any video, made on your own PC.", "hero")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(title)
        sub = label(
            "This short setup picks the right models for this computer. Nothing you watch is ever uploaded.", "muted"
        )
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setWordWrap(True)
        lay.addWidget(sub)
        lay.addSpacing(26)
        lay.addWidget(self._center(label("Language · اللغة", "fieldLabel")))
        langs = QHBoxLayout()
        langs.addStretch()
        self.lang_group = QButtonGroup(self)
        for code, name in UI_LANGS:
            b = QPushButton(name)
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setMinimumWidth(140)
            b.setChecked(code == self.cfg.ui_lang)
            b.clicked.connect(lambda _=False, c=code: self.language_changed.emit(c))
            self.lang_group.addButton(b)
            langs.addWidget(b)
        langs.addStretch()
        seg = QFrame()
        seg.setObjectName("segGroup")
        langs.setContentsMargins(3, 3, 3, 3)
        seg.setLayout(langs)
        lay.addWidget(self._center(seg))
        lay.addStretch()
        return w

    def _page_translator(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(14)
        lay.addWidget(label("Translator", "hero"))
        lay.addWidget(label("Which program translates the subtitles?", "muted"))
        row = QHBoxLayout()
        row.setSpacing(12)
        self.builtin_card = Card(
            tr("Built-in"),
            [
                tr("Subloc installs and runs Subloc-Gemma4-E4B itself. No other app needed."),
                tr("Works offline after setup."),
            ],
            tr("Recommended"),
        )
        self.server_card = Card(
            tr("My own server"),
            [
                tr("LM Studio, Ollama, llama.cpp or any OpenAI-compatible address."),
                tr("For people who already run local models."),
            ],
        )
        self.builtin_card.clicked.connect(lambda: self._pick_provider("builtin"))
        self.server_card.clicked.connect(lambda: self._pick_provider("server"))
        row.addWidget(self.builtin_card)
        row.addWidget(self.server_card)
        lay.addLayout(row)

        self.builtin_extra = QWidget()
        bl = QHBoxLayout(self.builtin_extra)
        bl.setContentsMargins(0, 0, 0, 0)
        self.model_file_label = label("", "faint")
        pick = QPushButton(tr("Use a model file I already have (.gguf)…"))
        pick.setObjectName("ghost")
        pick.clicked.connect(self._pick_gguf)
        find = QPushButton(tr("Find more models on Hugging Face…"))
        find.setObjectName("ghost")
        find.clicked.connect(self._find_model)
        bl.addWidget(pick)
        bl.addWidget(find)
        bl.addWidget(self.model_file_label, 1)
        lay.addWidget(self.builtin_extra)

        self.server_extra = QFrame()
        self.server_extra.setObjectName("card")
        sl = QVBoxLayout(self.server_extra)
        sl.setContentsMargins(16, 14, 16, 14)
        sl.addWidget(label("Server address", "fieldLabel"))
        addr = QHBoxLayout()
        self.url = QLineEdit(self.cfg.server_url)
        test = QPushButton(tr("Test connection"))
        test.clicked.connect(self._test)
        addr.addWidget(self.url, 1)
        addr.addWidget(test)
        sl.addLayout(addr)
        self.test_result = Banner()
        sl.addWidget(self.test_result)
        lay.addWidget(self.server_extra)

        self.hw_label = label("Checking this computer…", "faint")
        lay.addWidget(self.hw_label)
        lay.addStretch()
        self._pick_provider(self.provider)
        return w

    def _page_install(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(12)
        lay.addWidget(label("Install", "hero"))
        self.install_summary = label("", "muted")
        self.install_summary.setWordWrap(True)
        lay.addWidget(self.install_summary)
        self.rows: dict[str, tuple[QLabel, QProgressBar, QLabel]] = {}
        box = QFrame()
        box.setObjectName("card")
        self.rows_layout = QVBoxLayout(box)
        self.rows_layout.setContentsMargins(18, 14, 18, 14)
        self.rows_layout.setSpacing(12)
        lay.addWidget(box)
        self.install_error = label("", "error")
        self.install_error.setWordWrap(True)
        lay.addWidget(self.install_error)
        lay.addWidget(label("You can stop and continue later — finished parts are kept.", "faint"))
        lay.addStretch()
        return w

    def _page_done(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addStretch()
        title = label("You're all set", "hero")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(title)
        self.done_summary = label("", "muted")
        self.done_summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.done_summary.setWordWrap(True)
        lay.addWidget(self.done_summary)
        lay.addWidget(self._center(label("Drop a video on Subloc to make subtitles.", "faint")))
        lay.addStretch()
        return w

    @staticmethod
    def _center(widget: QWidget) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch()
        row.addWidget(widget)
        row.addStretch()
        return holder

    # ---------------------------------------------------------------- navigation

    def _go(self, i: int) -> None:
        self.stack.setCurrentIndex(i)
        self.steps.set(i)
        self.back_btn.setVisible(0 < i < 3 and not self.installing)
        self.next_btn.setEnabled(True)
        self.next_btn.setText({2: tr("Install"), 3: tr("Open Subloc")}.get(i, tr("Next")))
        if i == 2:
            self._prepare_install()

    def back(self) -> None:
        if self.stack.currentIndex() > 0:
            self._go(self.stack.currentIndex() - 1)

    def next(self) -> None:
        i = self.stack.currentIndex()
        if i == 1 and self.provider == "server" and not self.url.text().strip():
            self.test_result.say(tr("Enter the server address first."), "warning")
            return
        if i == 2:
            if self.installing:
                self.cancel.set()
                return
            self._install()
            return
        if i == 3:
            self._save()
            self.accept()
            return
        self._go(i + 1)

    # ---------------------------------------------------------------- PC detection

    def _on_hw(self, hw: hardware.Hardware) -> None:
        self.hw = hw
        free = hardware.free_disk_gb(models_dir())
        self.hw_label.setText(tr("Found: {hw} · {free} GB free disk", hw=hw.summary, free=f"{free:.0f}"))

    # ---------------------------------------------------------------- translator choice

    def _pick_provider(self, which: str) -> None:
        self.provider = which
        self.builtin_card.set_selected(which == "builtin")
        self.server_card.set_selected(which == "server")
        self.builtin_extra.setVisible(which == "builtin")
        self.server_extra.setVisible(which == "server")

    def _pick_gguf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Choose a model file"), "", "GGUF (*.gguf)")
        if path:
            self.custom_model = Path(path)
            self.chosen = None
            self.model_file_label.setText(Path(path).name)

    def _find_model(self) -> None:
        from .models_dialog import ModelSearchDialog

        dlg = ModelSearchDialog(self, hw=self.hw, download=False)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.choice is not None:
            self.chosen = dlg.choice.as_model()
            self.custom_model = None
            self.model_file_label.setText(f"{self.chosen.label} · {self.chosen.size_gb:.1f} GB")

    def _translator(self) -> TranslatorModel:
        return self.chosen or TRANSLATORS[DEFAULT_TRANSLATOR]

    def _test(self) -> None:
        url = self.url.text().strip()
        self.test_result.say(tr("Connecting…"), "info")

        def work() -> None:
            try:
                models = LMStudio(url, timeout=6).list_models()
                loaded = [m.id for m in models if m.loaded]
                if loaded:
                    self.bus.test.emit(True, tr("Connected. Loaded model: {m}", m=loaded[0]))
                elif models:
                    self.bus.test.emit(
                        True, tr("Connected. {n} models available — load one in your server.", n=len(models))
                    )
                else:
                    self.bus.test.emit(False, tr("Connected, but the server has no models."))
            except Exception as e:
                self.bus.test.emit(False, str(e))

        threading.Thread(target=work, daemon=True).start()

    def _on_test(self, ok: bool, msg: str) -> None:
        self.test_result.say(msg, "ok" if ok else "error")

    # ---------------------------------------------------------------- install

    def _items(self) -> list[tuple[str, str, float, bool]]:
        """(key, title, size GB, already present)"""
        sp = SPEECH[DEFAULT_SPEECH]
        items = []
        if self.hw and self.hw.nvidia and FROZEN:
            # The installed app: the NVIDIA libraries come as a download, unless the PC already has them (Setup ran
            # before, or NVIDIA's CUDA Toolkit + cuDNN are installed). The source tree has them in .venv.
            present = cuda.installed() or bool(cuda.system_dirs())
            items.append(("cuda", tr("NVIDIA graphics card support (CUDA)"), cuda.DOWNLOAD_GB, present))
        items.append(
            ("speech", tr("Speech recognition · TinyASR (common languages)"), sp.size_gb, tinyasr.setup_installed())
        )
        if self.provider == "builtin" and self.hw and self.hw.nvidia and FROZEN:
            # The installer carries only the Vulkan/processor build of llama.cpp; NVIDIA's comes as a download.
            items.append(("llama_cuda", tr("Built-in translator · engine for NVIDIA cards"), cuda.LLAMA_CUDA_SIZE / 1e9,
                          cuda.llama_installed()))  # fmt: skip
        if self.provider == "builtin" and self.custom_model is None:
            trm = self._translator()
            path = models_dir() / "llm" / (trm.local or trm.file)
            items.append(("translator", tr("Translator · {m}", m=trm.label), trm.size_gb, path.exists()))
        return items

    def _prepare_install(self) -> None:
        # Rebuild the list in a fresh container (simpler than emptying nested layouts).
        if self.rows_holder is not None:
            self.rows_holder.deleteLater()
        self.rows_holder = QWidget()
        rows_layout = QVBoxLayout(self.rows_holder)
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setSpacing(12)
        self.rows_layout.addWidget(self.rows_holder)
        self.rows.clear()
        items = self._items()
        need = sum(size for _, _, size, present in items if not present)
        free = hardware.free_disk_gb(models_dir())
        self.install_summary.setText(
            tr(
                "About {n} GB to download into {path}. Free space: {free} GB.",
                n=f"{need:.1f}",
                path=str(models_dir()),
                free=f"{free:.0f}",
            )
            if need
            else tr("Everything needed is already on this PC.")
        )
        for key, title, size, present in items:
            row = QVBoxLayout()
            head = QHBoxLayout()
            head.addWidget(label(title))
            head.addStretch()
            state = label(tr("Already installed") if present else f"{size:.1f} GB", "muted")
            if present:
                state.setStyleSheet(f"color: {t.OK};")
            head.addWidget(state)
            row.addLayout(head)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(1000 if present else 0)
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            bar.setStyleSheet(
                f"QProgressBar {{ background: {t.SURFACE_3}; border: none; border-radius: 3px; }}"
                f"QProgressBar::chunk {{ background: {t.ACCENT}; border-radius: 3px; }}"
            )
            row.addWidget(bar)
            rows_layout.addLayout(row)
            self.rows[key] = (state, bar, label(""))
        self.install_error.setText("")
        if need and free < need + 2:
            self.install_error.setText(
                tr("Not enough free disk space. Free at least {n} GB and try again.", n=f"{need + 2 - free:.0f}")
            )
            self.next_btn.setEnabled(False)

    def _install(self) -> None:
        self.installing = True
        self.cancel = threading.Event()
        self.install_error.setText("")
        self.back_btn.setVisible(False)
        self.next_btn.setText(tr("Stop"))
        self.next_btn.setObjectName("")
        self.next_btn.setStyleSheet("")
        items = [(k, s) for k, _, s, present in self._items() if not present]
        bus, cancel, trm = self.bus, self.cancel, self._translator()

        def work() -> None:
            for key, _size in items:
                try:
                    if key == "llama_cuda":
                        cuda.install_llama(
                            lambda done, total: bus.progress.emit(
                                "llama_cuda", done / max(total, 1), f"{done / 1e9:.2f} / {total / 1e9:.2f} GB"
                            ),
                            cancel,
                        )
                    elif key == "cuda":
                        cuda.install(
                            lambda done, total: bus.progress.emit(
                                "cuda", done / max(total, 1), f"{done / 1e9:.1f} / {total / 1e9:.1f} GB"
                            ),
                            cancel,
                        )
                    elif key == "speech":
                        tinyasr.install_setup(
                            lambda done, total: bus.progress.emit(
                                "speech", done / max(total, 1), f"{done / 1e6:.0f} / {total / 1e6:.0f} MB"
                            ),
                            cancel,
                        )
                    else:
                        download(
                            trm.url,
                            models_dir() / "llm" / (trm.local or trm.file),
                            trm.sha256,
                            lambda done, total: bus.progress.emit(
                                "translator", done / max(total, 1), f"{done / 1e9:.1f} / {total / 1e9:.1f} GB"
                            ),
                            cancel,
                        )
                    bus.item_done.emit(key, "")
                except Cancelled:
                    bus.item_done.emit(key, "stopped")
                    break
                except Exception as e:
                    bus.item_done.emit(key, str(e) or type(e).__name__)
                    break
            bus.all_done.emit()

        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, key: str, frac: float, detail: str) -> None:
        if key in self.rows:
            state, bar, _ = self.rows[key]
            bar.setValue(int(frac * 1000))
            state.setText(detail or f"{frac:.0%}")

    def _on_item_done(self, key: str, err: str) -> None:
        state, bar, _ = self.rows[key]
        if not err:
            bar.setValue(1000)
            state.setText(tr("Installed"))
            state.setStyleSheet(f"color: {t.OK};")
        elif err == "stopped":
            state.setText(tr("Stopped"))
        else:
            self.install_error.setText(err)

    def _on_all_done(self) -> None:
        self.installing = False
        self.next_btn.setObjectName("primary")
        self.next_btn.setStyleSheet("")
        self.next_btn.style().unpolish(self.next_btn)
        self.next_btn.style().polish(self.next_btn)
        if all(bar.value() >= 1000 for _, bar, _ in self.rows.values()):
            self._finish_summary()
            self._go(3)
        else:
            self.next_btn.setText(tr("Install"))
            self.back_btn.setVisible(True)

    def _finish_summary(self) -> None:
        if self.provider == "builtin":
            model = self.custom_model.name if self.custom_model else self._translator().label
            translator = tr("built-in translator ({m})", m=model)
        else:
            translator = tr("your server at {url}", url=self.url.text().strip())
        self.done_summary.setText(
            tr("Speech: {s} · Translation: {t}", s=tr(SPEECH[DEFAULT_SPEECH].label), t=translator)
        )

    def _save(self) -> None:
        from .whats_new import CURRENT_MODEL_NOTICE

        cfg = self.cfg
        was_done = cfg.setup_done
        cfg.setup_done = True
        cfg.seen_release_notice = CURRENT_MODEL_NOTICE
        cfg.provider = self.provider
        cfg.server_url = self.url.text().strip() or cfg.server_url
        if not was_done or not cfg.speech_model:
            cfg.speech_model = DEFAULT_SPEECH
        if self.provider == "builtin":
            if self.custom_model:
                cfg.builtin_model = str(self.custom_model)
            elif self.chosen:
                cfg.builtin_model = str(models_dir() / "llm" / (self.chosen.local or self.chosen.file))
            else:
                cfg.builtin_model = DEFAULT_TRANSLATOR
        cfg.save()

    def reject(self) -> None:
        if self.installing:
            self.cancel.set()
        super().reject()
