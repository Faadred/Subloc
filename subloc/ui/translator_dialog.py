"""Dedicated Translator Settings dialog: provider, model, context limits, server options, and prompts."""

import contextlib
import copy
import inspect
import math
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import config as cfg_mod
from .. import translate as translate_mod
from ..catalog import TRANSLATORS
from ..config import Config, models_dir
from ..langs import lang_name
from ..llm import LMStudio
from . import icons
from . import theme as t
from .i18n import rtl, tr, translate_tree
from .setup import Card
from .widgets import Banner, label

DEFAULT_CTX = 8192
DEFAULT_PARALLEL = 2
DEFAULT_BATCH = 25
DEFAULT_BEFORE = 8
DEFAULT_AFTER = 3
DEFAULT_TEMP = 0.3

CTX_PRESETS: list[tuple[int, str]] = [
    (4096, "4,096 tokens (low VRAM)"),
    (8192, "8,192 tokens (default)"),
    (16384, "16,384 tokens (extended)"),
    (32768, "32,768 tokens (high VRAM)"),
]

DIALOGUE_PRESETS: dict[str, tuple[int, int, int]] = {
    "standard": (25, 8, 3),
    "wide": (25, 16, 5),
    "light": (15, 6, 2),
}

DIALOGUE_LABELS: list[tuple[str, str]] = [
    ("standard", "Standard (25 lines · 8 before / 3 after)"),
    ("wide", "Wider context (25 lines · 16 before / 5 after)"),
    ("light", "Light (15 lines · 6 before / 2 after)"),
    ("custom", "Custom"),
]


def _clamp_int(val: object, lo: int, hi: int, default: int) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        num = float(str(val)) if isinstance(val, str) else float(val)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return default
    if not math.isfinite(num):
        return default
    return max(lo, min(hi, int(num)))


def _clamp_float(val: object, lo: float, hi: float, default: float) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        num = float(str(val)) if isinstance(val, str) else float(val)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return default
    if not math.isfinite(num):
        return default
    return max(lo, min(hi, num))


class _Bridge(QObject):
    test_done = Signal(int, bool, str)


def _installed_models(current: str = "") -> list[tuple[str, str]]:
    """Pre-merge shim: delegate to config.installed_llm_models once merged."""
    fn = getattr(cfg_mod, "installed_llm_models", None)
    if callable(fn):
        return list(fn(current))
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    llm_dir = models_dir() / "llm"
    for mid, m in TRANSLATORS.items():
        if (llm_dir / m.file).exists():
            items.append((mid, m.label))
            seen.add(mid)
    if llm_dir.is_dir():
        known_files = {m.file for m in TRANSLATORS.values()}
        for p in sorted(llm_dir.rglob("*.gguf")):
            if p.name in known_files and p.parent == llm_dir:
                continue
            sp = str(p)
            if sp not in seen:
                items.append((sp, p.stem))
                seen.add(sp)
    if current and current not in seen:
        lbl = TRANSLATORS[current].label if current in TRANSLATORS else Path(current).stem or current
        items.append((current, lbl))
    return items


def _default_system_prompt(target_lang: str) -> str:
    """Pre-merge shim: use translate.default_system_prompt once merged, else translate._system."""
    fn = getattr(translate_mod, "default_system_prompt", None)
    if fn is None:
        fn = translate_mod._system
    return str(fn(lang_name(None), lang_name(target_lang), target_lang, None))


def _make_lmstudio(url: str, api_key: str) -> LMStudio:
    """Pre-merge shim: pass api_key once LMStudio.__init__ accepts it."""
    if "api_key" in inspect.signature(LMStudio.__init__).parameters:
        return LMStudio(url, timeout=6, api_key=api_key)  # type: ignore[call-arg]
    return LMStudio(url, timeout=6)


def _chevron_icon(expanded: bool) -> QIcon:
    name = "chevron.svg" if expanded else ("chevron-left.svg" if rtl() else "chevron-right.svg")
    return QIcon(str(t.FONTS_DIR.parent / name))


def _boxed_combo() -> QComboBox:
    c = QComboBox()
    c.setObjectName("boxed")
    c.setCursor(Qt.CursorShape.PointingHandCursor)
    c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(16)
    c.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return c


def _parallel_combo() -> QComboBox:
    c = _boxed_combo()
    for n in range(1, 5):
        text = tr("{n} at once  (recommended)" if n == 2 else "{n} at once", n=n)
        c.addItem(text, n)
    return c


def _select_data(c: QComboBox, value: object) -> None:
    i = c.findData(value)
    if i >= 0:
        c.setCurrentIndex(i)


def _add_form_row(grid: QGridLayout, title: str, widget: QWidget, hint: str = "") -> None:
    r = grid.rowCount()
    lbl_box = QVBoxLayout()
    lbl_box.setSpacing(2)
    lbl_box.addWidget(label(title))
    if hint:
        h = label(hint, "faint")
        h.setWordWrap(True)
        lbl_box.addWidget(h)
    grid.addLayout(lbl_box, r, 0, Qt.AlignmentFlag.AlignTop)
    grid.addWidget(widget, r, 1, Qt.AlignmentFlag.AlignTop)


class TranslatorDialog(QDialog):
    """Unified dialog for configuring built-in vs external translator, context limits, and prompts.

    After `exec() == QDialog.DialogCode.Accepted`, read `self.result_cfg`. The passed-in `cfg` is
    never mutated.
    """

    def __init__(
        self,
        parent: QWidget | None,
        cfg: Config,
        target_lang: str = "ar",
        engine_versions: str = "",
        on_check_engine: Callable[[], None] | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Translator settings")
        self.resize(820, 680)
        self.setMinimumSize(720, 560)
        self.setStyleSheet(f"QDialog {{ background: {t.BG}; }}")

        self._cfg_src = copy.deepcopy(cfg)
        self.result_cfg: Config = copy.deepcopy(cfg)
        self._target_lang = target_lang or "ar"
        self._on_check_engine = on_check_engine
        self._closed = False
        self._test_req = 0
        self._syncing_parallel = False
        self._provider = "server" if cfg.provider == "server" else "builtin"
        self._default_prompt = _default_system_prompt(self._target_lang)

        self._bridge = _Bridge(self)
        self._bridge.test_done.connect(self._on_test_result)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        # ---- Header
        header = QVBoxLayout()
        header.setSpacing(2)
        header.addWidget(label("Translator settings", "title"))
        subtitle = label("Choose built-in or external server, context limits, and translation instructions.", "muted")
        subtitle.setWordWrap(True)
        header.addWidget(subtitle)
        root.addLayout(header)

        # ---- Scrollable body
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        scroll.viewport().setAutoFillBackground(False)

        body = QWidget()
        body.setObjectName("page")
        outer = QVBoxLayout(body)
        outer.setContentsMargins(0, 2, 4, 2)
        outer.setSpacing(14)

        # 1. Provider selector cards
        prov_row = QHBoxLayout()
        prov_row.setSpacing(12)
        self.provider_builtin = Card(
            "Built-in",
            ["Runs a local GGUF model inside Subloc. No other app needed."],
        )
        self.provider_server = Card(
            "External server",
            ["LM Studio, Ollama, llama.cpp or any OpenAI-compatible address."],
        )
        self.provider_builtin.clicked.connect(lambda: self._pick_provider("builtin"))
        self.provider_server.clicked.connect(lambda: self._pick_provider("server"))
        prov_row.addWidget(self.provider_builtin, 1)
        prov_row.addWidget(self.provider_server, 1)
        outer.addLayout(prov_row)

        # 2. Built-in settings card
        self.builtin_card_box = self._build_builtin_card(cfg, engine_versions)
        outer.addWidget(self.builtin_card_box)

        # 3. External server settings card
        self.server_card_box = self._build_server_card(cfg)
        outer.addWidget(self.server_card_box)

        # 4. Translation & context card (always visible)
        outer.addWidget(self._build_translation_card(cfg))
        outer.addStretch()

        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        # ---- Footer
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.reset_all_btn = QPushButton("Reset to defaults")
        self.reset_all_btn.setObjectName("ghost")
        self.reset_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_all_btn.clicked.connect(self._reset_to_defaults)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.clicked.connect(self.reject)
        self.save_btn = QPushButton("Save")
        self.save_btn.setObjectName("primary")
        self.save_btn.setIcon(icons.icon("check", t.ACCENT_INK))
        self.save_btn.setMinimumWidth(110)
        self.save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_btn.clicked.connect(self._save)
        footer.addWidget(self.reset_all_btn)
        footer.addStretch()
        footer.addWidget(self.cancel_btn)
        footer.addWidget(self.save_btn)
        root.addLayout(footer)

        # Initial sync
        self._pick_provider(self._provider)
        self._update_ctx_hint()
        self._update_prompt_status()
        translate_tree(self)

    # ---------------------------------------------------------------- sections

    def _build_builtin_card(self, cfg: Config, engine_versions: str) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        form = QGridLayout(card)
        form.setContentsMargins(18, 16, 18, 16)
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(14)

        # Model picker + action buttons
        model_col = QVBoxLayout()
        model_col.setSpacing(8)
        self.model_combo = _boxed_combo()
        current_model = str(cfg.builtin_model or "")
        for model_id, display in _installed_models(current_model):
            self.model_combo.addItem(display, model_id)
        if current_model and self.model_combo.findData(current_model) < 0:
            lbl = TRANSLATORS[current_model].label if current_model in TRANSLATORS else Path(current_model).stem
            self.model_combo.addItem(lbl or current_model, current_model)
        _select_data(self.model_combo, current_model)
        model_col.addWidget(self.model_combo)

        model_btns = QHBoxLayout()
        model_btns.setSpacing(8)
        self.choose_gguf_btn = QPushButton("Choose .gguf…")
        self.choose_gguf_btn.setIcon(icons.icon("folder-open", t.TEXT))
        self.choose_gguf_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.choose_gguf_btn.clicked.connect(self._pick_gguf)
        self.hf_search_btn = QPushButton("Find on Hugging Face…")
        self.hf_search_btn.setIcon(icons.icon("search", t.TEXT))
        self.hf_search_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hf_search_btn.clicked.connect(self._find_on_hf)
        model_btns.addWidget(self.choose_gguf_btn)
        model_btns.addWidget(self.hf_search_btn)
        model_btns.addStretch()
        model_col.addLayout(model_btns)
        model_wrap = QWidget()
        model_wrap.setLayout(model_col)
        model_col.setContentsMargins(0, 0, 0, 0)
        _add_form_row(form, "Model", model_wrap)

        # Context limit per request + live hint
        ctx_col = QVBoxLayout()
        ctx_col.setContentsMargins(0, 0, 0, 0)
        ctx_col.setSpacing(4)
        self.ctx_combo = _boxed_combo()
        preset_values = {v for v, _ in CTX_PRESETS}
        for value, text in CTX_PRESETS:
            self.ctx_combo.addItem(text, value)
        cur_ctx = _clamp_int(getattr(cfg, "builtin_ctx", DEFAULT_CTX), 2048, 65536, DEFAULT_CTX)
        if cur_ctx not in preset_values:
            self.ctx_combo.addItem(tr("{n} tokens (custom)", n=f"{cur_ctx:,}"), cur_ctx)
        _select_data(self.ctx_combo, cur_ctx)
        self.ctx_combo.currentIndexChanged.connect(lambda *_: self._update_ctx_hint())
        ctx_col.addWidget(self.ctx_combo)
        self.ctx_total_hint = label("", "muted")
        self.ctx_total_hint.setWordWrap(True)
        ctx_col.addWidget(self.ctx_total_hint)
        ctx_wrap = QWidget()
        ctx_wrap.setLayout(ctx_col)
        _add_form_row(form, "Context limit per request", ctx_wrap)

        # Parallel requests
        par_val = _clamp_int(cfg.parallel, 1, 4, DEFAULT_PARALLEL)
        self.builtin_parallel = _parallel_combo()
        _select_data(self.builtin_parallel, par_val)
        self.builtin_parallel.currentIndexChanged.connect(lambda *_: self._sync_parallel(self.builtin_parallel))
        _add_form_row(form, "Parallel requests", self.builtin_parallel)

        # Hardware
        self.device_combo = _boxed_combo()
        self.device_combo.addItem("Automatic (GPU if available)", "auto")
        self.device_combo.addItem("Processor only (CPU)", "cpu")
        cur_dev = str(getattr(cfg, "builtin_device", "auto") or "auto")
        _select_data(self.device_combo, "cpu" if cur_dev == "cpu" else "auto")
        _add_form_row(form, "Hardware", self.device_combo)

        # Translator engine (llama.cpp)
        self.engine_row = QWidget()
        eng_lay = QHBoxLayout(self.engine_row)
        eng_lay.setContentsMargins(0, 0, 0, 0)
        eng_lay.setSpacing(10)
        self.engine_info = label(engine_versions, "muted")
        self.engine_info.setWordWrap(True)
        self.engine_btn = QPushButton("Check for a newer version")
        self.engine_btn.setIcon(icons.icon("refresh-cw", t.TEXT))
        self.engine_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.engine_btn.setVisible(self._on_check_engine is not None)
        self.engine_btn.clicked.connect(self._check_engine_clicked)
        eng_lay.addWidget(self.engine_info, 1)
        eng_lay.addWidget(self.engine_btn)
        _add_form_row(form, "Translator engine (llama.cpp)", self.engine_row)

        form.setColumnStretch(0, 2)
        form.setColumnStretch(1, 3)
        return card

    def _build_server_card(self, cfg: Config) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        form = QGridLayout(card)
        form.setContentsMargins(18, 16, 18, 16)
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(14)

        # Server address + Test connection + Banner
        url_col = QVBoxLayout()
        url_col.setContentsMargins(0, 0, 0, 0)
        url_col.setSpacing(6)
        addr_row = QHBoxLayout()
        addr_row.setSpacing(8)
        self.url_edit = QLineEdit(str(cfg.server_url or ""))
        self.url_edit.setPlaceholderText("http://localhost:1234")
        self.test_btn = QPushButton("Test connection")
        self.test_btn.setIcon(icons.icon("refresh-cw", t.TEXT))
        self.test_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.test_btn.clicked.connect(self._test_connection)
        addr_row.addWidget(self.url_edit, 1)
        addr_row.addWidget(self.test_btn)
        url_col.addLayout(addr_row)
        self.test_banner = Banner()
        url_col.addWidget(self.test_banner)
        url_wrap = QWidget()
        url_wrap.setLayout(url_col)
        _add_form_row(form, "Server address", url_wrap)

        # API key (optional) + Show/Hide toggle
        key_row = QHBoxLayout()
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.setSpacing(8)
        self.api_key_edit = QLineEdit(str(getattr(cfg, "server_api_key", "") or ""))
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("Leave empty for local LM Studio / Ollama")
        self.api_key_toggle = QPushButton("Show")
        self.api_key_toggle.setCheckable(True)
        self.api_key_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.api_key_toggle.toggled.connect(self._toggle_api_key)
        key_row.addWidget(self.api_key_edit, 1)
        key_row.addWidget(self.api_key_toggle)
        key_wrap = QWidget()
        key_wrap.setLayout(key_row)
        _add_form_row(form, "API key (optional)", key_wrap)

        # Parallel requests (synced with built-in)
        par_val = _clamp_int(cfg.parallel, 1, 4, DEFAULT_PARALLEL)
        self.server_parallel = _parallel_combo()
        _select_data(self.server_parallel, par_val)
        self.server_parallel.currentIndexChanged.connect(lambda *_: self._sync_parallel(self.server_parallel))
        _add_form_row(form, "Parallel requests", self.server_parallel)

        form.setColumnStretch(0, 2)
        form.setColumnStretch(1, 3)
        return card

    def _build_translation_card(self, cfg: Config) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(18, 16, 18, 16)
        outer.setSpacing(14)

        outer.addWidget(label("Translation & context", "title"))

        form = QGridLayout()
        form.setHorizontalSpacing(20)
        form.setVerticalSpacing(14)

        # Dialogue context preset + custom spinboxes
        dctx_col = QVBoxLayout()
        dctx_col.setContentsMargins(0, 0, 0, 0)
        dctx_col.setSpacing(8)
        self.context_preset = _boxed_combo()
        for key, text in DIALOGUE_LABELS:
            self.context_preset.addItem(text, key)
        dctx_col.addWidget(self.context_preset)

        self.custom_ctx_row = QWidget()
        crow = QHBoxLayout(self.custom_ctx_row)
        crow.setContentsMargins(0, 0, 0, 0)
        crow.setSpacing(12)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(5, 60)
        self.before_spin = QSpinBox()
        self.before_spin.setRange(0, 30)
        self.after_spin = QSpinBox()
        self.after_spin.setRange(0, 15)

        cur_batch = _clamp_int(getattr(cfg, "batch_size", DEFAULT_BATCH), 5, 60, DEFAULT_BATCH)
        cur_before = _clamp_int(getattr(cfg, "context_before", DEFAULT_BEFORE), 0, 30, DEFAULT_BEFORE)
        cur_after = _clamp_int(getattr(cfg, "context_after", DEFAULT_AFTER), 0, 15, DEFAULT_AFTER)
        self.batch_spin.setValue(cur_batch)
        self.before_spin.setValue(cur_before)
        self.after_spin.setValue(cur_after)

        for lbl_text, spin in (
            ("Lines per batch", self.batch_spin),
            ("Previous lines", self.before_spin),
            ("Upcoming lines", self.after_spin),
        ):
            sb_col = QVBoxLayout()
            sb_col.setSpacing(3)
            sb_col.addWidget(label(lbl_text, "fieldLabel"))
            sb_col.addWidget(spin)
            crow.addLayout(sb_col, 1)
        dctx_col.addWidget(self.custom_ctx_row)

        matched = next(
            (k for k, vals in DIALOGUE_PRESETS.items() if vals == (cur_batch, cur_before, cur_after)),
            "custom",
        )
        _select_data(self.context_preset, matched)
        self.custom_ctx_row.setVisible(matched == "custom")
        self.context_preset.currentIndexChanged.connect(lambda *_: self._on_context_preset_changed())

        dctx_wrap = QWidget()
        dctx_wrap.setLayout(dctx_col)
        _add_form_row(form, "Dialogue context", dctx_wrap)

        # Extra translation instructions
        self.instructions_edit = QPlainTextEdit()
        self.instructions_edit.setFixedHeight(68)
        self.instructions_edit.setPlaceholderText(
            tr("Optional — e.g. Use casual tone, keep Japanese honorifics, or describe the genre.")
        )
        self.instructions_edit.setPlainText(str(getattr(cfg, "custom_instructions", "") or ""))
        _add_form_row(form, "Extra translation instructions", self.instructions_edit)

        form.setColumnStretch(0, 2)
        form.setColumnStretch(1, 3)
        outer.addLayout(form)

        # Collapsible Advanced section
        self.adv_btn = QPushButton("Advanced: temperature & system prompt")
        self.adv_btn.setObjectName("ghost")
        self.adv_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.adv_btn.setStyleSheet(
            f"QPushButton {{ text-align: {'right' if rtl() else 'left'}; font-weight: 600; font-size: 10pt;"
            f" padding: 4px 0; border: none; background: transparent; color: {t.TEXT}; }}"
            f"QPushButton:hover {{ color: {t.ACCENT}; }}"
        )
        self.adv_btn.setIcon(_chevron_icon(False))
        self.adv_btn.clicked.connect(self._toggle_advanced)
        outer.addWidget(self.adv_btn)

        self.adv_body = QWidget()
        adv_lay = QVBoxLayout(self.adv_body)
        adv_lay.setContentsMargins(0, 4, 0, 0)
        adv_lay.setSpacing(12)

        temp_form = QGridLayout()
        temp_form.setHorizontalSpacing(20)
        temp_wrap = QWidget()
        t_row = QHBoxLayout(temp_wrap)
        t_row.setContentsMargins(0, 0, 0, 0)
        t_row.setSpacing(10)
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 1.0)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setDecimals(2)
        cur_temp = _clamp_float(getattr(cfg, "temperature", DEFAULT_TEMP), 0.0, 1.0, DEFAULT_TEMP)
        self.temp_spin.setValue(cur_temp)
        temp_hint = label("Lower is more literal (default 0.30).", "faint")
        temp_hint.setWordWrap(True)
        t_row.addWidget(self.temp_spin)
        t_row.addWidget(temp_hint, 1)
        _add_form_row(temp_form, "Temperature", temp_wrap)
        temp_form.setColumnStretch(0, 2)
        temp_form.setColumnStretch(1, 3)
        adv_lay.addLayout(temp_form)

        # System prompt header + editor
        p_head = QHBoxLayout()
        p_head.setSpacing(8)
        p_head.addWidget(label("System prompt"))
        self.prompt_status = label("", "muted")
        p_head.addWidget(self.prompt_status)
        p_head.addStretch()
        self.prompt_reset_btn = QPushButton("Reset to default")
        self.prompt_reset_btn.setObjectName("ghost")
        self.prompt_reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prompt_reset_btn.clicked.connect(self._reset_prompt)
        p_head.addWidget(self.prompt_reset_btn)
        adv_lay.addLayout(p_head)

        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setFixedHeight(115)
        cur_override = str(getattr(cfg, "system_prompt_override", "") or "").strip()
        self.prompt_edit.setPlainText(cur_override or self._default_prompt)
        self.prompt_edit.textChanged.connect(self._update_prompt_status)
        adv_lay.addWidget(self.prompt_edit)

        self.adv_body.setVisible(False)
        outer.addWidget(self.adv_body)
        return card

    # ---------------------------------------------------------------- interactions

    def _pick_provider(self, which: str) -> None:
        self._provider = "server" if which == "server" else "builtin"
        is_builtin = self._provider == "builtin"
        self.provider_builtin.set_selected(is_builtin)
        self.provider_server.set_selected(not is_builtin)
        self.builtin_card_box.setVisible(is_builtin)
        self.server_card_box.setVisible(not is_builtin)

    def _sync_parallel(self, source: QComboBox) -> None:
        if self._syncing_parallel:
            return
        self._syncing_parallel = True
        try:
            val = source.currentData()
            other = self.server_parallel if source is self.builtin_parallel else self.builtin_parallel
            _select_data(other, val)
            self._update_ctx_hint()
        finally:
            self._syncing_parallel = False

    def _update_ctx_hint(self) -> None:
        ctx = int(self.ctx_combo.currentData() or DEFAULT_CTX)
        p = int(self.builtin_parallel.currentData() or DEFAULT_PARALLEL)
        self.ctx_total_hint.setText(
            tr(
                "Total engine context: {total} tokens ({ctx} × {p} parallel)",
                total=f"{ctx * p:,}",
                ctx=f"{ctx:,}",
                p=p,
            )
        )

    def _select_or_add_model(self, model_id: str, display: str) -> None:
        idx = self.model_combo.findData(model_id)
        if idx < 0:
            self.model_combo.addItem(display, model_id)
            idx = self.model_combo.count() - 1
        self.model_combo.setCurrentIndex(idx)

    def _pick_gguf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Choose a model file"), "", "GGUF (*.gguf)")
        if path:
            self._select_or_add_model(path, Path(path).stem or path)

    def _find_on_hf(self) -> None:
        from .models_dialog import ModelSearchDialog

        dlg = ModelSearchDialog(self, download=True)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.path is not None:
            self._select_or_add_model(str(dlg.path), dlg.path.stem or dlg.path.name)

    def _check_engine_clicked(self) -> None:
        if self._on_check_engine is not None:
            self._on_check_engine()

    def show_engine(self, versions: str, text: str = "", busy: bool = False) -> None:
        """Update the llama.cpp engine version label and button state while an update check runs."""
        self.engine_info.setText(versions)
        self.engine_btn.setText(text or tr("Check for a newer version"))
        self.engine_btn.setEnabled(not busy)

    def _toggle_api_key(self, shown: bool) -> None:
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal if shown else QLineEdit.EchoMode.Password)
        self.api_key_toggle.setText(tr("Hide" if shown else "Show"))

    def _test_connection(self) -> None:
        url = self.url_edit.text().strip()
        if not url:
            self.test_banner.say(tr("Enter the server address first."), "warning")
            return
        api_key = self.api_key_edit.text().strip()
        self._test_req += 1
        req = self._test_req
        bridge = self._bridge
        self.test_btn.setEnabled(False)
        self.test_banner.say(tr("Connecting…"), "info")

        def work() -> None:
            try:
                models = _make_lmstudio(url, api_key).list_models()
                loaded = [m.id for m in models if m.loaded]
                if loaded:
                    ok, msg = True, tr("Connected. Loaded model: {m}", m=loaded[0])
                elif models:
                    ok, msg = True, tr("Connected. {n} models available — load one in your server.", n=len(models))
                else:
                    ok, msg = False, tr("Connected, but the server has no models.")
            except Exception as e:
                ok, msg = False, str(e) or type(e).__name__
            if api_key:
                msg = msg.replace(api_key, "***")
            with contextlib.suppress(RuntimeError):
                bridge.test_done.emit(req, ok, msg)

        threading.Thread(target=work, daemon=True).start()

    def _on_test_result(self, req: int, ok: bool, msg: str) -> None:
        if self._closed or req != self._test_req:
            return
        self.test_btn.setEnabled(True)
        self.test_banner.say(msg, "ok" if ok else "error")

    def _on_context_preset_changed(self) -> None:
        key = str(self.context_preset.currentData() or "standard")
        if key in DIALOGUE_PRESETS:
            b, prev, nxt = DIALOGUE_PRESETS[key]
            self.batch_spin.setValue(b)
            self.before_spin.setValue(prev)
            self.after_spin.setValue(nxt)
            self.custom_ctx_row.setVisible(False)
        else:
            self.custom_ctx_row.setVisible(True)

    def _toggle_advanced(self) -> None:
        expanded = self.adv_body.isHidden()
        self.adv_body.setVisible(expanded)
        self.adv_btn.setIcon(_chevron_icon(expanded))

    def _is_default_prompt(self) -> bool:
        text = self.prompt_edit.toPlainText().strip()
        return not text or text == self._default_prompt.strip()

    def _update_prompt_status(self) -> None:
        is_def = self._is_default_prompt()
        self.prompt_status.setText(tr("Using default" if is_def else "Custom override"))
        self.prompt_reset_btn.setEnabled(not is_def)

    def _reset_prompt(self) -> None:
        self.prompt_edit.setPlainText(self._default_prompt)

    def _reset_to_defaults(self) -> None:
        _select_data(self.ctx_combo, DEFAULT_CTX)
        _select_data(self.context_preset, "standard")
        self._on_context_preset_changed()
        self.temp_spin.setValue(DEFAULT_TEMP)
        self.instructions_edit.clear()
        self.prompt_edit.setPlainText(self._default_prompt)

    def _save(self) -> None:
        url = self.url_edit.text().strip()
        if self._provider == "server" and not url:
            self.test_banner.say(tr("Enter the server address first."), "warning")
            return
        out = copy.deepcopy(self._cfg_src)
        out.provider = self._provider
        out.builtin_model = str(self.model_combo.currentData() or "")
        out.server_url = url if self._provider == "server" else (url or str(self._cfg_src.server_url or ""))
        out.parallel = _clamp_int(self.builtin_parallel.currentData(), 1, 4, DEFAULT_PARALLEL)

        prompt_text = self.prompt_edit.toPlainText().strip()
        override = "" if (not prompt_text or prompt_text == self._default_prompt.strip()) else prompt_text

        fields: dict[str, object] = {
            "builtin_ctx": int(self.ctx_combo.currentData() or DEFAULT_CTX),
            "builtin_device": "cpu" if self.device_combo.currentData() == "cpu" else "auto",
            "server_api_key": self.api_key_edit.text().strip(),
            "batch_size": int(self.batch_spin.value()),
            "context_before": int(self.before_spin.value()),
            "context_after": int(self.after_spin.value()),
            "temperature": round(float(self.temp_spin.value()), 2),
            "custom_instructions": self.instructions_edit.toPlainText().strip(),
            "system_prompt_override": override,
        }
        for name, value in fields.items():
            setattr(out, name, value)

        self.result_cfg = out
        self._closed = True
        self.accept()

    def reject(self) -> None:
        self._closed = True
        super().reject()

    def closeEvent(self, event) -> None:
        self._closed = True
        super().closeEvent(event)
