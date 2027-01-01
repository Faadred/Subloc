"""App-wide settings shared by the window and the command line (config.json in the data folder)."""

import contextlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import default_data_dir


def data_dir() -> Path:
    """Where models, logs and settings live (see subloc.default_data_dir)."""
    return default_data_dir()


def models_dir() -> Path:
    return data_dir() / "models"


@dataclass
class Config:
    setup_done: bool = False
    ui_lang: str = "en"
    provider: str = "builtin"  # "builtin" (Subloc runs llama-server) | "server" (LM Studio, Ollama, any address)
    server_url: str = "http://localhost:1234"
    builtin_model: str = "gemma-4-e4b"  # translator catalog id (catalog.TRANSLATORS) or a path to a .gguf file
    speech_model: str = "tinyasr"
    source: str | None = None
    target: str = "ar"
    llm_model: str | None = None
    parallel: int = 2
    glossary: bool = False
    voices: bool = False
    scene_pass: bool = False
    intro: bool = True
    update_check: str = "manual"
    update_last: float = 0.0
    style: dict | None = None
    migrated_qsettings: bool = False
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Config":
        path = data_dir() / "config.json"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})
        except (OSError, ValueError, TypeError):
            return cls()

    def save(self) -> None:
        path = data_dir() / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")
        tmp.replace(path)

    def builtin_model_path(self) -> Path | None:
        from .catalog import TRANSLATORS

        if self.builtin_model in TRANSLATORS:
            return models_dir() / "llm" / TRANSLATORS[self.builtin_model].file
        return Path(self.builtin_model) if self.builtin_model else None


def migrate_qsettings(cfg: Config) -> bool:
    """One-time migration from QSettings('Subloc', 'Subloc') into config.json.

    Skipped when already migrated or when SUBLOC_DATA is set (so isolated tests never read
    the developer's Windows registry). Returns True if cfg was updated and saved.
    """
    if cfg.migrated_qsettings or os.environ.get("SUBLOC_DATA"):
        return False
    try:
        from PySide6.QtCore import QSettings

        q = QSettings("Subloc", "Subloc")
        keys = set(q.allKeys())
    except Exception:
        cfg.migrated_qsettings = True
        cfg.save()
        return True

    def val(k: str) -> str | None:
        v = q.value(k)
        return None if v in (None, "", "@Invalid()") else str(v)

    if keys:
        if "source" in keys:
            cfg.source = val("source")
        if (tgt := val("target")) is not None:
            cfg.target = tgt
        if (speech := val("speech")) is not None:
            cfg.speech_model = speech
        if "model" in keys:
            cfg.llm_model = val("model")
        if (par := val("parallel")) is not None:
            with contextlib.suppress(ValueError, TypeError):
                cfg.parallel = max(1, min(4, int(par)))
        if (glossary := val("glossary")) is not None:
            cfg.glossary = glossary.lower() == "true"
        if (voices := val("voices")) is not None:
            cfg.voices = voices.lower() == "true"
        if (scene_pass := val("scene_pass")) is not None:
            cfg.scene_pass = scene_pass.lower() == "true"
        if (intro := val("intro")) is not None:
            cfg.intro = intro.lower() != "false"
        if (uc := val("update_check")) in ("manual", "daily"):
            cfg.update_check = uc
        if (ul := val("update_last")) is not None:
            with contextlib.suppress(ValueError, TypeError):
                cfg.update_last = float(ul)
        if (raw_style := val("style")) is not None:
            try:
                parsed = json.loads(raw_style)
                if isinstance(parsed, dict):
                    cfg.style = parsed
            except (ValueError, TypeError):
                pass
    cfg.migrated_qsettings = True
    cfg.save()
    return True
