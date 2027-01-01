"""Models Subloc can install, and the recommended setup for a given PC.

Sizes and checksums are from the Hugging Face repositories (verified 2026-10-20); downloads are checked
against the sha256 below. Recommendations favour "works everywhere" over "fastest": a weak PC gets
small models that run (slowly) on the processor rather than nothing.
"""

from dataclasses import dataclass

from . import tinyasr
from .hardware import Hardware


@dataclass(frozen=True)
class SpeechModel:
    id: str  # "tinyasr" or faster-whisper name
    label: str
    size_gb: float
    note: str


@dataclass(frozen=True)
class TranslatorModel:
    id: str
    label: str
    repo: str  # Hugging Face repository
    file: str
    size_gb: float
    sha256: str
    min_vram_gb: float  # to run fully on an NVIDIA card; below that it runs on the processor/Vulkan
    note: str
    local: str = ""  # where it's saved under models/llm when not its file name (models from Hugging Face search)
    rev: str = "main"

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.rev}/{self.file}"


DEFAULT_SPEECH = "tinyasr"
DEFAULT_TRANSLATOR = "subloc-gemma4-e4b"


SPEECH = {
    "tinyasr": SpeechModel(
        "tinyasr",
        "Fast (TinyASR)",
        tinyasr.SETUP_DOWNLOAD_GB,
        "fast on any PC, small downloads (~35 MB per extra language)",
    ),
    "large-v3": SpeechModel(
        "large-v3",
        "Whisper large-v3",
        3.09,
        "most accurate on whispers and noisy audio; needs NVIDIA to be quick",
    ),
    "medium": SpeechModel("medium", "Whisper medium", 1.53, "good accuracy, slower on the processor"),
    "small": SpeechModel("small", "Whisper small", 0.49, "older light option"),
}

TRANSLATORS = {
    "subloc-gemma4-e4b": TranslatorModel(
        "subloc-gemma4-e4b",
        "Subloc-Gemma4-E4B",
        "Faadred/Subloc-Gemma4-E4B",
        "Subloc-Gemma4-E4B-Q4_K_M.gguf",
        6.15,
        "d6573e3b89eec044827cbb058bbe40a4ad2f03d5c99b80d519b18e48c811ca8f",
        6.5,
        "fine-tuned for Subloc subtitles; fast, strong Arabic, runs on most PCs",
        rev="bf460bff733d5ab5ca28215b2953854c0f17cf73",
    ),
    "subloc-gemma4-e4b-q6": TranslatorModel(
        "subloc-gemma4-e4b-q6",
        "Subloc-Gemma4-E4B (Q6_K)",
        "Faadred/Subloc-Gemma4-E4B",
        "Subloc-Gemma4-E4B-Q6_K.gguf",
        7.02,
        "24e7cf338b5866aaa5027f956e267eab08899b7c4d7aac24dd665293401b3ffb",
        8.0,
        "fine-tuned for Subloc subtitles; higher precision for 8 GB+ graphics cards",
        rev="bf460bff733d5ab5ca28215b2953854c0f17cf73",
    ),
    "gemma-4-26b": TranslatorModel(
        "gemma-4-26b",
        "Gemma 4 26B",
        "lmstudio-community/gemma-4-26B-A4B-it-GGUF",
        "gemma-4-26B-A4B-it-Q4_K_M.gguf",
        16.80,
        "e19514d9541344001cb7c8eaf88704b8bf2e5d8f4e9aac12402eed360cffdfc4",
        18.0,
        "best quality; needs a 20 GB+ graphics card",
    ),
    "gemma-4-e4b": TranslatorModel(
        "gemma-4-e4b",
        "Gemma4-E4B",
        "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive",
        "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
        5.34,
        "d0027dd3a9128d9323e9f282c8bf010a8526c46477584535991dc1a869b56e96",
        6.5,
        "fast, strong Arabic, runs on most PCs",
        rev="45b6a334b4bcd1d7f37179df58b3b1d66a184e5d",
    ),
    "gemma-4-e2b": TranslatorModel(
        "gemma-4-e2b",
        "Gemma 4 E2B",
        "lmstudio-community/gemma-4-E2B-it-GGUF",
        "gemma-4-E2B-it-Q4_K_M.gguf",
        3.43,
        "71e6e8cb64a76da1a734fb8f6ba389d2784950d9902f5e87244fca0a15190c94",
        4.5,
        "runs on any PC (slower on the processor)",
    ),
}


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    speech: str
    translator: str
    speed: str  # honest expectation, shown to the user

    @property
    def download_gb(self) -> float:
        return SPEECH[self.speech].size_gb + TRANSLATORS[self.translator].size_gb


PRESETS = {
    "best": Preset("best", "Best", "tinyasr", "gemma-4-26b", "a 1-hour episode in about 4–8 minutes"),
    "balanced": Preset(
        "balanced", "Balanced", "tinyasr", "subloc-gemma4-e4b", "a 1-hour episode in about 6–12 minutes"
    ),
    "light": Preset(
        "light", "Light", "tinyasr", "gemma-4-e2b", "a 1-hour episode in about 1–3 hours on a laptop processor"
    ),
}


def recommend(hw: Hardware) -> Preset:
    if hw.nvidia and hw.vram_gb >= 20:
        return PRESETS["best"]
    if hw.nvidia and hw.vram_gb >= 6:
        return PRESETS["balanced"]
    return PRESETS["light"]
