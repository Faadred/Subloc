"""Fast CPU speech recognition via TinyASR (TelegramMessenger/TinyASR, dkaraush/tinyasr, Apache-2.0).

Runs quantized INT4 Zipformer models (~30-38 MiB per language pack) entirely on the processor with zero GPU
memory usage, word-level timestamps, automatic punctuation, paragraph splitting (tinypar), Silero VAD and
spoken language identification (tinylid).

The native library (`vendor/tinyasr/tinyasr.dll`, built by `tools/fetch_vendor.py`) has no external runtime
dependencies. Model packs are downloaded on demand from Hugging Face (pinned revision, SHA-256 verified) into
`models/tinyasr/`; Setup pre-installs the core helper files plus the most common language packs.
"""

import ctypes
import gzip
import json
import os
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import VENDOR
from .config import models_dir
from .download import Cancelled, download
from .errors import SublocError
from .langs import lang_name
from .media import SAMPLE_RATE
from .models import Cue, Word

# Pinned commits (verified 2027-01-01):
ENGINE_REPO = "dkaraush/tinyasr"
ENGINE_REV = "388ffb2eb7d3ba39d9c6b39272f2d6a47b1dc454"
HF_REPO = "TelegramMessenger/TinyASR"
HF_REV = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"

THREADS = min(8, max(1, os.cpu_count() or 1))
BEAM = 4
CHUNK_SEC = 5.0
PAUSE_BREAK = 0.8  # seconds of silence between words that starts a new rough cue
RESCUE_MARGIN = 0.3


@dataclass(frozen=True)
class ModelFile:
    file: str
    size: int  # bytes
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{HF_REPO}/resolve/{HF_REV}/models/{self.file}"


# All 41 runtime files under TelegramMessenger/TinyASR/models (sizes and LFS SHA-256 verified).
_CATALOG: list[tuple[str, int, str]] = [
    ("am.tzf.gz", 36730123, "51a75b6df8bdc1b1d220015c5a9849499dfe63b8e1c59b7e9d4fa5777f6bb827"),
    ("ar.tzf.gz", 31288180, "ab77dcb6a17fd2b4b0d0ecf1534f6b1147ab28dbabcd6e5a4c4340bdd5eeb4e3"),
    ("be.tzf.gz", 36771925, "550c75a2e67f7d9a8f9a294a30d174ea3d4e6823035ce7905581f034c406f744"),
    ("bg-sr-hr-bs-sl-mk.tzf.gz", 36792910, "5a0818f88129b4ca15a6e5684901329a056661d9b8b8025d69ac8bb242d9d189"),
    ("bn.tzf.gz", 35834382, "acf676cdf33b97072f83224a5af7af105f1a4d86d7e448b6a4afc5d387cba791"),
    ("el.tzf.gz", 35845004, "d3f8672c1908d2bcc34c92ee33b32ea89deea0c0e94559b923d5b4a7f3cc2361"),
    ("en-es-it-pt.tzf.gz", 32201841, "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20"),
    ("en-fa.tzf.gz", 30111631, "026ec5da9f9eede7619f2c18e1fe2766a389dd6368f998572d2edc7cb9e36411"),
    ("en-km.tzf.gz", 30127841, "3c967ecf85208ef859f8610084df306b844f01a82f072aeda1413f960774d590"),
    ("en-ru-uk.tzf.gz", 33400935, "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53"),
    ("fa.tzf.gz", 35815690, "88dce8f9af55e337f325834222808017fe5764a35e5a8ac52375b4779808e71f"),
    ("fr-de.tzf.gz", 32274593, "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226"),
    ("gu-bn-pa-si-or-as.tzf.gz", 38290793, "5199fb8981ed019731d7baa1b078043607814b9c10ee76f0ef741a4583d9c83d"),
    ("he.tzf.gz", 37799563, "dcda824d137c690816796803af6dfccaab82beb3a1d9387e446803b12aa2d365"),
    ("hi-mr-ur.tzf.gz", 31845582, "e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed"),
    ("hu-fi-et.tzf.gz", 37774766, "1a9748a89206e1dd0d34111d36e9c26e6ce81118da9258287601adcaaebca353"),
    ("id-ms.tzf.gz", 31307736, "5f4dc3a9a59b4ffbac3dfcef3cbd487c1859cb3967f38c1400e7a85230ae7eac"),
    ("ja.tzf.gz", 38764152, "a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7"),
    ("ka-hy.tzf.gz", 36813389, "28977ea8f4dae34968e1bc8f717dc8c34773fdbad97e5991c4fa369e22e5d73b"),
    ("kk-ky.tzf.gz", 37766858, "9af0bc3bb49824d7c5e02a9f81118b19d5d8984af75479a8ab18e8e0ccc7bd12"),
    ("ko.tzf.gz", 37771646, "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0"),
    ("ku.tzf.gz", 36787158, "142e1985f19571e75761fecd7d40d27d67f6c21090e4245cdebbb28205b08ae8"),
    ("lt-lv.tzf.gz", 36807639, "908d833e27a77289c20ff114b9567e45836d33eb7b79af037df649906b7d6991"),
    ("mn.tzf.gz", 36715471, "4ad0c074a4996f2e7de27a96504b5967fb53dc218b1c701c7c7b34d87f50f295"),
    ("my.tzf.gz", 35838550, "d0deec7b8c745e5f66424c3b98e745d300b0c5f881372a040216dfcbdffda7ce"),
    ("nl-sv-no-da-is-af.tzf.gz", 38278216, "f3953e13b986071c11fc333ae6d9ca973fc0a67e9364fb5203e4ac7082e8d234"),
    ("pl-cs-sk.tzf.gz", 31813763, "66ecf9a7b787e9dc77e8b1eb56357e38f309101ea8c531825b34961f8da891fd"),
    ("ro-sq.tzf.gz", 36809390, "3ded1e7a2330cf38ebabbf1521d90f91ab6f3c32fbf01be009910fc190546d91"),
    ("silero_vad.onnx.gz", 1936861, "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13"),
    ("ta-te-kn-ml.tzf.gz", 38749394, "650a602c38c3472f0edc7aed79419fa059dc1b8887dc2e49e2333503add04853"),
    ("tg.tzf.gz", 36742394, "362f72d70df36b7c7dfeb78b440165d2c3035468dcb39eed0997aa371ebe2f69"),
    ("th-lo.tzf.gz", 36804870, "0293cfe94a3a344c308365e348570427d6436f7bcc737da961d69eedc4c2b7d8"),
    ("tinylid.bin.gz", 3877996, "40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876"),
    ("tinypar.tpar.gz", 714826, "cc84c450dd4e4fd84932e09f1e4154cced22ce2026a2e949d26ceeca072a4d50"),
    ("tk.tzf.gz", 36778359, "17c8a03f92f6a80f3d20536fea81b685b8fe801f7b2226c767cf0f27fb27c967"),
    ("tr-az.tzf.gz", 31313496, "8c24de3262e4615cb0734a32be7ebf9e48eaddf60d9a9bfd4f95d16bb0691a78"),
    ("tt-ba.tzf.gz", 37754681, "3417ec872ce7cd9fff0935534a01d788d05b66d5c3e1b6c84f2b46d020442052"),
    ("uz.tzf.gz", 34192838, "28593eb4d94907077162a508c3953913e25ee1ae7e1c49888812e86e4a955546"),
    ("vi.tzf.gz", 36794068, "57435cb0ccc03aabd571b15fe550dcb5474f7abc75d4e7f541aaa7d5cf6d25fe"),
    ("yue.tzf.gz", 39728127, "8e7cce5aed5c546930259bb7f0eb5073b72194c2a403775b5b30e00c32fec29e"),
    ("zh.tzf.gz", 37248428, "533cd1ccf30fc6f4e0308dfa81f80f0323bacc51a927c1850a24e7a8e176bb59"),
]
FILES: dict[str, ModelFile] = {f: ModelFile(f, s, h) for f, s, h in _CATALOG}

CORE_FILES = ("silero_vad.onnx.gz", "tinylid.bin.gz", "tinypar.tpar.gz")
# Pre-installed in Setup (~0.24 GB total with core; covers en, ru, uk, ja, ko, tr, az, ar, es, it, pt, fr, de).
SETUP_PACKS = (
    "en-ru-uk.tzf.gz",
    "ja.tzf.gz",
    "ko.tzf.gz",
    "tr-az.tzf.gz",
    "ar.tzf.gz",
    "en-es-it-pt.tzf.gz",
    "fr-de.tzf.gz",
)
SETUP_FILES = CORE_FILES + SETUP_PACKS
SETUP_DOWNLOAD_GB = sum(FILES[f].size for f in SETUP_FILES) / 1e9

# Preferred pack when a language appears in more than one multi-language bundle.
_PREFERRED = {"en": "en-ru-uk.tzf.gz", "fa": "fa.tzf.gz", "bn": "bn.tzf.gz"}


def _build_lang_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for name in sorted(FILES):
        if not name.endswith(".tzf.gz"):
            continue
        stem = name.removesuffix(".tzf.gz")
        if stem == "ku":
            # tinyasr_file_new requires the variant code, not bare "ku".
            mapping["ku-Kurmanji"] = name
            mapping["ku-Sorani"] = name
            continue
        for code in stem.split("-"):
            if code in _PREFERRED:
                mapping[code] = _PREFERRED[code]
            else:
                mapping.setdefault(code, name)
    return mapping


LANG_TO_PACK: dict[str, str] = _build_lang_map()


def folder() -> Path:
    return models_dir() / "tinyasr"


def dll() -> Path | None:
    path = VENDOR / "tinyasr" / "tinyasr.dll"
    return path if path.exists() else None


def _present(name: str) -> bool:
    path = folder() / name
    return path.exists() and path.stat().st_size == FILES[name].size


def core_installed() -> bool:
    return all(_present(f) for f in CORE_FILES)


def setup_installed() -> bool:
    return all(_present(f) for f in SETUP_FILES)


def ready() -> bool:
    return dll() is not None and core_installed()


def _resolve_lang(lang: str) -> str | None:
    """Return the exact language code in LANG_TO_PACK (case-insensitive, with base-code fallback)."""
    low = lang.strip().lower()
    for code in LANG_TO_PACK:
        if code.lower() == low:
            return code
    base = low.split("-", 1)[0]
    for code in LANG_TO_PACK:
        if code.lower() == base:
            return code
    return None


def install_files(
    names: Sequence[str],
    on_progress: Callable[[int, int], None] = lambda d, t: None,
    cancel: threading.Event | None = None,
) -> None:
    """Download any missing files in `names` (verified against pinned SHA-256)."""
    todo = [FILES[n] for n in names if not _present(n)]
    total = sum(m.size for m in todo)
    if not todo:
        on_progress(1, 1)
        return
    before = 0
    for m in todo:

        def progress(done: int, _total: int, offset: int = before) -> None:
            on_progress(offset + done, total)

        download(m.url, folder() / m.file, m.sha256, progress, cancel)
        before += m.size
    on_progress(total, total)


def install_setup(
    on_progress: Callable[[int, int], None] = lambda d, t: None,
    cancel: threading.Event | None = None,
) -> None:
    install_files(SETUP_FILES, on_progress, cancel)


def ensure_core(cancel: threading.Event | None = None) -> None:
    missing = [f for f in CORE_FILES if not _present(f)]
    if not missing:
        return
    try:
        install_files(missing, cancel=cancel)
    except (SublocError, Cancelled):
        raise
    except Exception as e:
        raise SublocError(
            "Couldn't download TinyASR helper files. Connect to the internet once (about 7 MB); "
            "after that it works offline.",
            str(e),
        ) from e


def ensure_pack(
    lang: str,
    log: Callable[[str], None] = print,
    cancel: threading.Event | None = None,
) -> tuple[str, str]:
    """Return (resolved_lang_code, pack_filename), downloading the ~35 MB pack if missing."""
    code = _resolve_lang(lang)
    if code is None:
        raise SublocError(
            f"TinyASR doesn't support {lang_name(lang)} yet. Switch Speech to Best or Balanced (Whisper)."
        )
    pack = LANG_TO_PACK[code]
    if not _present(pack):
        mb = FILES[pack].size / 1e6
        log(f"  downloading TinyASR {lang_name(code)} pack ({mb:.0f} MB)…")
        try:
            install_files([pack], cancel=cancel)
        except (SublocError, Cancelled):
            raise
        except Exception as e:
            raise SublocError(
                f"Couldn't download the TinyASR {lang_name(code)} pack (about {mb:.0f} MB). "
                "Connect to the internet once to fetch it; after that it works offline.",
                str(e),
            ) from e
    return code, pack


def _decompressed(gz_name: str) -> Path:
    """Decompress `gz_name` atomically into `models/tinyasr/.cache/` so tinyasr_load_file can stream it."""
    src = folder() / gz_name
    out = folder() / ".cache" / gz_name.removesuffix(".gz")
    if out.exists() and out.stat().st_size > 0 and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    data = gzip.decompress(src.read_bytes())
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    return out


# ---------------------------------------------------------------- native library wrapper


class _Native:
    def __init__(self, path: Path):
        lib = ctypes.CDLL(str(path))
        self.lib = lib
        vp, cp = ctypes.c_void_p, ctypes.c_char_p
        fp = ctypes.POINTER(ctypes.c_float)

        lib.tinyasr_version.restype = ctypes.c_uint32
        lib.tinyasr_load_file.argtypes = [cp, cp, cp, ctypes.c_size_t]
        lib.tinyasr_load_file.restype = vp
        lib.tinyasr_set_para_file.argtypes = [vp, cp, cp, ctypes.c_size_t]
        lib.tinyasr_set_para_file.restype = ctypes.c_int
        lib.tinyasr_free.argtypes = [vp]
        lib.tinyasr_set_threads.argtypes = [vp, ctypes.c_uint32]
        lib.tinyasr_file_new.argtypes = [vp, cp, ctypes.c_uint32, cp, ctypes.c_size_t]
        lib.tinyasr_file_new.restype = vp
        lib.tinyasr_file_push.argtypes = [vp, fp, ctypes.c_size_t]
        lib.tinyasr_file_finish.argtypes = [vp]
        lib.tinyasr_file_next.argtypes = [vp]
        lib.tinyasr_file_next.restype = cp
        lib.tinyasr_file_position.argtypes = [vp]
        lib.tinyasr_file_position.restype = ctypes.c_float
        lib.tinyasr_file_free.argtypes = [vp]

        lib.tinylid_load.argtypes = [cp, ctypes.c_size_t]
        lib.tinylid_load.restype = vp
        lib.tinylid_free.argtypes = [vp]
        lib.tinylid_num_languages.argtypes = [vp]
        lib.tinylid_num_languages.restype = ctypes.c_uint32
        lib.tinylid_language.argtypes = [vp, ctypes.c_uint32]
        lib.tinylid_language.restype = cp
        lib.tinylid_set_threads.argtypes = [vp, ctypes.c_uint32]
        lib.tinylid_set_vad.argtypes = [vp, cp, ctypes.c_size_t]
        lib.tinylid_set_vad.restype = ctypes.c_int32
        lib.tinylid_speech.argtypes = [vp, fp, ctypes.c_size_t, fp]
        lib.tinylid_speech.restype = ctypes.c_int64
        lib.tinylid_predict_parallel.argtypes = [vp, fp, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32, fp]
        lib.tinylid_predict_parallel.restype = ctypes.c_int32
        lib.tinylid_restrict.argtypes = [vp, fp, cp, fp]
        lib.tinylid_restrict.restype = ctypes.c_int32
        lib.tinylid_detect.argtypes = [vp, fp, ctypes.c_size_t, cp, cp, ctypes.c_size_t, fp]
        lib.tinylid_detect.restype = ctypes.c_int32


_native: _Native | None = None
_lid_handle: int | None = None
_asr_handle: tuple[str, int] | None = None


def _get_native() -> _Native:
    global _native
    if _native is None:
        path = dll()
        if path is None:
            raise SublocError("TinyASR isn't installed in this build. Switch Speech to Best or Balanced (Whisper).")
        _native = _Native(path)
    return _native


def _get_lid(cancel: threading.Event | None = None) -> tuple[_Native, int]:
    global _lid_handle
    ensure_core(cancel=cancel)
    nat = _get_native()
    if _lid_handle is None:
        lid_bytes = gzip.decompress((folder() / "tinylid.bin.gz").read_bytes())
        vad_bytes = _decompressed("silero_vad.onnx.gz").read_bytes()
        h = nat.lib.tinylid_load(lid_bytes, len(lid_bytes))
        if not h:
            raise SublocError("TinyASR's language detector couldn't be loaded.")
        nat.lib.tinylid_set_threads(h, THREADS)
        if nat.lib.tinylid_set_vad(h, vad_bytes, len(vad_bytes)) != 0:
            nat.lib.tinylid_free(h)
            raise SublocError("TinyASR's speech detector couldn't be loaded.")
        _lid_handle = h
    return nat, _lid_handle


def _get_model(pack: str, cancel: threading.Event | None = None) -> tuple[_Native, int]:
    global _asr_handle
    ensure_core(cancel=cancel)
    nat = _get_native()
    if _asr_handle is not None and _asr_handle[0] == pack:
        return nat, _asr_handle[1]
    if _asr_handle is not None:
        nat.lib.tinyasr_free(_asr_handle[1])
        _asr_handle = None
    tzf_path = _decompressed(pack)
    vad_path = _decompressed("silero_vad.onnx.gz")
    para_path = _decompressed("tinypar.tpar.gz")
    err = ctypes.create_string_buffer(512)
    m = nat.lib.tinyasr_load_file(str(tzf_path).encode("utf-8"), str(vad_path).encode("utf-8"), err, 512)
    if not m:
        raise SublocError("TinyASR couldn't load the speech model.", err.value.decode("utf-8", "replace"))
    nat.lib.tinyasr_set_para_file(m, str(para_path).encode("utf-8"), err, 512)
    nat.lib.tinyasr_set_threads(m, THREADS)
    _asr_handle = (pack, m)
    return nat, m


def unload() -> None:
    """Free the loaded TinyASR pack and language detector from memory."""
    global _lid_handle, _asr_handle
    if _native is not None:
        if _asr_handle is not None:
            _native.lib.tinyasr_free(_asr_handle[1])
            _asr_handle = None
        if _lid_handle is not None:
            _native.lib.tinylid_free(_lid_handle)
            _lid_handle = None


# ---------------------------------------------------------------- language detection


def detect_language(
    audio: np.ndarray,
    samples: int = 8,
    cancel: threading.Event | None = None,
) -> tuple[str, float]:
    """Vote across up to `samples` 30 s speech-only windows spread across the video (music/silence stripped by
    Silero VAD inside tinylid), avoiding silent or music-only intros."""
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    nat, lid_h = _get_lid(cancel=cancel)
    if len(audio) == 0:
        return "en", 0.0
    n_langs = int(nat.lib.tinylid_num_languages(lid_h))
    codes = [nat.lib.tinylid_language(lid_h, i).decode("utf-8") for i in range(n_langs)]
    candidates = ",".join(sorted(LANG_TO_PACK)).encode("utf-8")

    # Extract speech from evenly spaced slices so we never allocate a full-movie speech buffer.
    slice_len = 45 * SAMPLE_RATE
    if len(audio) <= slice_len:
        starts = [0]
    else:
        n_slices = min(16, max(1, len(audio) // slice_len))
        starts = np.linspace(0, len(audio) - slice_len, n_slices).astype(int).tolist()

    parts: list[np.ndarray] = []
    for s0 in starts:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        chunk = np.ascontiguousarray(audio[s0 : s0 + slice_len], dtype=np.float32)
        out = np.empty(len(chunk), dtype=np.float32)
        n_sp = int(
            nat.lib.tinylid_speech(
                lid_h,
                chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                len(chunk),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if n_sp > 0:
            parts.append(out[:n_sp])

    speech = np.concatenate(parts) if parts else np.ascontiguousarray(audio, dtype=np.float32)
    win = 30 * SAMPLE_RATE
    n_win = max(1, min(samples, max(1, len(speech) // win)))
    win_starts = np.linspace(0, max(len(speech) - win, 0), n_win).astype(int)
    scores = np.zeros(n_langs, dtype=np.float64)
    probs = (ctypes.c_float * n_langs)()
    restricted = (ctypes.c_float * n_langs)()
    for s in win_starts:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        seg = np.ascontiguousarray(speech[s : s + win], dtype=np.float32)
        rc = nat.lib.tinylid_predict_parallel(
            lid_h,
            seg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(seg),
            SAMPLE_RATE,
            1,
            probs,
        )
        if rc != 0:
            continue
        nat.lib.tinylid_restrict(lid_h, probs, candidates, restricted)
        for i in range(n_langs):
            scores[i] += float(restricted[i])

    # Only allow languages in LANG_TO_PACK to win.
    best_i, best_score = -1, -1.0
    for i, c in enumerate(codes):
        if _resolve_lang(c) is not None and scores[i] > best_score:
            best_i, best_score = i, float(scores[i])
    if best_i < 0:
        return "en", 0.0
    return codes[best_i], best_score / max(len(win_starts), 1)


# ---------------------------------------------------------------- transcription & cue grouping


def _run_raw(nat: _Native, model_h: int, lang: str, audio: np.ndarray, beam: int = BEAM,
             on_chunk: Callable[[float, list[dict]], None] | None = None) -> list[dict]:  # fmt: skip
    err = ctypes.create_string_buffer(512)
    f = nat.lib.tinyasr_file_new(model_h, lang.encode("utf-8"), beam, err, 512)
    if not f:
        raise SublocError("TinyASR couldn't start transcription.", err.value.decode("utf-8", "replace"))
    words: list[dict] = []
    try:
        buf = np.ascontiguousarray(audio, dtype=np.float32)
        total = max(len(buf), 1)
        step = int(CHUNK_SEC * SAMPLE_RATE)
        for i in range(0, len(buf), step):
            chunk = buf[i : i + step]
            nat.lib.tinyasr_file_push(f, chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(chunk))
            batch: list[dict] = []
            while True:
                res = nat.lib.tinyasr_file_next(f)
                if not res:
                    break
                batch.extend(json.loads(res.decode("utf-8")))
            if batch:
                words.extend(batch)
            if on_chunk is not None:
                pos = float(nat.lib.tinyasr_file_position(f))
                frac = min(1.0, max(pos * SAMPLE_RATE / total, (i + len(chunk)) / total))
                on_chunk(frac, batch)
        nat.lib.tinyasr_file_finish(f)
        tail: list[dict] = []
        while True:
            res = nat.lib.tinyasr_file_next(f)
            if not res:
                break
            tail.extend(json.loads(res.decode("utf-8")))
        if tail:
            words.extend(tail)
        if on_chunk is not None:
            on_chunk(1.0, tail)
    finally:
        nat.lib.tinyasr_file_free(f)
    return words


def words_to_cues(raw_words: list[dict], offset: float = 0.0, lang: str | None = None) -> list[Cue]:
    """Group TinyASR word dicts into rough sentence-level Cues with Word timestamps (for subloc.segment)."""
    from .asr import _is_junk

    if not raw_words:
        return []
    groups: list[list[Word]] = []
    cur: list[Word] = []
    prev_end: float | None = None
    for w in raw_words:
        txt = str(w.get("text", ""))
        if not txt or txt.strip() == "":
            # Paragraph / line break inserted by tinypar ("\n" or "\n\n").
            if cur:
                groups.append(cur)
                cur = []
            prev_end = None
            continue
        start = float(w["start"]) + offset
        end = max(float(w["end"]) + offset, start)
        join = bool(w.get("join", False))
        w_text = txt if (not cur or join) else " " + txt
        if cur and prev_end is not None and (start - prev_end > PAUSE_BREAK):
            groups.append(cur)
            cur = []
            w_text = txt
        cur.append(Word(start=start, end=end, text=w_text, prob=1.0))
        prev_end = end
        if re.search(r"[.!?。？！]$", txt.strip()) and len(cur) >= 3:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    cues: list[Cue] = []
    for g in groups:
        text = "".join(w.text for w in g).strip()
        if _is_junk(text):
            continue
        cues.append(
            Cue(
                id=0,
                start=g[0].start,
                end=g[-1].end,
                text=text,
                source="asr",
                words=g,
                confidence=1.0,
                lang=lang,
            )
        )
    return cues


def transcribe(
    audio: np.ndarray,
    language: str | None = None,
    on_progress: Callable[[float, str, list[Cue]], None] | None = None,
    log: Callable[[str], None] = print,
    cancel: threading.Event | None = None,
) -> tuple[list[Cue], str]:
    """Return (cues, language). Runs on CPU using TinyASR."""
    if language == "mixed":
        raise SublocError("Mixed-language videos need Whisper — switch Speech to Best or Balanced.")
    if dll() is None:
        raise SublocError("TinyASR isn't installed in this build. Switch Speech to Best or Balanced (Whisper).")
    ensure_core(cancel=cancel)
    if not language:
        language, share = detect_language(audio, cancel=cancel)
        log(f"  detected language: {language} ({share:.0%} of samples)")
    code, pack = ensure_pack(language, log=log, cancel=cancel)
    nat, model_h = _get_model(pack, cancel=cancel)
    so_far: list[Cue] = []

    def on_chunk(frac: float, batch: list[dict]) -> None:
        latest = ""
        if batch:
            new_cues = words_to_cues(batch, lang=code)
            so_far.extend(new_cues)
            latest = new_cues[-1].text if new_cues else ""
        if on_progress is not None:
            on_progress(frac, latest, so_far)

    raw_words = _run_raw(nat, model_h, code, audio, beam=BEAM, on_chunk=on_chunk if on_progress else None)
    return words_to_cues(raw_words, lang=code), code


def _transcribe_piece(piece: np.ndarray, language: str, offset: float) -> list[Cue]:
    """Transcribe one padded/amplified uncovered audio slice for the rescue pass."""
    code, pack = ensure_pack(language, log=lambda m: None)
    nat, model_h = _get_model(pack)
    raw = _run_raw(nat, model_h, code, piece, beam=BEAM)
    return words_to_cues(raw, offset=offset, lang=code)


def rescue(
    audio: np.ndarray,
    cues: list[Cue],
    language: str | None,
    speech: list[tuple[float, float]] | None = None,
    should_stop: Callable[[], bool] = lambda: False,
) -> list[Cue]:
    """Listen again, louder, to speech stretches that have no subtitle yet."""
    from .asr import _is_junk, louder, sensitive_speech, uncovered

    if not language or _resolve_lang(language) is None:
        return []
    total = len(audio) / SAMPLE_RATE
    pieces = uncovered(speech if speech is not None else sensitive_speech(audio), cues, total)
    if not pieces:
        return []
    found: list[Cue] = []
    for a, b in pieces:
        if should_stop():
            break
        a0, b0 = max(0.0, a - RESCUE_MARGIN), min(total, b + RESCUE_MARGIN)
        x = louder(audio[int(a0 * SAMPLE_RATE) : int(b0 * SAMPLE_RATE)])
        for c in _transcribe_piece(x, language, a0):
            if _is_junk(c.text) or len(c.text.strip()) < 2:
                continue
            c.end = min(c.end, total)
            found.append(c)
    return found
