"""Local-first and opt-in online poster lookup for the Library."""

import hashlib
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path

import httpx

from . import config

POSTER_EXT = (".jpg", ".jpeg", ".png", ".webp")
POSTER_NAMES = ("poster", "folder", "cover", "fanart", "show", "thumb")

_TECH_RE = re.compile(
    r"\b(?:2160p|1080p|720p|480p|4k|uhd|blu-?ray|bdrip|brrip|web-?dl|webrip|hdtv|dvdrip"
    r"|x264|x265|h\.?264|h\.?265|hevc|av1|10bit|8bit|aac|ac3|eac3|dts|flac|opus|remux"
    r"|hdr10\+?|hdr|proper|repack)\b",
    re.IGNORECASE,
)
_BRACKET_RE = re.compile(r"\[[^\]]*\]")
_PAREN_TECH_RE = re.compile(
    r"\([^)]*\b(?:2160p|1080p|720p|480p|4k|uhd|blu-?ray|web-?dl|webrip|x264|x265|hevc|10bit|aac|flac|remux)\b[^)]*\)",
    re.IGNORECASE,
)
_YEAR_PAREN_RE = re.compile(r"\((?:19|20)\d{2}\)\s*$")
_YEAR_TRAIL_RE = re.compile(r"\s+(?:19|20)\d{2}$")
_USER_AGENT = "Subloc"
_TIMEOUT = 8.0

_ANILIST_SERIES_QUERY = "query ($q: String) { Media(search: $q, type: ANIME) { coverImage { extraLarge large } } }"
_ANILIST_MOVIE_QUERY = (
    "query ($q: String) { Media(search: $q, type: ANIME, format: MOVIE) { coverImage { extraLarge large } } }"
)


def posters_dir() -> Path:
    return config.data_dir() / "library_posters"


def clean_media_title(raw: str) -> str:
    """Clean a folder or file name into a neat media title for display/search."""
    text = _BRACKET_RE.sub(" ", raw)
    text = _PAREN_TECH_RE.sub(" ", text)
    text = text.replace(".", " ").replace("_", " ")
    text = _TECH_RE.sub(" ", text)
    text = re.sub(r"\(\s*\)", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" -_:")
    without_year = _YEAR_PAREN_RE.sub("", text).strip(" -_:")
    if without_year:
        text = without_year
    else:
        return raw.strip()
    without_year = _YEAR_TRAIL_RE.sub("", text).strip(" -_:")
    if without_year:
        text = without_year
    return re.sub(r"\s+", " ", text).strip() or raw.strip()


def find_local_poster(folder: Path, video: Path | None = None) -> Path | None:
    """Find a poster image already sitting on disk (never touches the network)."""
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return None
    files: dict[str, Path] = {}
    for entry in entries:
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        lower = entry.name.lower()
        stem, ext = os.path.splitext(lower)
        if ext in POSTER_EXT:
            files.setdefault(f"{stem}{ext}", Path(entry.path))

    stems: list[str] = []
    if video is not None:
        vstem = video.stem.lower()
        stems += [vstem, f"{vstem}-poster"]
    stems.extend(POSTER_NAMES)

    for stem in stems:
        for ext in POSTER_EXT:
            hit = files.get(f"{stem}{ext}")
            if hit is not None:
                return hit
    return None


def _cache_key(title: str, kind: str) -> str:
    return hashlib.sha1(f"{kind}:{clean_media_title(title).lower()}".encode()).hexdigest()


def cached_poster(title: str, kind: str) -> Path | None:
    """Return the cached poster path for `(title, kind)` if already downloaded."""
    key = _cache_key(title, kind)
    base = posters_dir()
    for ext in POSTER_EXT:
        candidate = base / f"{key}{ext}"
        try:
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
        except OSError:
            continue
    return None


def _sniff_image_ext(data: bytes, content_type: str) -> str | None:
    if not data:
        return None
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    ct = content_type.lower()
    if ct.startswith("image/"):
        if "png" in ct:
            return ".png"
        if "webp" in ct:
            return ".webp"
        return ".jpg"
    return None


def _tvmaze_url(client: httpx.Client, q: str) -> str | None:
    r = client.get("https://api.tvmaze.com/singlesearch/shows", params={"q": q})
    if r.status_code != 200:
        return None
    data = r.json()
    img = data.get("image") if isinstance(data, dict) else None
    if not isinstance(img, dict):
        return None
    return str(img.get("original") or img.get("medium") or "") or None


def _anilist_url(client: httpx.Client, q: str, movie: bool = False) -> str | None:
    query = _ANILIST_MOVIE_QUERY if movie else _ANILIST_SERIES_QUERY
    r = client.post("https://graphql.anilist.co", json={"query": query, "variables": {"q": q}})
    if r.status_code != 200:
        return None
    data = r.json()
    media = ((data.get("data") or {}).get("Media") if isinstance(data, dict) else None) or None
    cover = media.get("coverImage") if isinstance(media, dict) else None
    if not isinstance(cover, dict):
        return None
    return str(cover.get("extraLarge") or cover.get("large") or "") or None


def _itunes_url(client: httpx.Client, q: str, media: str) -> str | None:
    r = client.get("https://itunes.apple.com/search", params={"term": q, "media": media, "limit": 1})
    if r.status_code != 200:
        return None
    data = r.json()
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list) or not results:
        return None
    art = results[0].get("artworkUrl100") if isinstance(results[0], dict) else None
    if not isinstance(art, str) or not art:
        return None
    return art.replace("100x100bb", "600x600bb")


def _download_image(client: httpx.Client, url: str, key: str) -> Path | None:
    r = client.get(url)
    if r.status_code != 200 or not r.content:
        return None
    ext = _sniff_image_ext(r.content, r.headers.get("content-type", ""))
    if ext is None:
        return None
    base = posters_dir()
    base.mkdir(parents=True, exist_ok=True)
    dest = base / f"{key}{ext}"
    tmp = dest.with_suffix(f"{ext}.tmp")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return dest


def fetch_poster(title: str, kind: str, cancel: threading.Event | None = None) -> Path | None:
    """Opt-in online poster lookup via keyless public APIs with local caching."""
    hit = cached_poster(title, kind)
    if hit is not None:
        return hit
    q = clean_media_title(title)
    if not q or (cancel is not None and cancel.is_set()):
        return None

    key = _cache_key(title, kind)
    providers: tuple[Callable[[httpx.Client], str | None], ...]
    if kind == "series":
        providers = (
            lambda c: _tvmaze_url(c, q),
            lambda c: _anilist_url(c, q, movie=False),
            lambda c: _itunes_url(c, q, "tvShow"),
        )
    else:
        providers = (
            lambda c: _itunes_url(c, q, "movie"),
            lambda c: _anilist_url(c, q, movie=True),
        )

    try:
        with httpx.Client(timeout=_TIMEOUT, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
            for lookup in providers:
                if cancel is not None and cancel.is_set():
                    return None
                try:
                    url = lookup(client)
                    if not url or (cancel is not None and cancel.is_set()):
                        continue
                    saved = _download_image(client, url, key)
                    if saved is not None:
                        return saved
                except Exception:
                    continue
    except Exception:
        return None
    return None
