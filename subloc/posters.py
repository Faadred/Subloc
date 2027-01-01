"""Local-first and opt-in online poster lookup for the Library."""

import hashlib
import os
import re
import threading
import unicodedata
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

_NOISE_CORE = (
    r"(?:complete\s+(?:series|season|collection)|complete"
    r"|season\s+\d+(?:\s*[-–—]\s*(?:season\s+)?\d+)?"
    r"|s\d{1,2}(?:\s*[-–—]\s*s?\d{1,2})?"
    r"|dual\s+audio|multi\s+audio|subbed|dubbed|uncut|unrated"
    r"|extended(?:\s+(?:cut|edition))?|director'?s\s+cut|remastered"
    r"|theatrical(?:\s+(?:cut|edition))?|special\s+edition|final\s+cut)"
)
_PAREN_NOISE_RE = re.compile(rf"\(\s*{_NOISE_CORE}\s*\)", re.IGNORECASE)
_TRAIL_NOISE_RE = re.compile(rf"(?:[\s\-–—:|/,]+){_NOISE_CORE}\s*$", re.IGNORECASE)
_DASH_SEP_RE = re.compile(r"\s+[-–—]\s+")
_SEP_RE = re.compile(r"\s+[-–—:|/]\s+")
_PUNCT_STRIP_RE = re.compile(r"[:'’!?,]")
_TOKEN_RE = re.compile(r"[^\W_]+")
_ARTICLES = frozenset({"the", "a", "an"})
_MATCH_THRESHOLD = 0.6

_USER_AGENT = "Subloc"
_TIMEOUT = 8.0

_ANILIST_SERIES_QUERY = (
    "query ($q: String) { Page(perPage: 5) { media(search: $q, type: ANIME) { "
    "title { romaji english native } synonyms coverImage { extraLarge large } } } }"
)
_ANILIST_MOVIE_QUERY = (
    "query ($q: String) { Page(perPage: 5) { media(search: $q, type: ANIME, format: MOVIE) { "
    "title { romaji english native } synonyms coverImage { extraLarge large } } } }"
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


def _strip_search_noise(text: str) -> str:
    """Strip trailing season/edition/year noise from a display title without emptying it."""
    cur = text.strip()
    for _ in range(6):
        prev = cur
        for rx in (_PAREN_NOISE_RE, _TRAIL_NOISE_RE, _YEAR_PAREN_RE, _YEAR_TRAIL_RE):
            nxt = rx.sub(" ", cur)
            nxt = re.sub(r"\(\s*\)", " ", nxt)
            nxt = re.sub(r"\s+", " ", nxt).strip(" -–—_:|/,")
            if nxt:
                cur = nxt
        if cur == prev:
            break
    return cur


def poster_search_candidates(raw: str) -> list[str]:
    """Produce a deduplicated ordered list of search queries for online poster lookup.

    Handles Windows colon-to-dash substitutions (e.g. ``Dexter - Resurrection``) while
    preserving intra-word hyphens (e.g. ``Spider-Man``, ``Sci-Fi``).
    """
    base = clean_media_title(raw)
    if not base:
        return []
    cleaned = _strip_search_noise(base) or base

    out: list[str] = []
    seen: set[str] = set()

    def add(cand: str) -> None:
        norm = re.sub(r"\s+", " ", cand).strip()
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            out.append(norm)

    # 1. Separator-to-space form: "Dexter - Resurrection" -> "Dexter Resurrection"
    space_form = _SEP_RE.sub(" ", cleaned)
    add(space_form)

    # 2. Colon form when a spaced dash separator was present: "Dexter: Resurrection"
    if _DASH_SEP_RE.search(cleaned):
        colon_form = _DASH_SEP_RE.sub(": ", cleaned, count=1)
        colon_form = _SEP_RE.sub(" ", colon_form)
        add(colon_form)

    # 3. Punctuation-normalized form
    punct_form = _PUNCT_STRIP_RE.sub("", space_form.replace("&", " and "))
    add(punct_form)

    # 4. Cleaned original if distinct
    add(cleaned)

    return out


def _norm_tokens(text: str) -> list[str]:
    """Normalize a title into lowercase alphanumeric tokens, dropping leading articles."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    stripped = stripped.replace("&", " and ").replace("'", "").replace("\u2019", "").lower()
    tokens = _TOKEN_RE.findall(stripped)
    if len(tokens) > 1 and tokens[0] in _ARTICLES:
        tokens = tokens[1:]
    return tokens


def _title_matches(query: str, candidate: str) -> float:
    """Return a 0.0..1.0 token-overlap relevance score between query and a provider title."""
    qt = _norm_tokens(query)
    ct = _norm_tokens(candidate)
    if not qt or not ct:
        return 0.0
    if qt == ct:
        return 1.0
    qs, cs = set(qt), set(ct)
    inter = qs & cs
    if not inter:
        return 0.0
    recall = len(inter) / len(qs)
    precision = len(inter) / len(cs)
    f1 = 2.0 * recall * precision / (recall + precision)
    if len(ct) >= len(qt) and ct[: len(qt)] == qt:
        if len(qt) == 1 and len(qt[0]) <= 4 and len(ct) > 2:
            return f1
        return 0.6 + 0.35 * (len(qt) / len(ct))
    if qs <= cs:
        if len(qt) == 1 and len(qt[0]) < 4:
            return min(0.4, f1)
        if len(qt) == 1 and len(qt[0]) >= 5:
            return max(f1, 0.65)
        return 0.65 + 0.3 * precision
    return 0.5 * recall + 0.5 * f1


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


def _legacy_cache_key(title: str, kind: str) -> str:
    return hashlib.sha1(f"{kind}:{clean_media_title(title).lower()}".encode()).hexdigest()


def _cache_key(title: str, kind: str) -> str:
    cands = poster_search_candidates(title)
    norm = (cands[0] if cands else clean_media_title(title)).lower()
    return hashlib.sha1(f"{kind}:{norm}".encode()).hexdigest()


def cached_poster(title: str, kind: str) -> Path | None:
    """Return the cached poster path for `(title, kind)` if already downloaded."""
    base = posters_dir()
    primary = _cache_key(title, kind)
    legacy = _legacy_cache_key(title, kind)
    keys = (primary,) if primary == legacy else (primary, legacy)
    for key in keys:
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


def _tvmaze_url(client: httpx.Client, q: str, cancel: threading.Event | None = None) -> str | None:
    r = client.get("https://api.tvmaze.com/singlesearch/shows", params={"q": q})
    if r.status_code == 200:
        data = r.json()
        if isinstance(data, dict):
            img = data.get("image")
            name = str(data.get("name") or "")
            url = str(img.get("original") or img.get("medium") or "") if isinstance(img, dict) else ""
            if url and name and _title_matches(q, name) >= _MATCH_THRESHOLD:
                return url

    if cancel is not None and cancel.is_set():
        return None

    r2 = client.get("https://api.tvmaze.com/search/shows", params={"q": q})
    if r2.status_code != 200:
        return None
    items = r2.json()
    if not isinstance(items, list):
        return None
    best_url: str | None = None
    best_score = 0.0
    for item in items:
        if not isinstance(item, dict):
            continue
        show = item.get("show")
        if not isinstance(show, dict):
            continue
        img = show.get("image")
        if not isinstance(img, dict):
            continue
        url = str(img.get("original") or img.get("medium") or "")
        if not url:
            continue
        name = str(show.get("name") or "")
        score = _title_matches(q, name)
        if score >= _MATCH_THRESHOLD and score > best_score:
            best_score = score
            best_url = url
    return best_url


def _anilist_url(client: httpx.Client, q: str, movie: bool = False) -> str | None:
    query = _ANILIST_MOVIE_QUERY if movie else _ANILIST_SERIES_QUERY
    r = client.post("https://graphql.anilist.co", json={"query": query, "variables": {"q": q}})
    if r.status_code != 200:
        return None
    data = r.json()
    if not isinstance(data, dict):
        return None
    media_list = ((data.get("data") or {}).get("Page") or {}).get("media")
    if not isinstance(media_list, list):
        return None
    best_url: str | None = None
    best_score = 0.0
    for media in media_list:
        if not isinstance(media, dict):
            continue
        cover = media.get("coverImage")
        if not isinstance(cover, dict):
            continue
        url = str(cover.get("extraLarge") or cover.get("large") or "")
        if not url:
            continue
        titles: list[str] = []
        title_obj = media.get("title")
        if isinstance(title_obj, dict):
            for k in ("english", "romaji", "native"):
                v = title_obj.get(k)
                if isinstance(v, str) and v.strip():
                    titles.append(v)
        syns = media.get("synonyms")
        if isinstance(syns, list):
            titles.extend(s for s in syns if isinstance(s, str) and s.strip())
        score = max((_title_matches(q, t) for t in titles), default=0.0)
        if score >= _MATCH_THRESHOLD and score > best_score:
            best_score = score
            best_url = url
    return best_url


def _itunes_url(client: httpx.Client, q: str, media: str) -> str | None:
    r = client.get("https://itunes.apple.com/search", params={"term": q, "media": media, "limit": 5})
    if r.status_code != 200:
        return None
    data = r.json()
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list) or not results:
        return None
    best_url: str | None = None
    best_score = 0.0
    for item in results:
        if not isinstance(item, dict):
            continue
        art = item.get("artworkUrl100")
        if not isinstance(art, str) or not art:
            continue
        names = [str(item[k]) for k in ("trackName", "collectionName", "artistName") if item.get(k)]
        score = max((_title_matches(q, n) for n in names), default=0.0)
        if score >= _MATCH_THRESHOLD and score > best_score:
            best_score = score
            best_url = art.replace("100x100bb", "600x600bb")
    return best_url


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
    candidates = poster_search_candidates(title)[:3]
    if not candidates or (cancel is not None and cancel.is_set()):
        return None

    key = _cache_key(title, kind)
    providers: tuple[Callable[[httpx.Client, str], str | None], ...]
    if kind == "series":
        providers = (
            lambda c, q: _tvmaze_url(c, q, cancel=cancel),
            lambda c, q: _anilist_url(c, q, movie=False),
            lambda c, q: _itunes_url(c, q, "tvShow"),
        )
    else:
        providers = (
            lambda c, q: _itunes_url(c, q, "movie"),
            lambda c, q: _anilist_url(c, q, movie=True),
        )

    try:
        with httpx.Client(timeout=_TIMEOUT, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
            for lookup in providers:
                for cand in candidates:
                    if cancel is not None and cancel.is_set():
                        return None
                    try:
                        url = lookup(client, cand)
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
