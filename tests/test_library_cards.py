"""Tests for smart library grouping (subloc/library.py) and local-first/opt-in posters (subloc/posters.py)."""

import json
import threading

import httpx
import pytest

from subloc import config, library, posters
from subloc.library import (
    Library,
    LibraryEntry,
    SeasonGroup,
    Video,
    _sidecars,
    add_root,
    apply,
    group_library,
    scan_folder,
)

JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRfake"
WEBP_BYTES = b"RIFF\x10\x00\x00\x00WEBPVP8 fake"


def touch(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture(autouse=True)
def isolated_data_and_no_probe(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(config, "data_dir", lambda: data)
    monkeypatch.setattr(library, "data_dir", lambda: data)
    monkeypatch.setattr(
        library,
        "read_tracks",
        lambda v: (
            setattr(v, "inner", []),
            setattr(v, "inner_text", False),
            setattr(v, "probed", f"{v.size}:{v.mtime}"),
        ),
    )
    return data


def test_sidecars_recognize_tagged_subloc_srt():
    sc = _sidecars(["Ep 01.ar.subloc.srt", "Ep 01.en.forced.ass", "Ep 02.ar.srt"])
    assert "ar" in sc["ep 01"]
    assert "en" in sc["ep 01"]
    assert "ar" in sc["ep 02"]


def test_group_library_nested_flat_movies_and_counts(tmp_path):
    root = tmp_path / "Media"

    # Nested series with seasons + direct bonus video + local poster
    bb = root / "Breaking Bad"
    touch(bb / "poster.jpg", JPEG_BYTES)
    touch(bb / "Season 1" / "Ep 1.mkv")
    touch(bb / "Season 1" / "Ep 1.ar.subloc.srt")
    touch(bb / "Season 1" / "Ep 2.mkv")
    touch(bb / "Season 2" / "Ep 1.mkv")
    touch(bb / "Season 10" / "Ep 1.mkv")
    touch(bb / "Bonus.mkv")

    # Flat series (2+ direct videos in a subfolder)
    anime = root / "Frieren"
    touch(anime / "Ep 10.mkv")
    touch(anime / "Ep 2.mkv")
    touch(anime / "Ep 2.ar.srt")

    # Movie in its own subfolder
    inc = root / "Inception (2010)"
    touch(inc / "Inception.mkv")
    touch(inc / "Inception.ar.srt")
    touch(inc / "cover.png", PNG_BYTES)

    # Loose movies directly inside root (shared root should NOT borrow root poster.jpg)
    touch(root / "poster.jpg", JPEG_BYTES)
    touch(root / "Alpha Film.mkv")
    touch(root / "Alpha Film-poster.webp", WEBP_BYTES)
    touch(root / "Beta Film.mkv")

    lib = Library()
    add_root(lib, root)
    apply(lib, scan_folder(str(root), lib))
    entries = group_library(lib, "ar")

    by_title = {e.title: e for e in entries}
    assert list(by_title) == ["Alpha Film", "Beta Film", "Breaking Bad", "Frieren", "Inception (2010)"]

    # Nested series
    bb_e = by_title["Breaking Bad"]
    assert bb_e.kind == "series"
    assert [s.name for s in bb_e.seasons] == ["Season 1", "Season 2", "Season 10", "Specials"]
    assert bb_e.total_count == 5
    assert bb_e.done_count("ar") == 1
    assert bb_e.missing_count("ar") == 4
    assert bb_e.partial_count("ar") == 0
    assert bb_e.status("ar") == "partial"
    assert bb_e.seasons[0].done_count("ar") == 1
    assert bb_e.seasons[0].total_count == 2
    assert bb_e.local_poster.endswith("poster.jpg")

    # Flat series
    fr_e = by_title["Frieren"]
    assert fr_e.kind == "series"
    assert len(fr_e.seasons) == 1
    assert fr_e.seasons[0].name == ""
    assert [v.name for v in fr_e.videos] == ["Ep 2.mkv", "Ep 10.mkv"]
    assert fr_e.done_count("ar") == 1
    assert fr_e.status("ar") == "partial"

    # Subfolder movie
    inc_e = by_title["Inception (2010)"]
    assert inc_e.kind == "movie"
    assert inc_e.seasons == []
    assert inc_e.total_count == 1
    assert inc_e.status("ar") == "done"
    assert inc_e.missing_count("ar") == 0
    assert inc_e.local_poster.endswith("cover.png")

    # Loose movies in shared root
    alpha = by_title["Alpha Film"]
    beta = by_title["Beta Film"]
    assert alpha.kind == "movie" and alpha.local_poster.endswith("Alpha Film-poster.webp")
    assert beta.kind == "movie" and beta.local_poster == ""
    assert alpha.status("ar") == "none"


def test_group_library_single_show_root_detected_via_season_names(tmp_path):
    show_root = tmp_path / "My Show"
    touch(show_root / "Season 1" / "Ep 1.mkv")
    touch(show_root / "Season 2" / "Ep 1.mkv")
    touch(show_root / "الموسم 3" / "Ep 1.mkv")
    touch(show_root / "OVA" / "ova1.mkv")
    touch(show_root / "s04" / "ep1.mkv")
    touch(show_root / "Specials" / "sp1.mkv")
    touch(show_root / "folder.jpg", JPEG_BYTES)

    lib = Library()
    add_root(lib, show_root)
    apply(lib, scan_folder(str(show_root), lib))
    entries = group_library(lib, "ar")

    assert len(entries) == 1
    e = entries[0]
    assert e.kind == "series"
    assert e.title == "My Show"
    assert e.total_count == 6
    assert e.local_poster.endswith("folder.jpg")


def test_season_and_entry_partial_status():
    v1 = Video(path="a.mkv", lines=10, translated=4, target="ar")
    v2 = Video(path="b.mkv", lines=0, translated=0, target=None)
    s = SeasonGroup(name="Season 1", path="p", videos=[v1, v2])
    assert s.done_count("ar") == 0 and s.partial_count("ar") == 1 and s.total_count == 2
    e = LibraryEntry(id="1", title="Show", kind="series", folder="p", seasons=[s], videos=[v1, v2])
    assert e.status("ar") == "partial" and e.missing_count("ar") == 2 and e.partial_count("ar") == 1


def test_find_local_poster_priority_and_case_insensitivity(tmp_path):
    assert posters.find_local_poster(tmp_path / "does-not-exist") is None
    touch(tmp_path / "thumb.jpg", JPEG_BYTES)
    touch(tmp_path / "Cover.PNG", PNG_BYTES)
    assert posters.find_local_poster(tmp_path) == tmp_path / "Cover.PNG"
    touch(tmp_path / "POSTER.webp", WEBP_BYTES)
    assert posters.find_local_poster(tmp_path) == tmp_path / "POSTER.webp"
    video = tmp_path / "My Movie.mkv"
    touch(tmp_path / "my movie-poster.jpg", JPEG_BYTES)
    assert posters.find_local_poster(tmp_path, video) == tmp_path / "my movie-poster.jpg"
    touch(tmp_path / "My Movie.png", PNG_BYTES)
    assert posters.find_local_poster(tmp_path, video) == tmp_path / "My Movie.png"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[SubsPlease] Frieren - Beyond Journey's End (1080p) [ABC12345]", "Frieren - Beyond Journey's End"),
        ("Inception (2010)", "Inception"),
        ("Inception.2010.1080p.BluRay.x264.AAC", "Inception"),
        ("Breaking_Bad_S01_2160p_WEB-DL_HEVC_10bit_FLAC_REMUX", "Breaking Bad S01"),
        ("1917 (2019)", "1917"),
        ("1917", "1917"),
    ],
)
def test_clean_media_title(raw, expected):
    assert posters.clean_media_title(raw) == expected


_REAL_HTTPX_CLIENT = httpx.Client


def _mock_client(handler):
    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_HTTPX_CLIENT(*args, **kwargs)

    return factory


def test_fetch_poster_series_tvmaze_and_cache(monkeypatch):
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        if "tvmaze.com" in req.url.host:
            return httpx.Response(
                200,
                json={"name": "Breaking Bad", "image": {"original": "https://img.example/bb.jpg"}},
            )
        if "img.example" in req.url.host:
            return httpx.Response(200, content=JPEG_BYTES, headers={"content-type": "image/jpeg"})
        return httpx.Response(404)

    monkeypatch.setattr(posters.httpx, "Client", _mock_client(handler))
    assert posters.cached_poster("Breaking Bad (2008)", "series") is None

    dest = posters.fetch_poster("Breaking Bad (2008)", "series")
    assert dest is not None and dest.exists() and dest.suffix == ".jpg"
    assert dest.read_bytes() == JPEG_BYTES
    assert len(calls) == 2

    # Second call returns cached poster without touching HTTP
    calls.clear()
    again = posters.fetch_poster("Breaking.Bad.1080p", "series")
    assert again == dest and calls == []


def test_fetch_poster_series_fallback_to_anilist_and_itunes(monkeypatch):
    def handler_anilist(req: httpx.Request) -> httpx.Response:
        if "tvmaze.com" in req.url.host:
            return httpx.Response(404)
        if "graphql.anilist.co" in req.url.host:
            payload = json.loads(req.content)
            assert payload["variables"]["q"] == "Frieren"
            return httpx.Response(
                200,
                json={
                    "data": {
                        "Page": {
                            "media": [
                                {
                                    "title": {
                                        "romaji": "Sousou no Frieren",
                                        "english": "Frieren: Beyond Journey's End",
                                        "native": "葬送のフリーレン",
                                    },
                                    "synonyms": ["Frieren"],
                                    "coverImage": {"extraLarge": "https://img.example/fr.png"},
                                }
                            ]
                        }
                    }
                },
            )
        if "img.example" in req.url.host:
            return httpx.Response(200, content=PNG_BYTES, headers={"content-type": "image/png"})
        return httpx.Response(404)

    monkeypatch.setattr(posters.httpx, "Client", _mock_client(handler_anilist))
    p = posters.fetch_poster("[SubsPlease] Frieren (1080p)", "series")
    assert p is not None and p.suffix == ".png"

    # Movie tries iTunes first (limit=5), matches by trackName, and upgrades artwork URL to 600x600bb
    seen_img_url = []
    seen_itunes_params = []

    def handler_itunes(req: httpx.Request) -> httpx.Response:
        if "itunes.apple.com" in req.url.host:
            seen_itunes_params.append(dict(req.url.params))
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "trackName": "Unrelated Documentary",
                            "artworkUrl100": "https://img.example/bad/100x100bb.jpg",
                        },
                        {"trackName": "Inception", "artworkUrl100": "https://img.example/100x100bb.jpg"},
                    ]
                },
            )
        if "img.example" in req.url.host:
            seen_img_url.append(str(req.url))
            return httpx.Response(200, content=WEBP_BYTES, headers={"content-type": "application/octet-stream"})
        return httpx.Response(404)

    monkeypatch.setattr(posters.httpx, "Client", _mock_client(handler_itunes))
    mp = posters.fetch_poster("Inception (2010)", "movie")
    assert mp is not None and mp.suffix == ".webp"
    assert seen_img_url == ["https://img.example/600x600bb.jpg"]
    assert seen_itunes_params[0]["limit"] == "5"


def test_fetch_poster_rejects_non_image_and_respects_cancel(monkeypatch):
    def bad_handler(req: httpx.Request) -> httpx.Response:
        if "tvmaze.com" in req.url.host:
            return httpx.Response(
                200, json={"name": "Unknown Show", "image": {"original": "https://img.example/notimg"}}
            )
        if "img.example" in req.url.host:
            return httpx.Response(200, content=b"<html>error</html>", headers={"content-type": "text/html"})
        return httpx.Response(500)

    monkeypatch.setattr(posters.httpx, "Client", _mock_client(bad_handler))
    assert posters.fetch_poster("Unknown Show", "series") is None

    # Cancel prevents network access completely
    cancel = threading.Event()
    cancel.set()
    monkeypatch.setattr(posters.httpx, "Client", lambda *a, **k: pytest.fail("should not make network call"))
    assert posters.fetch_poster("Other Show", "series", cancel=cancel) is None


def test_poster_search_candidates_dash_separators_hyphens_and_noise():
    dex = posters.poster_search_candidates("Dexter - Resurrection")
    assert dex[0] == "Dexter Resurrection"
    assert "Dexter: Resurrection" in dex
    assert "Dexter - Resurrection" in dex

    # En-dash and em-dash separators also normalize to space & colon forms
    for sep in ("–", "—"):
        cands = posters.poster_search_candidates(f"Dexter {sep} Resurrection")
        assert cands[0] == "Dexter Resurrection"
        assert "Dexter: Resurrection" in cands

    # Intra-word hyphens preserved, year & release tags stripped
    spidey = posters.poster_search_candidates("Spider-Man - Across the Spider-Verse (2023) [1080p]")
    assert spidey[0] == "Spider-Man Across the Spider-Verse"
    assert "Spider-Man: Across the Spider-Verse" in spidey
    assert all("2023" not in c and "1080p" not in c for c in spidey)

    # Trailing season/edition noise stripped cleanly
    assert posters.poster_search_candidates("The Office (2005) S01-S09 Complete Series Dual Audio") == ["The Office"]
    assert posters.poster_search_candidates("Blade Runner (1982) Director's Cut Remastered") == ["Blade Runner"]
    assert posters.poster_search_candidates("Breaking_Bad_S01_2160p_WEB-DL_HEVC_10bit_FLAC_REMUX") == ["Breaking Bad"]
    assert posters.poster_search_candidates("Sci-Fi Anthology Season 1 Uncut") == ["Sci-Fi Anthology"]

    # Punctuation-normalized form (& -> and, strips punctuation)
    lo = posters.poster_search_candidates("Law & Order - Special Victims Unit")
    assert "Law & Order Special Victims Unit" in lo
    assert "Law & Order: Special Victims Unit" in lo
    assert "Law and Order Special Victims Unit" in lo


def test_title_matches_relevance_scoring():
    assert posters._title_matches("Dexter Resurrection", "Dexter: Resurrection") == 1.0
    assert posters._title_matches("The Office", "Office") == 1.0
    assert posters._title_matches("Spider-Man Across the Spider-Verse", "Spider-Man: Across the Spider-Verse") == 1.0
    assert posters._title_matches("Frieren Beyond Journeys End", "Frieren: Beyond Journey's End") == 1.0
    assert posters._title_matches("Dexter Resurrection", "Dexter: Resurrection, Season 1") >= 0.6

    # Reject unrelated titles and wrong spin-offs
    assert posters._title_matches("Dexter Resurrection", "Dexter") < 0.6
    assert posters._title_matches("Dexter Resurrection", "Dexter: New Blood") < 0.6
    assert posters._title_matches("Dexter Resurrection", "Resurrection of the Demon King") < 0.6
    assert posters._title_matches("Breaking Bad", "Breaking Point") < 0.6


def test_tvmaze_fuzzy_search_resolves_dexter_resurrection(monkeypatch):
    seen_paths = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append((req.url.path, req.url.params.get("q")))
        if req.url.path == "/singlesearch/shows":
            # Simulate singlesearch returning the wrong parent show "Dexter" instead of "Dexter: Resurrection"
            return httpx.Response(200, json={"name": "Dexter", "image": {"original": "https://img.example/old.jpg"}})
        if req.url.path == "/search/shows":
            return httpx.Response(
                200,
                json=[
                    {"score": 0.9, "show": {"name": "Dexter", "image": {"original": "https://img.example/old.jpg"}}},
                    {
                        "score": 0.85,
                        "show": {
                            "name": "Dexter: Resurrection",
                            "image": {"original": "https://img.example/dexter_resurrection.jpg"},
                        },
                    },
                ],
            )
        if str(req.url) == "https://img.example/dexter_resurrection.jpg":
            return httpx.Response(200, content=JPEG_BYTES, headers={"content-type": "image/jpeg"})
        return httpx.Response(404)

    monkeypatch.setattr(posters.httpx, "Client", _mock_client(handler))
    hit = posters.fetch_poster("Dexter - Resurrection", "series")
    assert hit is not None and hit.exists()
    assert hit.read_bytes() == JPEG_BYTES
    assert any(p == "/search/shows" and q == "Dexter Resurrection" for p, q in seen_paths)


def test_anilist_rejects_unrelated_western_show_hits(monkeypatch):
    def handler(req: httpx.Request) -> httpx.Response:
        if "tvmaze.com" in req.url.host:
            return httpx.Response(404)
        if "graphql.anilist.co" in req.url.host:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "Page": {
                            "media": [
                                {
                                    "title": {
                                        "romaji": "Maou no Fukkatsu",
                                        "english": "Resurrection of the Demon King",
                                        "native": "魔王の復活",
                                    },
                                    "synonyms": [],
                                    "coverImage": {"extraLarge": "https://img.example/wrong_anime.jpg"},
                                }
                            ]
                        }
                    }
                },
            )
        if "itunes.apple.com" in req.url.host:
            return httpx.Response(200, json={"results": []})
        return httpx.Response(404)

    monkeypatch.setattr(posters.httpx, "Client", _mock_client(handler))
    assert posters.fetch_poster("Dexter - Resurrection", "series") is None


def test_cached_poster_finds_legacy_key_files():
    # Pre-seed a poster saved under the old clean_media_title key (with " - ")
    legacy_key = posters._legacy_cache_key("Dexter - Resurrection", "series")
    assert legacy_key != posters._cache_key("Dexter - Resurrection", "series")
    pdir = posters.posters_dir()
    legacy_file = touch(pdir / f"{legacy_key}.jpg", JPEG_BYTES)
    assert posters.cached_poster("Dexter - Resurrection", "series") == legacy_file
