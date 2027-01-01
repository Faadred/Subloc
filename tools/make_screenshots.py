"""Regenerate the README screenshots from a synthetic demo (generated video, invented dialogue).

    .venv/Scripts/python tools/make_screenshots.py

No real video is used, so screenshots never contain anyone's media. Needs ffmpeg; no translator needed
(the demo project already has its translations). Writes docs/screenshots/*.png.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"

LINES = [
    ("Where are you going at this hour?", "إلى أين تذهب في هذا الوقت؟"),
    ("I just needed some air.", "كنت أحتاج فقط إلى بعض الهواء."),
    ("Then why is your bag packed?", "إذًا لماذا حزمت حقيبتك؟"),
    ("I never said I was leaving tonight.", "لم أقل إنني سأرحل الليلة."),
    ("And tomorrow?", "وماذا عن الغد؟"),
    ("I don't know.", "لا أعرف."),
    ("Jihoon, look at me.", "جيهون، انظر إليّ."),
    ("What will Mom do if you leave?", "وماذا ستفعل أمي إن رحلت؟"),
    ("Did you tell Seoyeon?", "هل أخبرت سويون؟"),
    ("Not yet. I'll call her from Busan.", "ليس بعد. سأتصل بها من بوسان."),
    ("I'll wait for you at the Han River bridge.", "سأنتظرك عند جسر نهر هان."),
    ("Don't be late this time.", "لا تتأخر هذه المرة."),
]


def make_demo(folder: Path) -> Path:
    from subloc.glossary import Glossary, Term
    from subloc.media import _bin
    from subloc.models import Cue, Project

    video = folder / "The Long Road - Episode 3.mkv"
    subprocess.run([_bin("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
                    "gradients=s=1920x1080:c0=0x3c4a55:c1=0x1a1e23:c2=0x4a3f36:n=3:speed=0.01:d=480",
                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "480", "-c:v", "libx264",
                    "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video)], check=True)  # fmt: skip
    cues, t = [], 8.0
    for i, (en, ar) in enumerate(LINES * 4, 1):
        cues.append(Cue(id=i, start=t, end=t + 2.8, text=en, translation=ar, source="subs"))
        t += 9.5
    Project(video=str(video), language="en", cues=cues, target_language="ar").save(
        video.with_name(video.stem + ".subloc.json")
    )
    Glossary("ar", [Term("Jihoon", "جيهون"), Term("Seoyeon", "سويون"), Term("Busan", "بوسان", "place"),
                    Term("Han River", "نهر هان", "place")]).save(folder / "subloc.glossary.json")  # fmt: skip
    return video


def make_recent(folder: Path, main_video: Path) -> None:
    """Invented earlier projects for the Home list, in every state. The list lives in the temp folder, so the
    developer's own recent.json (and its thumbnails) never appears in a screenshot."""
    import time

    import subloc.ui.pages as pages
    from subloc import recent
    from subloc.media import _bin
    from subloc.models import Cue, Project

    data = folder / "data"
    recent.data_dir = lambda: data  # type: ignore[assignment]
    # Show tidy library folders instead of the temp folder (whose path holds the developer's user name).
    pages.folder_label = lambda v: "D:\\Series\\" + v.stem.split(" - ")[0] if " - " in v.stem else "D:\\Videos"
    demos = [  # name, colours, translated share (None = no project yet), opened hours ago
        ("The Long Road - Episode 4.mkv", "0x2f3d4a:c1=0x101418:c2=0x5a4632", 0.4, 0.3),
        ("Night Market - Episode 1.mkv", "0x4a2f3a:c1=0x16101a:c2=0x2f4a46", 0.0, 26),
        ("Summer Lecture.mp4", "0x3a4a2f:c1=0x141810:c2=0x46324a", None, 75),
    ]
    items: list = []
    for name, colours, share, hours in demos:
        v = folder / name
        subprocess.run([_bin("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"gradients=s=1280x720:c0={colours}:n=3:speed=0.02:d=40", "-t", "40", "-c:v", "libx264",
                        "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(v)], check=True)  # fmt: skip
        if share is not None:
            n = len(LINES)
            cues = [Cue(id=i, start=i * 3.0, end=i * 3.0 + 2, text=en, translation=ar if i <= n * share else None)
                    for i, (en, ar) in enumerate(LINES, 1)]  # fmt: skip
            Project(video=str(v), language="en", cues=cues, target_language="ar").save(
                v.with_name(v.stem + ".subloc.json")
            )
        items = recent.touch(items, v)
        items[0].opened = time.time() - hours * 3600
    items = recent.touch(items, main_video)
    items[0].opened = time.time() - 2 * 3600
    items.append(recent.Recent(str(folder / "Old Trailer.mp4"), opened=time.time() - 9 * 86400))  # moved away
    items.sort(key=lambda r: -r.opened)
    for r in items:
        if r.path.exists():
            _, r.duration = recent.make_thumb(r.path)
    recent.save(items)


def _make_poster(path: Path, title: str, kind: str, palette: tuple[str, str, str], motif: str) -> None:
    """Render a clean synthetic 2:3 cinema poster PNG using QPainter (zero copyrighted imagery)."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import (
        QColor,
        QImage,
        QLinearGradient,
        QPainter,
        QPainterPath,
        QPen,
        QRadialGradient,
    )

    w, h = 400, 600
    img = QImage(w, h, QImage.Format.Format_ARGB32)
    img.fill(QColor(palette[0]))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

    # Atmospheric vertical gradient
    bg = QLinearGradient(0, 0, w * 0.2, h)
    bg.setColorAt(0.0, QColor(palette[1]))
    bg.setColorAt(0.55, QColor(palette[0]))
    bg.setColorAt(1.0, QColor("#0d1015"))
    p.fillRect(0, 0, w, h, bg)

    # Soft cinematic glow
    glow_x = w * 0.52 if motif != "moon" else w * 0.72
    glow_y = h * 0.30 if motif != "road" else h * 0.42
    glow = QRadialGradient(QPointF(glow_x, glow_y), 250)
    accent = QColor(palette[2])
    accent.setAlpha(155)
    glow.setColorAt(0.0, accent)
    accent_zero = QColor(palette[2])
    accent_zero.setAlpha(0)
    glow.setColorAt(1.0, accent_zero)
    p.fillRect(0, 0, w, h, glow)

    # Minimal geometric cinema motif
    p.setPen(Qt.PenStyle.NoPen)
    if motif == "road":
        hill = QPainterPath()
        hill.moveTo(0, h * 0.62)
        hill.quadTo(w * 0.35, h * 0.46, w, h * 0.58)
        hill.lineTo(w, h)
        hill.lineTo(0, h)
        hill.closeSubpath()
        p.setBrush(QColor(12, 16, 22, 210))
        p.drawPath(hill)
        road = QPainterPath()
        road.moveTo(w * 0.48, h * 0.52)
        road.lineTo(w * 0.52, h * 0.52)
        road.lineTo(w * 0.86, h * 0.92)
        road.lineTo(w * 0.14, h * 0.92)
        road.closeSubpath()
        p.setBrush(QColor(palette[2]))
        p.setOpacity(0.28)
        p.drawPath(road)
        p.setOpacity(1.0)
        p.setPen(QPen(QColor("#f5e6c8"), 2.0, Qt.PenStyle.DashLine))
        p.setOpacity(0.45)
        p.drawLine(QPointF(w * 0.5, h * 0.55), QPointF(w * 0.5, h * 0.84))
        p.setOpacity(1.0)
    elif motif == "lanterns":
        for lx, ly, lr in ((0.24, 0.30, 26), (0.48, 0.22, 34), (0.74, 0.34, 24), (0.62, 0.46, 18)):
            p.setBrush(QColor(palette[2]))
            p.setOpacity(0.26)
            p.drawEllipse(QPointF(w * lx, h * ly), lr * 2.1, lr * 2.1)
            p.setOpacity(0.85)
            p.setBrush(QColor("#f7d59c"))
            p.drawRoundedRect(QRectF(w * lx - lr * 0.65, h * ly - lr * 0.9, lr * 1.3, lr * 1.75), lr * 0.5, lr * 0.5)
        p.setOpacity(1.0)
    elif motif == "bokeh":
        for lx, ly, lr, op in (
            (0.28, 0.26, 44, 0.20),
            (0.68, 0.22, 58, 0.16),
            (0.50, 0.40, 36, 0.30),
            (0.24, 0.48, 22, 0.28),
            (0.76, 0.46, 28, 0.24),
        ):
            p.setBrush(QColor(palette[2]))
            p.setOpacity(op)
            p.drawEllipse(QPointF(w * lx, h * ly), lr, lr)
            p.setBrush(QColor("#ffe6c4"))
            p.setOpacity(op * 1.6)
            p.drawEllipse(QPointF(w * lx, h * ly), lr * 0.36, lr * 0.36)
        p.setOpacity(1.0)
    elif motif == "train":
        p.setBrush(QColor(10, 14, 20, 200))
        p.drawRect(0, int(h * 0.54), w, int(h * 0.46))
        p.setBrush(QColor(palette[2]))
        p.setOpacity(0.55)
        for i in range(5):
            p.drawRoundedRect(QRectF(36 + i * 68, h * 0.46, 46, 26), 4, 4)
        p.setOpacity(0.22)
        p.drawRect(0, int(h * 0.56), w, 6)
        p.setOpacity(1.0)
    elif motif == "moon":
        p.setBrush(QColor("#f2ead8"))
        p.setOpacity(0.88)
        p.drawEllipse(QPointF(w * 0.70, h * 0.24), 48, 48)
        p.setOpacity(0.22)
        p.setBrush(QColor(palette[2]))
        p.drawEllipse(QPointF(w * 0.70, h * 0.24), 86, 86)
        p.setOpacity(1.0)
        wave = QPainterPath()
        wave.moveTo(0, h * 0.58)
        wave.cubicTo(w * 0.28, h * 0.52, w * 0.62, h * 0.64, w, h * 0.56)
        wave.lineTo(w, h)
        wave.lineTo(0, h)
        wave.closeSubpath()
        p.setBrush(QColor(8, 12, 18, 225))
        p.drawPath(wave)
    elif motif == "arch":
        p.setBrush(QColor(0, 0, 0, 90))
        p.drawRoundedRect(QRectF(w * 0.20, h * 0.17, w * 0.60, h * 0.50), w * 0.30, w * 0.30)
        p.setPen(QPen(QColor(palette[2]), 2.0))
        p.setOpacity(0.55)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(w * 0.23, h * 0.20, w * 0.54, h * 0.44), w * 0.27, w * 0.27)
        p.setOpacity(1.0)
    else:  # cedar / geometric
        p.setBrush(QColor(palette[2]))
        p.setOpacity(0.24)
        p.drawEllipse(QPointF(w * 0.5, h * 0.34), 115, 115)
        p.setOpacity(0.75)
        p.setBrush(QColor(12, 16, 20, 215))
        for k, (cx, cy, rw, rh) in enumerate(((0.50, 0.28, 120, 180), (0.34, 0.36, 90, 150), (0.68, 0.38, 86, 145))):
            tri = QPainterPath()
            tri.moveTo(w * cx, h * cy)
            tri.lineTo(w * cx - rw * 0.5, h * cy + rh)
            tri.lineTo(w * cx + rw * 0.5, h * cy + rh)
            tri.closeSubpath()
            p.setOpacity(0.72 - k * 0.12)
            p.drawPath(tri)
        p.setOpacity(1.0)

    # Bottom scrim for crisp typography
    scrim = QLinearGradient(0, h * 0.48, 0, h)
    scrim.setColorAt(0.0, QColor(8, 10, 14, 0))
    scrim.setColorAt(0.60, QColor(8, 10, 14, 175))
    scrim.setColorAt(1.0, QColor(8, 10, 14, 240))
    p.fillRect(0, 0, w, h, scrim)

    # Subtle inner border frame (leave text rendering exclusively to the UI card delegate)
    p.setPen(QPen(QColor(255, 255, 255, 24), 1.5))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(14, 14, w - 28, h - 28))

    p.end()
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(path), "PNG")


def make_library(folder: Path):
    """Build a synthetic Library mixing generated posters, title-only cards, multi-season shows, and movies."""
    from subloc import library

    series_root = folder / "Series"
    movies_root = folder / "Movies"
    series_root.mkdir(parents=True, exist_ok=True)
    movies_root.mkdir(parents=True, exist_ok=True)
    videos: list[library.Video] = []
    folders: list[str] = [str(series_root), str(movies_root)]

    def touch_video(path: Path, **kw) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        folders.append(str(path.parent))
        videos.append(library.Video(path=str(path), size=1_400_000_000, mtime=1_700_000_000.0, **kw))

    # Fictional series (mix of posters and clean title-only fallback cards)
    _make_poster(
        series_root / "The Long Road" / "poster.png",
        "The Long Road",
        "Series",
        ("#1d2834", "#3b5266", "#d9a25f"),
        "road",
    )
    for ep in range(1, 5):
        touch_video(
            series_root / "The Long Road" / "Season 1" / f"The Long Road - S01E0{ep}.mkv",
            duration=2700,
            subs=["ar"],
            inner=["en"],
            inner_text=True,
            lines=620,
            translated=620,
            target="ar",
        )
    for ep, (subs, tr_n) in enumerate(((["ar"], 600), (["ar"], 600), ([], 260), ([], 0)), 1):
        touch_video(
            series_root / "The Long Road" / "Season 2" / f"The Long Road - S02E0{ep}.mkv",
            duration=2820,
            subs=subs,
            inner=["en"],
            inner_text=True,
            lines=600,
            translated=tr_n,
            target="ar",
        )

    _make_poster(
        series_root / "Night Market" / "poster.png",
        "Night Market",
        "Series",
        ("#231926", "#4f2c3f", "#f0a962"),
        "lanterns",
    )
    for ep in range(1, 4):
        touch_video(
            series_root / "Night Market" / "Season 1" / f"Night Market - S01E0{ep}.mkv",
            duration=2400,
            subs=["ar"],
            inner=["ko"],
            inner_text=True,
            lines=510,
            translated=510,
            target="ar",
        )
    for ep in range(1, 4):
        touch_video(
            series_root / "Night Market" / "Season 2" / f"Night Market - S02E0{ep}.mkv",
            duration=2450,
            subs=[],
            inner=["ko"],
            inner_text=True,
        )

    for ep, (subs, tr_n) in enumerate(((["ar"], 480), ([], 210), ([], 0), ([], 0)), 1):
        touch_video(
            series_root / "Harbor Lights" / "Season 1" / f"Harbor Lights - S01E0{ep}.mkv",
            duration=2500,
            subs=subs,
            inner=["en"],
            inner_text=True,
            lines=480,
            translated=tr_n,
            target="ar",
        )

    _make_poster(
        series_root / "Quiet Harbor" / "poster.png",
        "Quiet Harbor",
        "Series",
        ("#16232b", "#284452", "#7eb7be"),
        "moon",
    )
    for s in (1, 2, 3):
        for ep in range(1, 4):
            touch_video(
                series_root / "Quiet Harbor" / f"Season {s}" / f"Quiet Harbor - S0{s}E0{ep}.mkv",
                duration=2600,
                subs=["ar"],
                inner=["en"],
                inner_text=True,
                lines=540,
                translated=540,
                target="ar",
            )

    _make_poster(
        series_root / "Red Courtyard" / "poster.png",
        "Red Courtyard",
        "Series",
        ("#2b1819", "#5c2628", "#e0876a"),
        "arch",
    )
    for s, eps in ((1, 3), (2, 2)):
        for ep in range(1, eps + 1):
            done = s == 1 and ep == 1
            touch_video(
                series_root / "Red Courtyard" / f"Season {s}" / f"Red Courtyard - S0{s}E0{ep}.mkv",
                duration=3100,
                subs=["ar"] if done else [],
                inner=["en"],
                inner_text=True,
                lines=700 if done else 0,
                translated=700 if done else 0,
                target="ar" if done else None,
            )

    for ep in range(1, 4):
        touch_video(
            series_root / "Glass Horizon" / "Season 1" / f"Glass Horizon - S01E0{ep}.mkv",
            duration=2300,
            subs=[],
            inner=[],
            inner_text=False,
        )

    # Fictional movies (mix of posters and clean title-only fallback cards)
    _make_poster(
        movies_root / "Winter Train" / "poster.png",
        "Winter Train",
        "Movie",
        ("#1a222d", "#324256", "#e6c387"),
        "train",
    )
    touch_video(
        movies_root / "Winter Train" / "Winter Train.mkv",
        duration=6420,
        subs=["ar"],
        inner=["en"],
        inner_text=True,
        lines=1120,
        translated=1120,
        target="ar",
    )

    _make_poster(
        movies_root / "Paper Lanterns" / "poster.png",
        "Paper Lanterns",
        "Movie",
        ("#291e24", "#54323c", "#f3b37a"),
        "bokeh",
    )
    touch_video(
        movies_root / "Paper Lanterns" / "Paper Lanterns.mkv",
        duration=5880,
        subs=["en"],
        inner=["ja"],
        inner_text=True,
    )

    _make_poster(
        movies_root / "Echoes of Cedar" / "poster.png",
        "Echoes of Cedar",
        "Movie",
        ("#192622", "#2e4a41", "#98c3a2"),
        "cedar",
    )
    touch_video(
        movies_root / "Echoes of Cedar" / "Echoes of Cedar.mkv",
        duration=6150,
        subs=[],
        inner=["en"],
        inner_text=True,
        lines=980,
        translated=440,
        target="ar",
    )

    touch_video(
        movies_root / "Summer Lecture" / "Summer Lecture.mkv",
        duration=3900,
        subs=[],
        inner=[],
        inner_text=False,
    )

    touch_video(
        movies_root / "Northbound" / "Northbound.mkv",
        duration=5520,
        subs=["ar"],
        inner=["en"],
        inner_text=True,
        lines=900,
        translated=900,
        target="ar",
    )

    touch_video(
        movies_root / "Morning Bakery" / "Morning Bakery.mkv",
        duration=5400,
        subs=["ja"],
        inner=["ja"],
        inner_text=True,
    )

    seen_folders = list(dict.fromkeys(folders))
    return library.Library(roots=[str(series_root), str(movies_root)], watch=False, videos=videos, folders=seen_folders)


def main() -> None:
    import subloc.library as libmod
    import subloc.posters as posters_mod
    import subloc.ui.app as A
    from subloc.config import Config
    from subloc.style import PRESETS
    from subloc.ui.setup import SetupWizard
    from subloc.ui.style_dialog import StyleDialog

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="subloc-shots-"))
    video = make_demo(tmp)
    make_recent(tmp, video)
    lib_data = tmp / "data"
    libmod.data_dir = lambda: lib_data  # type: ignore[assignment]
    posters_mod.posters_dir = lambda: lib_data / "library_posters"  # type: ignore[assignment]
    libmod.save = lambda lib: None  # type: ignore[assignment]
    A.Config.load = classmethod(
        lambda cls: Config(
            setup_done=True,
            provider="builtin",
            builtin_model="subloc-gemma4-e4b",
            speech_model="tinyasr",
            migrated_qsettings=True,
            seen_release_notice="subloc-gemma4-e4b-v1",
            library_view="cards",
            library_posters="ask",
        )
    )  # don't touch the developer's settings
    A.Config.save = lambda self: None  # type: ignore[method-assign]
    A.migrate_qsettings = lambda cfg: False  # type: ignore[assignment]
    # Show the translator as ready (the real check would depend on whatever runs on this PC).
    A.MainWindow.check_engine = lambda self: (  # type: ignore[method-assign]
        self.top.set_engine(A.tr("Translator ready · {model}", model="Subloc-Gemma4-E4B"), True),
        self.home.set_models([], None, None),
        self.home.model.setItemText(0, A.tr("Built-in · {m}", m="Subloc-Gemma4-E4B")),
        self.home.model.setEnabled(False),
    )
    app = QApplication([])
    app.setStyle("Fusion")
    fake_lib = make_library(tmp / "library")
    libmod.load = lambda: fake_lib  # type: ignore[assignment]
    state: dict = {}
    steps: list[tuple[int, object]] = []

    def step(ms: int, fn) -> None:
        steps.append((ms, fn))

    def wait_frame(fn, tries: int = 50):
        def check() -> None:
            w = state.get("w")
            pix = w.jobp.preview.pix if w is not None else None
            if (pix is not None and not pix.isNull()) or tries <= 0:
                QTimer.singleShot(250, fn)
            else:
                QTimer.singleShot(100, wait_frame(fn, tries - 1))

        return check

    def run_next() -> None:
        if not steps:
            app.quit()
            return
        delay, fn = steps.pop(0)

        def go() -> None:
            fn()  # type: ignore[operator]
            app.processEvents()
            if getattr(fn, "_wait_frame", False):
                wait_frame(run_next)()
            else:
                run_next()

        QTimer.singleShot(delay, go)

    def shot(name: str, widget=None):
        def f():
            target = widget() if callable(widget) else (widget or state["w"])
            app.processEvents()
            target.grab().save(str(OUT / f"{name}.png"))
            print("saved", name)

        return f

    def window(lang: str):
        def f():
            if "w" in state:
                state["w"].close()
            A.apply_language(app, lang)
            w = A.MainWindow()
            w.resize(1320, 820)
            w.show_page("home")
            w.show()
            state["w"] = w

        return f

    def working():
        w = state["w"]
        w.resize(1320, 820)
        w.open_video(video)
        j = w.jobp
        j.player.shutdown()  # its position updates would move the highlighted line
        j.preview.set_frame(None)
        j.display.setCurrentWidget(j.preview)
        j.set_state("working")
        j.stages.reset(reading_subtitles=True)
        w.started -= 40
        partial = [c if i < 18 else type(c)(**{**c.__dict__, "translation": None}) for i, c in enumerate(w.cues)]
        w._on_stage("translate", 0.38, "")
        w._on_cues(partial)
        w._set_now(partial[17])

    working._wait_frame = True  # type: ignore[attr-defined]

    def review():
        from PySide6.QtWidgets import QAbstractItemView

        w = state["w"]
        w.job = None
        w.top.set_active_video(video.name, "")
        w.jobp.player.shutdown()
        w.jobp.preview.set_frame(None)
        proj = w._load_project()
        w.cues = proj.cues
        w._show_cues(proj.cues)
        w._done_view(proj)
        w.jobp.player.shutdown()
        w.jobp.display.setCurrentWidget(w.jobp.preview)  # the player surface can't be captured; show a frame
        w._set_now(proj.cues[6])
        w.jobp.view.open_editor(7)
        w.jobp.view.scrollTo(w.jobp.lines.index(6), QAbstractItemView.ScrollHint.PositionAtCenter)

    review._wait_frame = True  # type: ignore[attr-defined]

    def style():
        d = StyleDialog(state["w"], PRESETS["Boxed"], video, 480.0, LINES[3][1], 37.0, "ar")
        d.show()
        state["d"] = d

    def setup():
        state["d"].close()
        s = SetupWizard(None, Config())
        s.show()
        s._go(1)
        state["s"] = s

    def library_cards():
        w = state["w"]
        w.resize(1320, 910)
        w.lib = fake_lib
        w.libp.set_view_mode("cards")
        w.libp.set_poster_mode("ask")
        w.libp.set_library(fake_lib, "ar")
        w.show_page("library")

    step(300, window("en"))
    step(1200, shot("home"))
    step(200, library_cards)
    step(600, shot("library"))
    step(200, working)
    step(400, shot("working"))
    step(200, review)
    step(400, shot("review"))
    step(200, style)
    step(2500, shot("style", lambda: state["d"]))
    step(200, setup)
    step(3500, shot("setup", lambda: state["s"]))
    step(200, lambda: state["s"].close())
    step(200, window("ar"))
    step(1200, shot("home-ar"))
    step(200, library_cards)
    step(600, shot("library-ar"))
    step(200, working)
    step(400, shot("working-ar"))
    run_next()
    app.exec()


if __name__ == "__main__":
    main()
