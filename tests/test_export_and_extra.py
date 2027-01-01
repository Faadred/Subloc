"""Tests for single-file export, output_tag, source SRT opt-in, and batch per-item force/output_tag."""

from types import SimpleNamespace

import numpy as np

from subloc import batch, cli, config, pipeline, service
from subloc.config import Config
from subloc.media import MediaInfo, Track
from subloc.models import Cue, Project
from subloc.pipeline import Options, project_path


def test_config_new_fields_defaults_and_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    cfg = Config.load()
    assert cfg.save_source_srt is False
    assert cfg.library_view == "cards"
    assert cfg.library_posters == "ask"

    cfg.save_source_srt = True
    cfg.library_view = "tree"
    cfg.library_posters = "fetch"
    cfg.save()

    loaded = Config.load()
    assert loaded.save_source_srt is True
    assert loaded.library_view == "tree"
    assert loaded.library_posters == "fetch"


def _stub_pipeline_asr(monkeypatch):
    info = MediaInfo(
        duration=10.0,
        width=1280,
        height=720,
        fps=24.0,
        audio=[Track(0, "en", "English", "aac")],
        subtitles=[],
    )
    monkeypatch.setattr(pipeline, "probe", lambda v: info)
    monkeypatch.setattr(pipeline, "fingerprint", lambda v: "fp-1")
    monkeypatch.setattr(
        pipeline,
        "load_audio",
        lambda v, t: SimpleNamespace(samples=np.zeros(16000, dtype=np.float32), missing=0.0),
    )
    monkeypatch.setattr(
        pipeline,
        "transcribe",
        lambda *a, **k: ([Cue(id=1, start=0.0, end=2.0, text="Hello world.")], "en"),
    )
    monkeypatch.setattr(pipeline, "rescue", lambda *a, **k: [])
    monkeypatch.setattr(pipeline, "unload_model", lambda: None)


def test_pipeline_does_not_write_source_srt_by_default(monkeypatch, tmp_path):
    _stub_pipeline_asr(monkeypatch)
    video = tmp_path / "ep1.mkv"
    video.write_bytes(b"video")

    # Even with transcribe_only=True (batch Phase 1), source SRT must NOT be auto-written.
    proj, outputs = pipeline.run(video, Options(target="ar", transcribe_only=True, voices=False))
    assert proj.language == "en"
    assert outputs == []
    assert not video.with_name("ep1.en.srt").exists()
    assert project_path(video).exists()

    # With save_source_srt=True, source SRT IS written.
    _, outputs = pipeline.run(video, Options(target="ar", transcribe_only=True, save_source_srt=True, voices=False))
    src = video.with_name("ep1.en.srt")
    assert outputs == [src] and src.exists()


def test_pipeline_output_tag_and_manual_edits(monkeypatch, tmp_path):
    _stub_pipeline_asr(monkeypatch)
    video = tmp_path / "movie.mkv"
    video.write_bytes(b"video")

    def fake_translate(cues, *a, **k):
        for c in cues:
            c.translation = "مرحبا بالعالم"

    monkeypatch.setattr(pipeline, "translate", fake_translate)
    monkeypatch.setattr(pipeline, "_client", lambda opt: object())
    monkeypatch.setattr(pipeline, "_resolve_model", lambda client, opt: "fake-model")

    proj, outputs = pipeline.run(video, Options(target="ar", output_tag=" .subloc. ", voices=False))
    tagged = video.with_name("movie.ar.subloc.srt")
    assert outputs == [tagged]
    assert tagged.exists()
    assert not video.with_name("movie.en.srt").exists()
    assert not video.with_name("movie.ar.srt").exists()
    assert proj.meta["output_tag"] == "subloc"

    # update_line keeps writing to the tagged file stored in proj.meta
    pipeline.update_line(video, proj.cues[0].id, "تعديل يدوي", Options(target="ar"))
    assert "تعديل يدوي" in tagged.read_text(encoding="utf-8")
    assert not video.with_name("movie.ar.srt").exists()

    # retranslate_lines also keeps writing to the tagged file
    def fake_retranslate(cues, *a, **k):
        for c in cues:
            if c.translation is None:
                c.translation = "إعادة ترجمة"

    monkeypatch.setattr(pipeline, "translate", fake_retranslate)
    pipeline.retranslate_lines(video, [proj.cues[0].id], Options(target="ar"))
    assert "إعادة ترجمة" in tagged.read_text(encoding="utf-8")
    assert not video.with_name("movie.ar.srt").exists()


def test_write_outputs_empty_tag_clears_meta(monkeypatch, tmp_path):
    video = tmp_path / "ep.mkv"
    video.write_bytes(b"video")
    cues = [Cue(id=1, start=0.0, end=1.0, text="Hi", translation="أهلا")]
    proj = Project(
        video=str(video),
        language="en",
        cues=cues,
        asr_cues=list(cues),
        target_language="en",
        meta={
            "output_tag": "old",
            "source": {"model": "tinyasr", "language": None, "audio": 0, "v": 3, "file": "fp-1"},
            "segment_v": pipeline.SEGMENT_VERSION,
        },
    )
    proj.save(project_path(video))
    monkeypatch.setattr(pipeline, "probe", lambda v: MediaInfo(10, 1280, 720, 24, [Track(0, "en", "", "aac")], []))
    monkeypatch.setattr(pipeline, "fingerprint", lambda v: "fp-1")

    _, outputs = pipeline.run(video, Options(target="en", output_tag="", voices=False))
    assert outputs == [video.with_name("ep.en.srt")]
    saved = Project.load(project_path(video))
    assert "output_tag" not in saved.meta


def test_cli_transcribe_passes_save_source_srt(monkeypatch, tmp_path):
    video = tmp_path / "clip.mkv"
    video.write_bytes(b"video")
    captured = {}

    class FakeJobs:
        def __init__(self, who, on_log=None):
            pass

    def fake_submit(jobs, paths, st, translate=True, **over):
        captured["translate"] = translate
        captured["over"] = over
        return SimpleNamespace(videos=[])

    monkeypatch.setattr(service, "Jobs", FakeJobs)
    monkeypatch.setattr(service, "settings", lambda: service.Settings(target="ar"))
    monkeypatch.setattr(service, "submit_subtitles", fake_submit)
    monkeypatch.setattr(
        cli, "_run_job", lambda a, j, job: SimpleNamespace(status="done", videos=[], error="", result={})
    )

    code = cli.run_cli(["transcribe", str(video)])
    assert code == 0
    assert captured["translate"] is False
    assert captured["over"]["save_source_srt"] is True


def test_batch_queue_persists_force_and_output_tag(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    items = [
        batch.Item(tmp_path / "a.mkv", "waiting"),
        batch.Item(tmp_path / "b.mkv", "waiting", force=True, output_tag="subloc"),
    ]
    batch.save_queue(items)

    import json

    raw = json.loads((tmp_path / "queue.json").read_text(encoding="utf-8"))
    assert "force" not in raw[0] and "output_tag" not in raw[0]
    assert raw[1]["force"] is True and raw[1]["output_tag"] == "subloc"

    loaded = batch.load_queue()
    assert loaded[0].force is False and loaded[0].output_tag == ""
    assert loaded[1].force is True and loaded[1].output_tag == "subloc"


def test_run_batch_item_opts_force_bypasses_skips_and_preserves_tag(monkeypatch, tmp_path):
    v_skip = tmp_path / "skip.mkv"
    v_force_ar = tmp_path / "force_ar.mkv"
    v_force_en = tmp_path / "force_en.mkv"
    for v in (v_skip, v_force_ar, v_force_en):
        v.write_bytes(b"v")

    ar = Track(0, "ar", "Arabic", "subrip")
    en = Track(0, "en", "English", "subrip")
    tracks = {v_skip.name: [ar], v_force_ar.name: [ar], v_force_en.name: [en, ar]}

    monkeypatch.setattr(batch, "is_done", lambda v, t: True)
    monkeypatch.setattr(
        batch,
        "probe",
        lambda v: MediaInfo(60, 1280, 720, 24, [Track(0, "ja", "", "aac")], tracks[v.name]),
    )
    monkeypatch.setattr(batch, "unload_model", lambda: None)

    calls = []

    def fake_run(v, o, r, c):
        calls.append((v.name, o.transcribe_only, o.subs_track, o.retranslate, o.output_tag))
        return None, []

    monkeypatch.setattr(batch, "run", fake_run)

    item_opts = {
        v_force_ar.resolve(): (True, "subloc"),
        v_force_en: (True, "subloc2"),  # unresolved path also matches
    }
    items = batch.run_batch(
        [v_skip, v_force_ar, v_force_en],
        Options(target="ar", prefer_builtin_subs=True),
        item_opts=item_opts,
    )

    assert [it.status for it in items] == ["skipped", "done", "done"]
    assert items[1].force is True and items[1].output_tag == "subloc"
    assert items[2].force is True and items[2].output_tag == "subloc2"
    # force_ar has only target subtitles -> Phase 1 listens (subs_track=None), Phase 2 translates with tag & retranslate
    # force_en has a non-target track (en, index 0) -> skips Phase 1, Phase 2 translates from track 0 with tag
    assert calls == [
        ("force_ar.mkv", True, None, True, "subloc"),
        ("force_ar.mkv", False, None, True, "subloc"),
        ("force_en.mkv", False, 0, True, "subloc2"),
    ]
