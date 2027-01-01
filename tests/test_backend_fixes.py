"""Regression tests for backend, engine, burn, ASR cancellation, and LLM error-message fixes."""

import subprocess
import threading
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from subloc import asr, burn, download, engine, llama, pipeline, tinyasr
from subloc.errors import ModelNotAvailable, SublocError, TranslatorUnavailable
from subloc.llm import LMStudio
from subloc.models import Cue
from subloc.style import DEFAULT as DEFAULT_STYLE


def test_llama_check_prepends_dir_and_nvidia_dirs_to_path(monkeypatch, tmp_path):
    captured = {}
    nvidia = [str(tmp_path / "cuda"), str(tmp_path / "cublas")]
    monkeypatch.setattr(engine, "_nvidia_dirs", lambda: nvidia)
    monkeypatch.setenv("PATH", r"C:\Windows\System32")

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        captured["kw"] = kw
        return subprocess.CompletedProcess(cmd, 0, stdout="version: 11960", stderr="")

    monkeypatch.setattr(llama.proc, "run", fake_run)
    llama._check(tmp_path, "b11960")

    parts = captured["kw"]["env"]["PATH"].split(";")
    assert parts[0] == str(tmp_path)
    assert parts[1:3] == nvidia
    assert parts[3] == r"C:\Windows\System32"
    assert captured["kw"]["cwd"] == str(tmp_path)


def test_builtin_engine_closes_log_handle_and_timeout_stops_without_deadlock(monkeypatch, tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"gguf")
    exe_dir = tmp_path / "vulkan"
    exe_dir.mkdir()
    (exe_dir / "llama-server.exe").write_bytes(b"")

    monkeypatch.setattr(engine, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(engine, "_backend_dir", lambda b: exe_dir)
    monkeypatch.setattr(engine, "_nvidia_dirs", lambda: [])
    monkeypatch.setattr(engine, "_free_port", lambda: 12345)

    seen_handles = []

    class FakeProc:
        def __init__(self):
            self.terminated = False
            self.waited = False
            self.alive = True

        def poll(self):
            return None if self.alive else 0

        def terminate(self):
            self.terminated = True
            self.alive = False

        def wait(self, timeout=None):
            self.waited = True
            self.alive = False
            return 0

        def kill(self):
            self.alive = False

    fake_proc = FakeProc()

    def fake_popen(cmd, stdout=None, stderr=None, env=None):
        seen_handles.append(stdout)
        assert not stdout.closed
        return fake_proc

    monkeypatch.setattr(engine.proc, "popen", fake_popen)
    monkeypatch.setattr(engine.httpx, "get", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("not ready")))

    eng = engine.BuiltinEngine(model, backend="vulkan", use_gpu=False)
    with pytest.raises(SublocError, match="took too long"):
        eng.ensure_running(timeout=0.05)

    assert len(seen_handles) == 1
    assert seen_handles[0].closed
    assert fake_proc.terminated and fake_proc.waited
    assert eng.proc is None


def test_builtin_engine_stop_is_thread_safe(monkeypatch, tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"gguf")
    eng = engine.BuiltinEngine(model, backend="vulkan", use_gpu=False)

    calls = {"terminate": 0}

    class SlowProc:
        def __init__(self):
            self.done = False

        def poll(self):
            return 0 if self.done else None

        def terminate(self):
            calls["terminate"] += 1
            time.sleep(0.05)

        def wait(self, timeout=None):
            self.done = True
            return 0

        def kill(self):
            self.done = True

    eng.proc = SlowProc()  # type: ignore[assignment]
    t1 = threading.Thread(target=eng.stop)
    t2 = threading.Thread(target=eng.stop)
    t1.start()
    t2.start()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert not t1.is_alive() and not t2.is_alive()
    assert calls["terminate"] == 1
    assert eng.proc is None


@pytest.mark.parametrize("audio_track", [0, 1, 2])
def test_burn_maps_requested_audio_track(monkeypatch, tmp_path, audio_track):
    video = tmp_path / "in.mp4"
    video.write_bytes(b"vid")
    out = tmp_path / "out.mp4"
    captured = {}

    monkeypatch.setattr(burn, "_bin", lambda name: name)
    monkeypatch.setattr(burn, "probe", lambda p: SimpleNamespace(duration=10.0, width=1280, height=720))
    monkeypatch.setattr(burn, "_encoders", lambda: [["-c:v", "libx264"]])
    monkeypatch.setattr(burn, "write_ass", lambda *a, **k: None)

    class FakeFF:
        returncode = 0
        stdout = iter(["out_time_us=1000000\n"])
        stderr = None

        def wait(self):
            return 0

        def kill(self):
            pass

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        # Create the partial file so shutil.move succeeds.
        tmp_path.joinpath("out.partial.mp4").write_bytes(b"out")
        return FakeFF()

    monkeypatch.setattr(burn.proc, "popen", fake_popen)
    cues = [Cue(id=1, start=0.0, end=1.0, text="Hi", translation="مرحبا")]
    res = burn.burn(video, cues, DEFAULT_STYLE, "ar", out, audio_track=audio_track)
    assert res == out and out.exists()

    cmd = captured["cmd"]
    idx = cmd.index("-map", cmd.index("-map") + 1)
    assert cmd[idx + 1] == f"0:a:{audio_track}?"


def test_tinyasr_error_messages_say_speech_not_quality(monkeypatch, tmp_path):
    audio = np.zeros(16000, dtype=np.float32)

    with pytest.raises(SublocError, match="switch Speech to Best or Balanced"):
        tinyasr.transcribe(audio, language="mixed")

    monkeypatch.setattr(tinyasr, "dll", lambda: None)
    with pytest.raises(SublocError, match="Switch Speech to Best or Balanced"):
        tinyasr.transcribe(audio, language="en")

    monkeypatch.setattr(tinyasr, "_native", None)
    with pytest.raises(SublocError, match="Switch Speech to Best or Balanced"):
        tinyasr._get_native()

    fake_dll = tmp_path / "tinyasr.dll"
    fake_dll.write_bytes(b"")
    monkeypatch.setattr(tinyasr, "dll", lambda: fake_dll)
    monkeypatch.setattr(tinyasr, "ensure_core", lambda cancel=None: None)
    with pytest.raises(SublocError, match="Switch Speech to Best or Balanced"):
        tinyasr.transcribe(audio, language="tl")


def test_tinyasr_cancel_propagates_through_core_detect_pack_and_asr(monkeypatch, tmp_path):
    audio = np.zeros(16000 * 60, dtype=np.float32)
    cancel = threading.Event()
    cancel.set()

    # detect_language stops immediately when pre-cancelled.
    monkeypatch.setattr(tinyasr, "_get_lid", lambda cancel=None: pytest.fail("should not load lid when cancelled"))
    with pytest.raises(download.Cancelled):
        tinyasr.detect_language(audio, cancel=cancel)

    # detect_language stops mid-loop when cancelled during speech extraction.
    cancel_mid = threading.Event()
    speech_calls = 0

    class FakeLib:
        def tinylid_num_languages(self, h):
            return 2

        def tinylid_language(self, h, i):
            return b"en" if i == 0 else b"ar"

        def tinylid_speech(self, h, ptr, n, out_ptr):
            nonlocal speech_calls
            speech_calls += 1
            cancel_mid.set()
            return 0

    monkeypatch.setattr(tinyasr, "_get_lid", lambda cancel=None: (SimpleNamespace(lib=FakeLib()), 1))
    with pytest.raises(download.Cancelled):
        tinyasr.detect_language(np.zeros(16000 * 120, dtype=np.float32), cancel=cancel_mid)
    assert speech_calls == 1

    # ensure_core and ensure_pack re-raise download.Cancelled instead of wrapping in SublocError.
    monkeypatch.setattr(tinyasr, "_present", lambda name: False)

    def fake_install(names, on_progress=lambda d, t: None, cancel=None):
        assert cancel is not None and cancel.is_set()
        raise download.Cancelled()

    monkeypatch.setattr(tinyasr, "install_files", fake_install)
    with pytest.raises(download.Cancelled):
        tinyasr.ensure_core(cancel=cancel)
    with pytest.raises(download.Cancelled):
        tinyasr.ensure_pack("en", cancel=cancel)

    # asr.transcribe forwards cancel to tinyasr.transcribe.
    seen = {}

    def fake_tiny(aud, lang=None, on_progress=None, log=print, cancel=None):
        seen["cancel"] = cancel
        raise download.Cancelled()

    monkeypatch.setattr(tinyasr, "transcribe", fake_tiny)
    with pytest.raises(download.Cancelled):
        asr.transcribe(audio, "tinyasr", cancel=cancel)
    assert seen["cancel"] is cancel


def test_pipeline_converts_download_cancelled_to_pipeline_cancelled(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")

    monkeypatch.setattr(
        pipeline,
        "probe",
        lambda p: SimpleNamespace(
            has_audio=True,
            duration=10.0,
            width=1280,
            height=720,
            audio=[SimpleNamespace(title="", lang="en")],
            subtitles=[],
        ),
    )
    monkeypatch.setattr(pipeline, "fingerprint", lambda p: "fp")
    monkeypatch.setattr(
        pipeline, "load_audio", lambda p, t: SimpleNamespace(samples=np.zeros(16000, dtype=np.float32), missing=0.0)
    )
    seen = {}

    def fake_transcribe(audio, model_name, language, on_progress, log, cancel=None):
        seen["cancel"] = cancel
        raise download.Cancelled()

    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(pipeline, "unload_model", lambda: None)

    cancel = threading.Event()
    with pytest.raises(pipeline.Cancelled):
        pipeline.run(video, pipeline.Options(asr_model="tinyasr"), cancel=cancel)
    assert seen["cancel"] is cancel


def test_llm_errors_are_server_agnostic():
    def client_for(handler):
        c = LMStudio("http://fake")
        c.http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://fake")
        return c

    with pytest.raises(TranslatorUnavailable) as exc:
        client_for(lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused"))).list_models()
    assert "translator server" in str(exc.value).lower()

    with pytest.raises(SublocError) as exc_to:
        client_for(lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("slow"))).list_models()
    assert "translator server" in str(exc_to.value).lower()

    with pytest.raises(TranslatorUnavailable) as exc_drop:
        client_for(lambda req: (_ for _ in ()).throw(httpx.RemoteProtocolError("drop"))).list_models()
    assert "translator server" in str(exc_drop.value).lower()

    with pytest.raises(ModelNotAvailable) as exc_404:
        client_for(lambda req: httpx.Response(404, text='{"error":"model not found"}')).chat("m", [])
    assert "translator server" in str(exc_404.value).lower()
    assert "lm studio" not in str(exc_404.value).lower()

    with pytest.raises(SublocError) as exc_500:
        client_for(lambda req: httpx.Response(500, text="boom")).chat("m", [])
    assert "translator server" in str(exc_500.value).lower()
    assert "lm studio" not in str(exc_500.value).lower()

    with pytest.raises(SublocError) as exc_bad:
        client_for(lambda req: httpx.Response(200, text="not json")).chat("m", [])
    assert "translator server" in str(exc_bad.value).lower()
    assert "lm studio" not in str(exc_bad.value).lower()
