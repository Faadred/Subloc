"""Tests for translator settings, context limits, API keys, and prompt controls."""

import json
from types import SimpleNamespace

import httpx
import pytest

from subloc import catalog, config, engine, llm, pipeline, service, translate
from subloc.config import Config, installed_llm_models
from subloc.errors import SublocError, TranslatorUnavailable
from subloc.models import Cue, Project


def test_config_roundtrip_and_backward_compat(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)

    # Old config.json without new fields loads with defaults.
    (tmp_path / "config.json").write_text(json.dumps({"provider": "builtin", "parallel": 3}), encoding="utf-8")
    loaded = Config.load()
    assert loaded.parallel == 3
    assert loaded.server_api_key == ""
    assert loaded.builtin_ctx == 8192
    assert loaded.builtin_device == "auto"
    assert loaded.batch_size == 25
    assert loaded.context_before == 8
    assert loaded.context_after == 3
    assert loaded.temperature == 0.3
    assert loaded.custom_instructions == ""
    assert loaded.system_prompt_override == ""

    cfg = Config(
        server_api_key="sk-test-123",
        builtin_ctx=16384,
        builtin_device="cpu",
        batch_size=15,
        context_before=12,
        context_after=5,
        temperature=0.65,
        custom_instructions="Keep humor.",
        system_prompt_override="Custom base prompt.",
    )
    cfg.save()
    rt = Config.load()
    assert rt.server_api_key == "sk-test-123"
    assert rt.builtin_ctx == 16384
    assert rt.builtin_device == "cpu"
    assert rt.batch_size == 15
    assert rt.context_before == 12
    assert rt.context_after == 5
    assert rt.temperature == 0.65
    assert rt.custom_instructions == "Keep humor."
    assert rt.system_prompt_override == "Custom base prompt."


def test_installed_llm_models_scans_and_deduplicates(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "models_dir", lambda: tmp_path / "models")
    llm_dir = tmp_path / "models" / "llm"
    hub_dir = llm_dir / "hub" / "owner--repo"
    hub_dir.mkdir(parents=True)

    # One installed catalog model.
    cat_id, cat_model = next(iter(catalog.TRANSLATORS.items()))
    cat_file = llm_dir / cat_model.file
    cat_file.write_bytes(b"cat")

    # One loose gguf in models/llm and one in models/llm/hub/<owner--repo>.
    extra_file = llm_dir / "local-extra.gguf"
    extra_file.write_bytes(b"extra")
    hub_file = hub_dir / "downloaded-hub.gguf"
    hub_file.write_bytes(b"hub")

    # One non-gguf ignored.
    (llm_dir / "readme.txt").write_text("ignore", encoding="utf-8")

    # One custom external gguf.
    outside = tmp_path / "custom" / "my-model.gguf"
    outside.parent.mkdir()
    outside.write_bytes(b"custom")

    found = installed_llm_models(current=str(outside))
    values = [v for v, _ in found]
    labels = dict(found)

    assert values == [cat_id, str(extra_file), str(hub_file), str(outside)]
    assert labels[cat_id] == cat_model.label
    assert labels[str(extra_file)] == "local-extra"
    assert labels[str(hub_file)] == "downloaded-hub"
    assert labels[str(outside)] == "my-model"

    # Non-existent or non-gguf current path is not added; existing catalog path is not duplicated.
    assert installed_llm_models(current=str(cat_file)) == [
        (cat_id, cat_model.label),
        (str(extra_file), "local-extra"),
        (str(hub_file), "downloaded-hub"),
    ]
    assert len(installed_llm_models(current=str(tmp_path / "missing.gguf"))) == 3
    assert len(installed_llm_models(current=str(llm_dir / "readme.txt"))) == 3


def test_builtin_engine_cpu_mode_preserves_use_gpu_false_and_ctx(monkeypatch, tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"gguf")
    exe_dir = tmp_path / "cuda"
    exe_dir.mkdir()
    (exe_dir / "llama-server.exe").write_bytes(b"")

    monkeypatch.setattr(engine, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(engine, "_backend_dir", lambda b: exe_dir)
    monkeypatch.setattr(engine, "_nvidia_dirs", lambda: [])
    monkeypatch.setattr(engine, "_free_port", lambda: 45678)
    monkeypatch.setattr(engine, "pick_backend", lambda has_nv, has_other: ("cuda", True))

    import subloc.hardware as hw_mod

    monkeypatch.setattr(hw_mod, "detect", lambda: SimpleNamespace(nvidia=["RTX"], other_gpus=[]))

    captured = {}

    class FakeProc:
        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, stdout=None, stderr=None, env=None):
        captured["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr(engine.proc, "popen", fake_popen)
    monkeypatch.setattr(engine.httpx, "get", lambda *a, **k: SimpleNamespace(status_code=200))

    eng = engine.BuiltinEngine(model, backend="auto", use_gpu=False, parallel=3, ctx_per_request=16384)
    try:
        eng.ensure_running(timeout=5.0)
    finally:
        eng.proc = None

    assert eng.backend == "cuda"
    assert eng.use_gpu is False
    cmd = captured["cmd"]
    assert cmd[cmd.index("-ngl") + 1] == "0"
    assert cmd[cmd.index("-c") + 1] == str(16384 * 3)
    assert cmd[cmd.index("--parallel") + 1] == "3"


def test_lmstudio_api_key_header_and_no_leak():
    secret = "sk-super-secret-value"
    c_empty = llm.LMStudio("http://fake", api_key="   ")
    assert "authorization" not in {k.lower() for k in c_empty.http.headers}

    seen_auth = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("Authorization"))
        return httpx.Response(500, text=f"unauthorized for {secret}")

    c = llm.LMStudio("http://fake", api_key=f"  {secret}  ")
    assert c.api_key == secret
    assert c.http.headers["Authorization"] == f"Bearer {secret}"
    c.http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://fake", headers=c.http.headers)

    with pytest.raises(SublocError) as exc:
        c.chat("m", [{"role": "user", "content": "hi"}])
    assert seen_auth == [f"Bearer {secret}"]
    assert secret not in str(exc.value)
    assert secret not in (exc.value.detail or "")

    # Connect error echoing secret is also scrubbed.
    def fail_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed with {secret}")

    c.http = httpx.Client(transport=httpx.MockTransport(fail_handler), base_url="http://fake", headers=c.http.headers)
    with pytest.raises(TranslatorUnavailable) as exc_conn:
        c.list_models()
    assert secret not in str(exc_conn.value)
    assert secret not in (exc_conn.value.detail or "")

    # list_models() converts 401/500 into scrubbed SublocError and falls back on 405.
    for status_code in (401, 500):

        def err_handler(req: httpx.Request, code: int = status_code) -> httpx.Response:
            return httpx.Response(code, text=f"bad key {secret}")

        c.http = httpx.Client(
            transport=httpx.MockTransport(err_handler), base_url="http://fake", headers=c.http.headers
        )
        with pytest.raises(SublocError) as exc_lm:
            c.list_models()
        assert str(status_code) in str(exc_lm.value)
        assert secret not in str(exc_lm.value)
        assert secret not in (exc_lm.value.detail or "")

    # 405 on /api/v0/models falls back to /v1/models; invalid JSON becomes scrubbed SublocError.
    def m405_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v0/models":
            return httpx.Response(405, text="method not allowed")
        return httpx.Response(200, json={"data": [{"id": "chat-1"}, {"id": "text-embed"}]})

    c.http = httpx.Client(transport=httpx.MockTransport(m405_handler), base_url="http://fake", headers=c.http.headers)
    models = c.list_models()
    assert [m.id for m in models] == ["chat-1"]

    def bad_json_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v0/models":
            return httpx.Response(405, text="method not allowed")
        return httpx.Response(200, text=f"not json {secret}")

    c.http = httpx.Client(
        transport=httpx.MockTransport(bad_json_handler), base_url="http://fake", headers=c.http.headers
    )
    with pytest.raises(SublocError) as exc_json:
        c.list_models()
    assert secret not in str(exc_json.value)
    assert secret not in (exc_json.value.detail or "")

    def bad_v0_json_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=f"broken {secret}")

    c.http = httpx.Client(
        transport=httpx.MockTransport(bad_v0_json_handler), base_url="http://fake", headers=c.http.headers
    )
    with pytest.raises(SublocError) as exc_v0:
        c.list_models()
    assert secret not in str(exc_v0.value)
    assert secret not in (exc_v0.value.detail or "")


def test_builtin_engine_clamps_parallel_and_ctx(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"gguf")
    eng_low = engine.BuiltinEngine(model, parallel=0, ctx_per_request=0)
    assert eng_low.parallel == 1
    assert eng_low.ctx == 2048
    eng_high = engine.BuiltinEngine(model, parallel=99, ctx_per_request=999999)
    assert eng_high.parallel == 4
    assert eng_high.ctx == 65536


def test_default_system_prompt_and_alias():
    assert translate._system is translate.default_system_prompt
    p = translate.default_system_prompt("English", "Arabic", "ar")
    assert "English" in p and "Arabic" in p
    assert "Core rules:" in p
    assert "Translate every line completely from start to finish" in p
    assert "Never summarize, abbreviate, or leave any part of a line untranslated." in p
    assert "max_chars" not in p
    assert "trimming" not in p
    assert "Arabic subtitle style:" in p
    assert "speech recognition" not in p
    assert '"kind": "song"' not in p
    assert "Resolve pronouns, grammatical number, and gender" not in p
    assert translate.VOICES_RULE not in p

    p_asr = translate.default_system_prompt("English", "Arabic", "ar", has_asr=True, has_special_kinds=True)
    assert "speech recognition" in p_asr
    assert "phonetic mishearings" in p_asr
    assert '"kind": "song"' in p_asr and '"kind": "caption"' in p_asr

    p_mixed = translate.default_system_prompt("several languages", "Arabic", "ar")
    assert 'states its language in "lang"' in p_mixed

    p_fr = translate.default_system_prompt("English", "French", "fr")
    assert "French subtitle style:" not in p_fr
    assert "Resolve pronouns, grammatical number, and gender" in p_fr
    p_fr_v = translate.default_system_prompt("English", "French", "fr", voices=True)
    assert "Resolve pronouns, grammatical number, and gender" not in p_fr_v
    assert translate.VOICES_RULE in p_fr_v
    p_fr_g = translate.default_system_prompt("English", "French", "fr", given=True)
    assert "Resolve pronouns, grammatical number, and gender" not in p_fr_g
    assert translate.GIVEN_RULE in p_fr_g

    p_v = translate.default_system_prompt("English", "Arabic", "ar", title="Demo", voices=True)
    assert translate.VOICES_RULE in p_v
    assert "The video is titled: Demo" in p_v
    p_g = translate.default_system_prompt("English", "Arabic", "ar", given=True)
    assert translate.GIVEN_RULE in p_g


def test_arabic_prompt_transliterates_all_foreign_proper_nouns():
    from subloc.langs import TARGET_BRIEF

    brief = TARGET_BRIEF["ar"]
    prompt = translate.default_system_prompt("English", "Arabic", "ar")
    for source in (brief, prompt):
        assert "Netflix and Prime Video" in source
        assert "grammatically correct Modern Standard Arabic" in source
        assert "فصحى بيضاء مبسطة" in source
        assert "keeping one consistent gender within each line" in source
        assert "people" in source
        for noun in ("cities", "places", "shows", "channels", "brands"):
            assert noun in source
        assert "standard Arabic letters" in source
        assert "product/model codes" in source
        assert "iPhone 15" in source and "S13" in source and "86" in source
        assert "Milan → ميلان" in source
        assert "Tokyo → طوكيو" in source
        assert "Zitalian → زيتاليان" in source
        assert "visible ي" in source
        for persian_char in ("پ", "چ", "ژ", "گ", "ڤ"):
            assert persian_char not in source
        assert "- Use standard Arabic letters only." not in source
        assert "in standard Arabic letters only" in source
        assert all(line.startswith("- ") for line in brief.splitlines())
        assert len(brief.splitlines()) == 4


def test_user_prompt_continuation_and_sov_rules():
    c1 = Cue(id=1, start=0.0, end=2.0, text="I think that")
    c2 = Cue(id=2, start=2.0, end=4.0, text="we should leave.")

    # No continuations -> omits continuation instruction entirely (even for SOV).
    no_cont = translate._user([c1, c2], [], [], {1: False, 2: False}, "Japanese", "Arabic", "ar", src_code="ja")
    assert '"continues": true' not in no_cont
    assert "where the verb comes last" not in no_cont
    assert '"max_chars"' not in no_cont
    assert "up to 12 characters" not in no_cont
    assert "Translate every line below completely into Arabic." in no_cont
    assert 'full, complete translation of that entire line in "text"' in no_cont

    # Continuation flag only for a cue outside the batch -> still omitted.
    outside_cont = translate._user([c1, c2], [], [], {99: True}, "Japanese", "Arabic", "ar", src_code="ja")
    assert '"continues": true' not in outside_cont

    # Non-SOV languages (en, it) include continuation rule without "where the verb comes last".
    for code, name in (("en", "English"), ("it", "Italian")):
        txt = translate._user([c1, c2], [], [], {2: True}, name, "Arabic", "ar", src_code=code)
        assert 'Lines marked "continues": true finish the previous line\'s sentence:' in txt
        assert "where the verb comes last" not in txt

    # SOV languages (ja, ko, tr) include "where the verb comes last".
    for code, name in (("ja", "Japanese"), ("ko", "Korean"), ("tr", "Turkish")):
        txt = translate._user([c1, c2], [], [], {2: True}, name, "Arabic", "ar", src_code=code)
        assert f"(common in {name}, where the verb comes last)" in txt


def test_translate_conditional_asr_kinds_and_override_placeholders():
    def run_and_capture(cues, src_code="en", override=""):
        captured = []

        class FakeClient:
            def chat(self, model, messages, json_schema=None, temperature=0.2, reasoning="none"):
                captured.append(messages[0]["content"])
                return json.dumps({"lines": [{"id": c.id, "src": c.text[:6], "text": f"TR {c.id}"} for c in cues]})

        translate.translate(
            cues,
            FakeClient(),  # type: ignore[arg-type]
            "m",
            src_code,
            "ar",
            workers=1,
            system_prompt_override=override,
        )
        return captured[0]

    subs_only = [Cue(id=1, start=0.0, end=2.0, text="Hello there.", source="subs", kind="dialogue")]
    p_subs = run_and_capture(subs_only)
    assert "speech recognition" not in p_subs
    assert '"kind": "song"' not in p_subs

    asr_song = [
        Cue(id=1, start=0.0, end=2.0, text="Hello there.", source="asr", kind="dialogue"),
        Cue(id=2, start=2.0, end=4.0, text="La la la", source="subs", kind="song"),
    ]
    p_asr_song = run_and_capture(asr_song)
    assert "speech recognition" in p_asr_song
    assert '"kind": "song"' in p_asr_song

    override = 'Translate {src} to {tgt}. Keep {literal} and {"k": 1} intact.'
    fresh_subs = [Cue(id=1, start=0.0, end=2.0, text="Hello there.", source="subs", kind="dialogue")]
    p_ov = run_and_capture(fresh_subs, src_code="it", override=override)
    assert p_ov == 'Translate Italian to Arabic. Keep {literal} and {"k": 1} intact.'


def test_glossary_asr_note_matches_has_asr():
    from subloc.glossary import Glossary, Term

    glos = Glossary("ar", [Term("Milan", "ميلان", type="place")])

    def capture_user(source: str) -> str:
        captured = []
        cues = [Cue(id=1, start=0.0, end=2.0, text="Welcome to Milan.", source=source)]

        class FakeClient:
            def chat(self, model, messages, json_schema=None, temperature=0.2, reasoning="none"):
                captured.append(messages[1]["content"])
                return json.dumps({"lines": [{"id": 1, "src": "Welcom", "text": "مرحبًا في ميلان."}]})

        translate.translate(cues, FakeClient(), "m", "en", "ar", glossary=glos, workers=1)  # type: ignore[arg-type]
        return captured[0]

    u_subs = capture_user("subs")
    assert '"Milan" → "ميلان"' in u_subs
    assert "The text comes from speech recognition:" not in u_subs
    assert "\n\nTranslate every line below" in u_subs

    u_asr = capture_user("asr")
    assert '"Milan" → "ميلان"' in u_asr
    assert "The text comes from speech recognition:" in u_asr


def test_translate_respects_batch_context_temperature_and_prompts():
    cues = [Cue(id=i, start=float(i * 3), end=float(i * 3 + 2), text=f"Line {i}.") for i in range(1, 13)]
    calls = []

    class FakeClient:
        def chat(self, model, messages, json_schema=None, temperature=0.2, reasoning="none"):
            calls.append((messages, temperature))
            # Return every id requested in json_schema.
            lines_schema = json_schema["properties"]["lines"]
            if "prefixItems" in lines_schema:
                ids = [it["properties"]["id"]["enum"][0] for it in lines_schema["prefixItems"]]
            else:
                ids = lines_schema["items"]["properties"]["id"]["enum"]
            return json.dumps({"lines": [{"id": i, "src": f"Line {i}", "text": f"TR {i}"} for i in ids]})

    translate.translate(
        cues,
        FakeClient(),  # type: ignore[arg-type]
        "m",
        "en",
        "ar",
        title="My Clip",
        workers=1,
        batch_size=3,
        context_before=2,
        context_after=1,
        temperature=1.7,  # clamped to 1.0
        custom_instructions="Keep slang.",
        system_prompt_override="Base override.",
        video_note="Sci-fi setting.",
    )

    assert len(calls) == 4  # 12 cues / batch_size 3
    for msgs, temp in calls:
        assert temp == 1.0
        sys_msg = msgs[0]["content"]
        assert sys_msg.startswith("Base override.")
        assert "The video is titled: My Clip" in sys_msg
        assert "Additional translation instructions:\nKeep slang." in sys_msg
        assert "Context for this video:\nSci-fi setting." in sys_msg

    # Second batch (ids 4-6): context_before=2 -> lines 2 and 3; context_after=1 -> line 7.
    user_b2 = calls[1][0][1]["content"]
    assert "Line 1." not in user_b2.split("Translate every line below")[0]
    assert "Line 2." in user_b2 and "Line 3." in user_b2
    assert "Line 7." in user_b2 and "Line 8." not in user_b2

    # Check override preserves VOICES_RULE when voices present.
    vcues = [
        Cue(id=1, start=0.0, end=1.0, text="Hello.", speaker="S1", gender="male"),
        Cue(id=2, start=1.5, end=2.5, text="Hi.", speaker="S2", gender="female"),
    ]
    vcalls = []

    class FakeVoiceClient:
        def chat(self, model, messages, json_schema=None, temperature=0.2, reasoning="none"):
            vcalls.append(messages[0]["content"])
            return json.dumps(
                {
                    "lines": [
                        {"id": 1, "src": "Hello", "to": "S2", "text": "مرحبا"},
                        {"id": 2, "src": "Hi", "to": "S1", "text": "أهلا"},
                    ]
                }
            )

    translate.translate(
        vcues,
        FakeVoiceClient(),  # type: ignore[arg-type]
        "m",
        "en",
        "ar",
        workers=1,
        system_prompt_override="Custom voice prompt.",
        temperature=-0.5,  # clamped to 0.0
    )
    assert vcalls[0].startswith("Custom voice prompt.")
    assert translate.VOICES_RULE in vcalls[0]

    # Check override preserves GIVEN_RULE when all listeners are given.
    gcues = [Cue(id=1, start=0.0, end=1.0, text="Go.")]
    gcalls = []

    class FakeGivenClient:
        def chat(self, model, messages, json_schema=None, temperature=0.2, reasoning="none"):
            gcalls.append((messages[0]["content"], temperature))
            return json.dumps({"lines": [{"id": 1, "src": "Go", "to": "woman", "text": "اذهبي"}]})

    translate.translate(
        gcues,
        FakeGivenClient(),  # type: ignore[arg-type]
        "m",
        "en",
        "ar",
        workers=1,
        listeners={1: "woman"},
        system_prompt_override="Custom given prompt.",
        temperature=-0.5,
    )
    assert gcalls[0][0].startswith("Custom given prompt.")
    assert translate.GIVEN_RULE in gcalls[0][0]
    assert gcalls[0][1] == 0.0

    # NaN temperature falls back to 0.3 instead of clamping to 1.0.
    ncues = [Cue(id=1, start=0.0, end=1.0, text="Hello.")]
    ntemps = []

    class FakeNanClient:
        def chat(self, model, messages, json_schema=None, temperature=0.2, reasoning="none"):
            ntemps.append(temperature)
            return json.dumps({"lines": [{"id": 1, "src": "Hello", "text": "مرحبا"}]})

    translate.translate(
        ncues,
        FakeNanClient(),  # type: ignore[arg-type]
        "m",
        "en",
        "ar",
        workers=1,
        temperature=float("nan"),
        context_before=999,
        context_after=999,
        batch_size=999,
    )
    assert ntemps == [0.3]


def test_pipeline_forwards_options_and_api_key(monkeypatch, tmp_path):
    video = tmp_path / "ep.mp4"
    video.write_bytes(b"vid")
    ppath = pipeline.project_path(video)
    proj = Project(
        video=str(video),
        language="en",
        target_language="ar",
        cues=[Cue(id=1, start=0.0, end=2.0, text="Hello", translation="old")],
    )
    proj.save(ppath)

    client_calls = []

    class DummyClient:
        def default_model(self):
            return SimpleNamespace(id="loaded-model")

    def fake_lmstudio(url, timeout=600, api_key=""):
        client_calls.append((url, api_key))
        return DummyClient()

    monkeypatch.setattr(pipeline, "LMStudio", fake_lmstudio)
    monkeypatch.setattr(pipeline, "write_outputs", lambda *a, **k: [])

    seen = []

    def fake_translate(cues, client, model, src, tgt, **kw):
        seen.append(kw)
        for c in cues:
            c.translation = "new"

    monkeypatch.setattr(pipeline, "translate", fake_translate)

    opt = pipeline.Options(
        llm_url="http://example.local:1234",
        llm_api_key="my-key",
        batch_size=12,
        context_before=4,
        context_after=2,
        temperature=0.55,
        custom_instructions="Use formal tone.",
        system_prompt_override="Override.",
        video_note="Drama.",
    )

    # _client passes api_key for external server only.
    pipeline._client(opt)
    assert client_calls[-1] == ("http://example.local:1234", "my-key")

    class FakeEng:
        def ensure_running(self):
            return "http://127.0.0.1:9999"

    pipeline._client(pipeline.Options(engine=FakeEng(), llm_api_key="ignored"))
    assert client_calls[-1] == ("http://127.0.0.1:9999", "")

    # _translate_and_write forwards all fields.
    pipeline._translate_and_write(
        video, opt, proj, lambda: None, pipeline.Reporter(), SimpleNamespace(is_set=lambda: False), []
    )
    # retranslate_lines forwards all fields.
    pipeline.retranslate_lines(video, [1], opt)

    assert len(seen) == 2
    for kw in seen:
        assert kw["batch_size"] == 12
        assert kw["context_before"] == 4
        assert kw["context_after"] == 2
        assert kw["temperature"] == 0.55
        assert kw["custom_instructions"] == "Use formal tone."
        assert kw["system_prompt_override"] == "Override."
        assert kw["video_note"] == "Drama."


def test_service_settings_clamping_options_status_and_report(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "provider": "builtin",
                "server_api_key": "never-leak-me",
                "builtin_ctx": 999999,
                "builtin_device": "invalid",
                "batch_size": 1,
                "context_before": 99,
                "context_after": -5,
                "temperature": 2.5,
                "parallel": 9,
                "custom_instructions": "Be brief.",
                "system_prompt_override": "Sys.",
            }
        ),
        encoding="utf-8",
    )

    st = service.settings()
    assert st.builtin_ctx == 65536
    assert st.builtin_device == "auto"
    assert st.batch_size == 5
    assert st.context_before == 30
    assert st.context_after == 0
    assert st.temperature == 1.0
    assert st.parallel == 4
    assert st.server_api_key == "never-leak-me"
    assert st.custom_instructions == "Be brief."
    assert st.system_prompt_override == "Sys."

    # Non-numeric / bool / nan fall back to defaults.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "builtin_ctx": "bad",
                "builtin_device": "cpu",
                "batch_size": True,
                "context_before": None,
                "context_after": "nope",
                "temperature": "nan",
            }
        ),
        encoding="utf-8",
    )
    st2 = service.settings()
    assert st2.builtin_ctx == 8192
    assert st2.builtin_device == "cpu"
    assert st2.batch_size == 25
    assert st2.context_before == 8
    assert st2.context_after == 3
    assert st2.temperature == 0.3

    opt = service.make_options(st2)
    assert opt.engine is not None
    assert opt.engine.use_gpu is False
    assert opt.engine.ctx == 8192
    assert opt.batch_size == 25
    assert opt.context_before == 8
    assert opt.context_after == 3
    assert opt.temperature == 0.3

    # External server settings pass api_key through make_options and translator_status.
    seen_key = []

    class FakeLM:
        def __init__(self, url, timeout=600, api_key=""):
            seen_key.append(api_key)

        def list_models(self):
            return [SimpleNamespace(id="m1", loaded=True)]

    monkeypatch.setattr(llm, "LMStudio", FakeLM)
    st_srv = service.Settings(provider="server", server_url="http://srv:1234", server_api_key="tok-123")
    opt_srv = service.make_options(st_srv)
    assert opt_srv.engine is None
    assert opt_srv.llm_api_key == "tok-123"
    status = service.translator_status(st_srv)
    assert status["ready"] is True
    assert seen_key == ["tok-123"]

    # settings_report includes context/batch fields and never leaks server_api_key.
    rep = service.settings_report(st)
    assert rep["builtin_ctx"] == 65536
    assert rep["batch_size"] == 5
    assert rep["context_before"] == 30
    assert rep["context_after"] == 0
    assert "server_api_key" not in rep
    assert "never-leak-me" not in json.dumps(rep)
