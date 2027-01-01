"""Batch translation of numbered cues through a local LLM. Timestamps never leave the app."""

import json
import math
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .errors import ContextTooLong, ModelNotAvailable, SublocError, TranslatorUnavailable
from .glossary import Glossary
from .langs import LANGS, NUMBERS_RULE, SOV_LANGS, TARGET_BRIEF, clean_output, lang_name
from .llm import LMStudio
from .models import Cue
from .segment import continuation_flags
from .voices import has_voices, likely_speaker, listener_choices, roster, scenes, speaker_genders

BATCH = 25
CONTEXT_BEFORE = 8
CONTEXT_AFTER = 3
RETRIES = 2
PARALLEL = 2  # concurrent requests by default: gentle on VRAM next to a ~16 GB model
MAX_PARALLEL = 4  # user can raise it; 4 was ~2.3x throughput when VRAM had room


TO_OTHER = ["several", "unknown"]  # "to" besides a speaker id


def schema_for(batch: list[Cue], to: dict[int, list[str]] | None = None) -> dict:
    """Response format for one request. The server enforces it while generating, so the model can't
    stop after the first line (it did, reproducibly, on some batches: 0/3 complete answers without
    the item count, 3/3 with it) and can't invent ids. "src" (the line's first words, copied) anchors
    each translation to its own line and lets _parse detect lines that slid onto a neighbour.
    With `to` (cue id → who it can be spoken to: its scene's people), each item first names who the line is for:
    deciding the addressee before writing makes the model pick the right gender and number for "you". Then every
    position gets its own schema (prefixItems: llama.cpp, so LM Studio and the built-in translator, enforce it;
    with `items` beside it they ignore it): its own id, and a "to" from its own scene that can't be the line's own
    speaker (small models chose that on messy speaker labels)."""
    ids = [c.id for c in batch]

    def item(id_enum: list[int], to_enum: list[str] | None) -> dict:
        props: dict = {"id": {"type": "integer", "enum": id_enum}, "src": {"type": "string"}}
        if to_enum is not None:
            props["to"] = {"type": "string", "enum": to_enum}
        props["text"] = {"type": "string"}
        return {"type": "object", "properties": props, "required": list(props)}

    lines: dict = {"type": "array", "minItems": len(ids), "maxItems": len(ids)}
    if to is None:
        lines["items"] = item(ids, None)
    else:
        lines["prefixItems"] = [item([c.id], to[c.id]) for c in batch]
    return {"type": "object", "properties": {"lines": lines}, "required": ["lines"]}


VOICES_RULE = (
    'Lines may say who speaks ("speaker", e.g. "S1") and how the voice sounds ("voice": "man" or "woman", '
    'measured from the audio; missing = not known); "people" lists who speaks in each scene. For every line, '
    'first decide who it is spoken to and put that in "to": a speaker id, "several" when it speaks to more than '
    'one person, or "unknown" (also when it speaks to nobody in particular). Then translate it accordingly: '
    'words for the listener (you, your, commands) take the gender and number of the person in "to" (a woman: '
    "feminine forms; several people: plural), and words about the speaker (I am tired, I am sure) take the "
    "speaker's own voice. \"to\" is never the line's own speaker. Clues: in a scene with two speakers each talks "
    "to the other; the next person to speak is usually the one who was addressed; a name said to someone names "
    "the listener. People who listen without speaking are not in the list: a line to a group, team or crowd "
    '("all of you", "guys", "everyone", or a speech) is "several", and so are the lines after it until someone '
    "else is clearly addressed. When the listener or their gender is unknown, use the masculine singular."
)


GIVEN_RULE = (
    'Lines may say who speaks ("speaker", e.g. "S1"), how the voice sounds ("voice": "man" or "woman", measured '
    'from the audio) and who the line is spoken to ("to": a speaker id, "man" or "woman" for one person of that '
    'gender, or "several" for more than one person; "to_voice": that person\'s voice), worked out from the whole '
    "scene or set by the user; missing = not known. Words for the "
    'listener (you, your, commands) take the gender and number of the person in "to" (a woman: feminine '
    "forms; several people: plural), and words about the speaker (I am tired, I am sure) take the speaker's own "
    "voice. When the listener or their gender is not known, use the masculine singular."
)


def default_system_prompt(
    src: str,
    tgt: str,
    tgt_code: str,
    title: str | None = None,
    voices: bool = False,
    given: bool = False,
    *,
    has_asr: bool = False,
    has_special_kinds: bool = False,
) -> str:
    lines = [
        f"You are a professional subtitle translator translating video subtitles from {src} into {tgt}.",
        "",
        "Core rules:",
        (
            "- Translate every line completely from start to finish — preserve every clause, detail, fact, and "
            "nuance. Never summarize, abbreviate, or leave any part of a line untranslated."
        ),
        (
            "- Write natural, idiomatic, grammatically correct spoken dialogue that captures the real meaning "
            "and idioms — avoid stiff literal calques."
        ),
        (
            "- Match the speaker's tone, emotion, and register (casual, polite, rude, humorous, dramatic), "
            "preserving interruptions or pauses (..., —) naturally."
        ),
        f"- Output ONLY the translation in {tgt}. Never add notes, brackets, or explanations.",
        f"- {NUMBERS_RULE}",
    ]
    if has_asr:
        lines.append(
            "- Input comes from speech recognition and may contain phonetic mishearings, split/merged words, "
            "or broken punctuation; infer the intended spoken meaning from surrounding context."
        )
    if src == LANGS["mixed"]:
        lines.append('- The speech switches language; each line states its language in "lang".')
    if has_special_kinds:
        lines.append(
            '- Lines with "kind": "song" are song lyrics (translate poetically as lyrics); '
            '"kind": "caption" are on-screen signs or notes.'
        )
    if tgt_code in TARGET_BRIEF:
        lines.extend(["", f"{tgt} subtitle style:", TARGET_BRIEF[tgt_code]])
    elif not voices and not given:
        lines.append(
            '- Resolve pronouns, grammatical number, and gender from context: use plural when "you" '
            "addresses several people, and match the listener's gender when context shows it."
        )
    s = "\n".join(lines)
    if voices and not given:
        s += "\n\n" + VOICES_RULE
    elif given:  # every line's listener decided beforehand (the scene pass), or no voices: only what the user set
        s += "\n\n" + GIVEN_RULE
    if title:
        s += f"\n\nThe video is titled: {title}"
    return s


_system = default_system_prompt


def _batches(cues: list[Cue], batch_size: int = BATCH) -> list[list[Cue]]:
    """Batches of ~batch_size cues that never cut a sentence group in half."""
    size = max(1, batch_size)
    out: list[list[Cue]] = []
    cur: list[Cue] = []
    for c, cont in zip(cues, continuation_flags(cues), strict=True):
        if len(cur) >= size and not cont:
            out.append(cur)
            cur = []
        cur.append(c)
    if cur:
        out.append(cur)
    return out


VOICE = {"male": "man", "female": "woman"}


@dataclass
class Who:
    """Who speaks (subloc.voices): each cue's scene, who speaks in each scene, each speaker's overall voice."""

    scene: dict[int, int]  # cue id → scene number
    people: dict[int, list[str]]  # scene → speaker ids
    voice: dict[str, str | None]  # speaker → "male" / "female" / None

    @classmethod
    def of(cls, cues: list[Cue]) -> "Who | None":
        if not has_voices(cues):
            return None
        scene_of = scenes(cues)
        return cls({c.id: n for c, n in zip(cues, scene_of, strict=True)}, roster(cues, scene_of),
                   speaker_genders(cues))  # fmt: skip

    def speaker(self, c: Cue) -> str | None:
        return likely_speaker(c, self.people.get(self.scene[c.id], []), self.voice)

    def choices(self, c: Cue) -> list[str]:
        return listener_choices(c, self.people.get(self.scene[c.id], []), self.voice)

    def people_text(self, batch: list[Cue]) -> str:
        rows = []
        for n in dict.fromkeys(self.scene[c.id] for c in batch):
            names = [f"{s} ({VOICE[g]})" if (g := self.voice.get(s)) else s for s in self.people.get(n, [])]
            rows.append(f"scene {n}: " + (", ".join(names) or "nobody known"))
        return "People speaking (voice from the audio):\n" + "\n".join(rows)


def _tag(c: Cue, who: "Who | None") -> str:
    speaker = who.speaker(c) if who is not None else None
    return f"[{speaker}] " if speaker else ""


def _user(
    batch: list[Cue],
    before: list[Cue],
    after: list[Cue],
    continues: dict[int, bool],
    src: str,
    tgt: str,
    tgt_code: str | None = None,
    who: Who | None = None,
    given: dict[int, str | None] | None = None,
    all_given: bool = True,
    src_code: str | None = None,
) -> str:
    """`continues`: cue id → is the rest of the previous cue's sentence (see continuation_flags).
    `who`: speakers and voices; then each line says who speaks and the answer says who it is spoken to, unless
    `given` already says that (subloc.addressee: decided over whole scenes)."""
    lines = []
    for c in batch:
        item: dict = {"id": c.id, "text": c.text}
        if who is not None:
            item["scene"] = who.scene[c.id]
            if speaker := who.speaker(c):
                item["speaker"] = speaker
            if c.gender in VOICE:
                item["voice"] = VOICE[c.gender]
        if given is not None and (to := given.get(c.id)):
            item["to"] = to
            heard = to if to in ("man", "woman") else VOICE.get((who.voice.get(to) if who else None) or "")
            if heard:
                item["to_voice"] = heard
        if c.lang and src == LANGS["mixed"]:
            item["lang"] = lang_name(c.lang)
        if c.kind in ("song", "caption"):
            item["kind"] = c.kind
        if continues.get(c.id):
            item["continues"] = True
        lines.append(json.dumps(item, ensure_ascii=False))

    parts = []
    if before:
        # Pairs when the previous batch is already done; source only when it is being translated in parallel.
        prev = "\n".join(
            f"{_tag(c, who)}{src}: {c.text}\n{tgt}: {c.translation}"
            if c.translation
            else f"{_tag(c, who)}{src}: {c.text}"
            for c in before
        )
        parts.append(f"CONTEXT ONLY — previous lines, do not translate or repeat:\n{prev}")
    if after:
        parts.append("CONTEXT ONLY — upcoming lines, do not translate:\n"
                     + "\n".join(_tag(c, who) + c.text for c in after))  # fmt: skip
    if who is not None:
        parts.append(who.people_text(batch))
    cont_note = ""
    if any(continues.get(c.id) for c in batch):
        if src_code in SOV_LANGS:
            cont_note = (
                f'Lines marked "continues": true finish the previous line\'s sentence (common in {src}, '
                "where the verb comes last): translate the sentence as a whole, keeping each part's meaning "
                f"in its own id and moving words between those lines only where {tgt} grammar requires it.\n"
            )
        else:
            cont_note = (
                'Lines marked "continues": true finish the previous line\'s sentence: translate the sentence '
                "as a whole, keeping each part's meaning in its own id and moving words between those lines "
                f"only where {tgt} grammar requires it.\n"
            )
    parts.append(
        f"Translate every line below completely into {tgt}. Return exactly one output item per id, same ids, "
        f"in the same order. Never merge several ids into one item, never skip an id, and translate every "
        f"clause from start to finish.\n"
        f'For each item, copy the opening words of THAT line\'s original text into "src", '
        + (
            (
                'then who the line is spoken to in "to", '
                if given is None
                else 'then the line\'s "to" again in "to" ("unknown" when it has none), '
                if all_given
                else 'then who the line is spoken to in "to" (the line\'s own "to" again when it has one), '
            )
            if who is not None or given is not None
            else ""
        )
        + 'then write the full, complete translation of that entire line in "text".\n'
        + cont_note
        + "\n"
        + "\n".join(lines)
    )
    return "\n\n".join(parts)


_OBJ = re.compile(r"\{[^{}]*\}")


def _items(content: str) -> list[tuple[int, str, str]]:
    """(id, src, text) in the order the model wrote them. Falls back to salvaging every complete item
    when the JSON is broken or cut off."""
    content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
    try:
        raw = json.loads(content)["lines"]
    except (ValueError, KeyError, TypeError):
        raw = []
        for obj in _OBJ.findall(content):
            try:
                raw.append(json.loads(obj))
            except ValueError:
                continue
    out = []
    for x in raw:
        try:
            out.append((int(x["id"]), str(x.get("src", "")).strip(), str(x["text"]).strip()))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _targets(content: str) -> dict[int, str]:
    """id → "to" (who the line is spoken to), from an answer that has it."""
    out = {}
    for obj in _OBJ.findall(content):
        try:
            x = json.loads(obj)
            if x.get("to"):
                out[int(x["id"])] = str(x["to"])
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return out


def _norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", s.lower())


def anchored(src_echo: str, line: str) -> bool:
    """Does the model's copy of a line's start really come from that line? False means the translation
    slid onto the wrong line. No copy at all (servers without enforced formats) can't be checked: accept."""
    echo = _norm(src_echo)[:6]
    return not echo or echo in _norm(line)


def _parse(content: str, batch: list[Cue] | None = None) -> dict[int, str]:
    """Map id → translation, dropping lines whose "src" copy doesn't match (they are asked again).
    With `batch`, also repair miswritten ids by position (e.g. 503 for 533) when the count is right."""
    items = _items(content)
    if batch is None:
        return {i: t for i, _, t in items}
    text_of = {c.id: c.text for c in batch}
    want = [c.id for c in batch]
    if len(items) == len(want):
        returned = [i for i, _, _ in items]
        fixed = [w if (r not in want or returned.count(r) > 1) else r for r, w in zip(returned, want, strict=True)]
        if sorted(fixed) == sorted(want):
            items = [(i, src, t) for i, (_, src, t) in zip(fixed, items, strict=True)]
    # A one-line request can't slide onto a neighbour, so its copy isn't checked (models sometimes copy a
    # context line there instead, which would wrongly drop a correct translation).
    check = len(want) > 1
    return {i: t for i, src, t in items if i in text_of and t and (not check or anchored(src, text_of[i]))}


def translate(
    cues: list[Cue],
    client: LMStudio,
    model: str,
    src_code: str | None,
    tgt_code: str,
    title: str | None = None,
    glossary: Glossary | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_batch_done: Callable[[], None] | None = None,
    log: Callable[[str], None] = print,
    workers: int = PARALLEL,
    should_stop: Callable[[], bool] = lambda: False,
    listeners: dict[int, str | None] | None = None,
    batch_size: int = BATCH,
    context_before: int = CONTEXT_BEFORE,
    context_after: int = CONTEXT_AFTER,
    temperature: float = 0.3,
    custom_instructions: str = "",
    system_prompt_override: str = "",
    video_note: str = "",
) -> None:
    """Fill cue.translation in place. Skips cues already translated (resume). `listeners` (subloc.addressee):
    who each line is spoken to, decided beforehand; without it the answer says that too."""
    src, tgt = lang_name(src_code), lang_name(tgt_code)
    who = Who.of(cues)  # speakers and voices known (subloc.voices): the answer also says who each line is to
    given = listeners or None  # also without voices: listeners the user set by hand (pipeline.retranslate_lines)
    # All lines decided beforehand (the scene pass) → the rule for given listeners. Only some (the user's own
    # choices) → with voices the translator still decides the others, and copies the given ones.
    all_given = given is not None and (who is None or all(c.id in given for c in cues))
    has_asr = any(c.source == "asr" for c in cues)
    has_special_kinds = any(c.kind in ("song", "caption") for c in cues)
    if system_prompt_override.strip():
        system = system_prompt_override.strip().replace("{src}", src).replace("{tgt}", tgt)
        if who is not None and not all_given:
            system += "\n\n" + VOICES_RULE
        elif all_given:
            system += "\n\n" + GIVEN_RULE
        if title:
            system += f"\n\nThe video is titled: {title}"
    else:
        system = default_system_prompt(
            src,
            tgt,
            tgt_code,
            title,
            voices=who is not None,
            given=all_given,
            has_asr=has_asr,
            has_special_kinds=has_special_kinds,
        )
    if given is not None and not all_given:
        system += (
            '\n\nSome lines already say who they are spoken to ("to", with "to_voice"), set by the user: for '
            'those, write that "to" again and use it.'
        )
    if custom_instructions.strip():
        system += f"\n\nAdditional translation instructions:\n{custom_instructions.strip()}"
    if video_note.strip():
        system += f"\n\nContext for this video:\n{video_note.strip()}"
    raw_temp = float(temperature)
    temp = max(0.0, min(1.0, raw_temp)) if math.isfinite(raw_temp) else 0.3
    before_n = max(0, min(30, int(context_before)))
    after_n = max(0, min(15, int(context_after)))
    size_n = max(1, min(60, int(batch_size)))
    pos = {c.id: i for i, c in enumerate(cues)}
    flags = {c.id: f for c, f in zip(cues, continuation_flags(cues), strict=True)}

    plain = [False]  # the server refused the per-line answer format once: ask the plain way from then on

    def ask(msgs: list[dict], batch: list[Cue], to: dict[int, list[str]] | None) -> str:
        """The per-line format ("to", prefixItems) is enforced by llama.cpp (LM Studio, the built-in
        translator); a server that rejects it gets the plain format, so voices never cost a translation."""
        if to is not None and not plain[0]:
            try:
                return client.chat(model, msgs, json_schema=schema_for(batch, to), temperature=temp, reasoning="none")
            except (ContextTooLong, TranslatorUnavailable, ModelNotAvailable):
                raise
            except SublocError as e:
                plain[0] = True
                log(f"  the translator didn't accept the speaker format ({e}); translating without it")
        return client.chat(model, msgs, json_schema=schema_for(batch), temperature=temp, reasoning="none")

    def call(batch: list[Cue]) -> dict[int, str]:
        i0, i1 = pos[batch[0].id], pos[batch[-1].id]
        before = cues[max(0, i0 - before_n) : i0]
        after = cues[i1 + 1 : i1 + 1 + after_n]
        ids = {c.id for c in batch}
        # Only mark a continuation when the cue it continues is in this same request.
        cont = {c.id: flags[c.id] and pos[c.id] > 0 and cues[pos[c.id] - 1].id in ids for c in batch}
        user = _user(batch, before, after, cont, src, tgt, tgt_code, who, given, all_given, src_code)
        if glossary:
            # Only the names that occur here (glossary may be large; keeps prompts small and focused).
            names = glossary.relevant(" ".join(c.text for c in [*before, *batch, *after]))
            if names:
                rules = "\n".join(
                    f'- "{k}" → "{v}"' + (f" ({VOICE[g]})" if (g := glossary.gender_of(k)) in VOICE else "")
                    for k, v in names.items()
                )
                asr_note = (
                    "The text comes from speech recognition: if a listed term clearly makes no sense as a "
                    "name in a line, it was probably a misheard ordinary word, so translate the meaning.\n"
                    if has_asr
                    else ""
                )
                user = (
                    f"Names and terms — use these spellings whenever the word is that name or term:\n{rules}\n"
                    f"{asr_note}\n{user}"
                )
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        to: dict[int, list[str]] | None = None
        if who is not None or given is not None:
            to = {}
            for c in batch:
                if given is not None and c.id in given:  # decided beforehand: written again before the translation
                    to[c.id] = [given[c.id] or "unknown"]
                elif who is not None and not all_given:
                    to[c.id] = who.choices(c) + TO_OTHER
                else:
                    to[c.id] = ["unknown"]
        raw = ask(msgs, batch, to)
        got = {i: clean_output(t, tgt_code) for i, t in _parse(raw, batch).items()}
        targets = _targets(raw) if who is not None else {}
        for c in batch:
            if c.id not in got:
                continue
            if given is not None and c.id in given:
                c.to = given[c.id]
            elif who is not None:
                c.to = None if targets.get(c.id, "unknown") == "unknown" else targets[c.id]
        return got

    def call_fitting(batch: list[Cue]) -> dict[int, str]:
        """call(), halving the batch whenever it doesn't fit the model's context window."""
        try:
            return call(batch)
        except ContextTooLong:
            if len(batch) == 1:
                raise
            mid = len(batch) // 2
            return {**call_fitting(batch[:mid]), **call_fitting(batch[mid:])}

    fatal: list[Exception] = []  # translator gone / model missing: stop everything, keep progress
    stopped = lambda: should_stop() or bool(fatal)  # noqa: E731

    lock = threading.Lock()
    done = sum(1 for c in cues if c.translation)

    def run_batch(todo: list[Cue]) -> None:
        nonlocal done
        if stopped():
            return
        # Keep every good line from each answer; only ask again for what's still missing
        # (re-asked lines now see their translated neighbours as context).
        remaining = todo
        for attempt in range(RETRIES + 1):
            if not remaining or stopped():
                break
            try:
                got = call_fitting(remaining)
            except (TranslatorUnavailable, ModelNotAvailable) as e:
                fatal.append(e)
                return
            except Exception as e:  # unusable output, a one-off server error
                log(f"  lines {remaining[0].id}-{remaining[-1].id}: {type(e).__name__}: {e}, retrying")
                time.sleep(1.5 * (attempt + 1))
                continue
            for c in remaining:
                if got.get(c.id):
                    c.translation = got[c.id]
            missing = [c for c in remaining if not c.translation]
            if missing:
                log(
                    f"  lines {remaining[0].id}-{remaining[-1].id}: {len(missing)} of {len(remaining)} "
                    f"missing, asking again for those"
                )
            remaining = missing
        # Fallback: one line at a time for anything still missing.
        for c in todo:
            if c.translation or stopped():
                continue
            try:
                c.translation = call([c]).get(c.id) or None
            except (TranslatorUnavailable, ModelNotAvailable) as e:
                fatal.append(e)
                return
            except Exception as e:
                log(f"  line {c.id} failed: {e}")
        with lock:
            done += len(todo)
            if on_progress:
                on_progress(done, len(cues))
            if on_batch_done:
                on_batch_done()

    batches = [todo for b in _batches(cues, size_n) if (todo := [c for c in b if not c.translation])]
    if not batches:
        return
    # First batch alone so the next ones start with real translated context (names, tone).
    run_batch(batches[0])
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for f in [ex.submit(run_batch, b) for b in batches[1:]]:
            f.result()
    if fatal:
        raise fatal[0]
