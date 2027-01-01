# Subloc — notes for development sessions

Local, private subtitle app: Whisper transcribes, a local LLM translates (Arabic first, any language), with
styles, in-app player, burn-in, English/Arabic UI and a first-run setup. Windows, Python 3.12, PySide6.
Public repo: https://github.com/Faadred/Subloc (GPL-3.0-or-later). Design + history of decisions: `PLAN.md`.
GitHub user renamed FEzio78 → Faadred on 2026-11-02 (remote, noreply e-mail `31814579+Faadred@…` and all links
updated). Old URLs redirect; the 0.2.1 updater still asks `FEzio78/Subloc` and works only through that redirect, so
the old name must never host a `Subloc` repo (the user should hold it with an empty placeholder account).

## Commands

```powershell
. .\env.ps1 -Setup                          # env inside the folder (.tools/, .venv/)
.venv\Scripts\python tools\fetch_vendor.py  # llama.cpp + libmpv into vendor/ (git-ignored)
.\Subloc.bat                                # app (first launch opens Setup)
.venv\Scripts\python -m subloc translate VIDEO_OR_FOLDER --to ar   # CLI: docs/cli.md (every command takes --json)
.venv\Scripts\python -m subloc mcp                                # MCP server for agents: docs/agents.md
.venv\Scripts\python -m pytest ; .venv\Scripts\python -m ruff check . ; .venv\Scripts\python -m ruff format . ; .venv\Scripts\python -m mypy subloc
.venv\Scripts\python tools\make_screenshots.py   # README images from a synthetic demo
.venv\Scripts\python tools\build.py             # dist\Subloc (Subloc.exe + subloc-cli.exe) + installer (Inno Setup 6)
```

All four checks must pass before committing.

## Branches

- `main` = the working, released app. Don't develop on it.
- `dev` = testing phase: new work is committed here, tested in the real app, then merged into `main` when the
  user says so (`git switch main; git merge --ff-only dev`). Pushed to GitHub (`origin/dev`, 2026-10-24, the
  user asked); CI runs only on `main` and pull requests. Before pushing: noreply author, no personal paths, and
  nothing from `vids/` (no media, subtitles, dialogue or character names) in files or commit messages.
- `dev-backup` (local only, never push): `dev` before its history was rewritten to drop character names.
- `private-history` is never pushed.
- `promo` (local only; push only if the user asks): the promo-video experiment, `tools/make_promo.py` →
  `dist/promo/*.mp4`. Kept off `dev` until the user decides on it.

## Layout

- Engine: `media` (ffprobe, sync-safe audio decode, fingerprint) · `tinyasr` (default fast CPU ASR via bundled `vendor/tinyasr/tinyasr.dll`, pinned HF packs, multi-window `tinylid`, quiet-speech rescue) · `asr` (delegates `"tinyasr"` to `tinyasr`, else Whisper, language vote, mixed mode) ·
  `segment` · `subparse` · `glossary` (name list per folder, people's genders) · `voices` (speaker + man/woman
  voice per line, fingerprints, scenes) · `addressee` (optional scene-first listener pass) · `translate` (batches, enforced JSON with exact
  count + id enum, `src` anchoring, retries, parallel) · `llm` (OpenAI-compatible client) · `engine`
  (built-in llama-server) · `pipeline` (one video, caching) · `batch` · `style`/`burn`/`subtitles` (outputs) ·
  `catalog`/`hardware`/`download`/`config` (setup) · `hub` (Hugging Face model search, fit for this PC, checked
  download) · `llama` (engine updates: llama.cpp's stable release → checked Windows builds, `--version` check,
  swap, Undo) · `recent` (Home list) · `library` (folder index, scans) · `posters` (local-first cover lookup +
  opt-in TVMaze/AniList/iTunes fetcher with smart dash/colon title matching & local cache) ·
  `proc` (every process starts here, hidden: no console windows; test enforces) · `power` ·
  `service` (no-window layer: app settings, jobs, JSON reports; used by `cli` and `mcp_server`) · `busy`
  (one GPU job at a time across window, CLI and agents: OS file lock) · `cli` · `mcp_server` (MCP over stdio,
  protocol hand-written, no extra packages).
- UI (`subloc/ui`): `models_dialog` (Find more models) · `whats_new` (one-time Subloc-Gemma4-E4B upgrade
  prompt & Q4_K_M/Q6_K switcher) · `translator_dialog` (Built-in vs External server,
  context limits, API key, dialogue context, instructions, advanced temperature/system prompt, engine updates) ·
  `app` (main window: wiring, job, player, export) + its parts `home_ctl` (recent list),
  `library_ctl` (scans, watching), `queue_ctl` (queue, busy lock, power, notifications) · `pages` (Home, Job,
  Queue, Settings + About) · `library_page` · `library_cards` (2:3 poster cards, title-only fallback,
  multi-season show detail, opt-in poster banner, existing-subtitles dialog) · `widgets` (incl. Banner, Toast) · `icons` (Lucide SVGs in
  `assets/icons`, recoloured) · `shortcuts` (one list: keys + F1 window) · `intro` · `lines` · `player` (libmpv) ·
  `style_dialog` · `setup` (wizard) · `i18n` (Arabic table) · `theme`.
- UI rules: no emoji as icons (use `icons.icon(name, colour)`); messages that need no answer are toasts
  (`self.toast(...)`), questions and real errors stay dialogs.
- App data while developing (git-ignored): `config.json`, `recent.json`, `library.json`, `queue.json`, `busy.lock`,
  `thumbs/`, `library_posters/`, `logs/`.

## Rules (hard-won)

- Never commit or upload media, frames or subtitles of real videos; `vids/` is private test media.
- The LLM never sees timestamps; lines are matched back by id and checked.
- UI text: `tr()` for dynamic/drawn text, static widgets are translated by `translate_tree`; add Arabic to `i18n.py`.
- Never name attributes after Qt methods (`style`, `size`, `screen`, `thread`, `done`…) — test enforces.
- Write direction marks as escapes (`"\u200f"`, `"\u2066"`…), never raw — test enforces. The Edit/Write
  tools turn escapes into raw characters: after writing one, check with grep and fix with a script (`chr(92)`).
- Arabic output: MSA, standard Arabic letters only, numbers/model codes as spoken digits (Eight-Six → 86);
  feminine "you" with a visible ي, not a kasra (أنتي، لكي، يمكنكي، كنتي: the user's choice, `langs.visible_feminine`).
- Defaults the user chose: 2 parallel translation requests (1–4 selectable); the user picks models.

## Status (2027-01-01)

**v0.4.0 released** (https://github.com/Faadred/Subloc/releases/tag/v0.4.0, tag on `f7f546c`, `main` = `dev`):
installer `Subloc-0.4.0-setup.exe`, 159.5 MB, SHA-256 `24c8a6aa…be42f642` (GitHub's digest matched; CI green;
silent `%TEMP%` install/CLI/app/uninstall tested; live `subloc.update.latest()` reads v0.4.0 as installable;
notes: `dist/release-notes-v0.4.0.md`).
- `Subloc-Gemma4-E4B` default on Hugging Face (`Faadred/Subloc-Gemma4-E4B`), `TranslatorDialog`, `v3` prompt,
  `WhatsNewDialog`, Library Poster Cards + multi-season drill-down + opt-in posters, additional `.subloc.srt`,
  single-file default export, and `Finetune/` workspace.
- Default speech recognition switched to **TinyASR** (`subloc/tinyasr.py` + `vendor/tinyasr/tinyasr.dll`, Apache-2.0,
  built by `tools/fetch_vendor.py`, bundled in installer): fast CPU inference (96-min film in ~70s, 0 VRAM),
  multi-window `tinylid` language detection, common packs pre-installed in Setup (~0.24 GB), extra languages
  fetched on demand (~35 MB), and quiet-speech rescue pass (92.4% coverage vs 89.3% before, +0.1% extra on the
  scored film). Whisper (`large-v3`, `medium`, `small`) stays selectable in Home, Settings, and `--quality`.
- Default built-in translator switched to **`Subloc-Gemma4-E4B`** (`Faadred/Subloc-Gemma4-E4B`, Apache 2.0,
  `Q4_K_M` default + `Q6_K` higher-precision catalog option; legacy `"gemma-4-e4b"` HauhauCS entry kept for
  backward compatibility). Added one-time **`WhatsNewDialog`** (`subloc/ui/whats_new.py`) + `Subloc models…`
  button in `TranslatorDialog` so existing users on older models can upgrade to Q4_K_M or Q6_K in 1 click.
- Simplified 4-step Setup (Welcome → Translator → Install → Done); removed the 3-card "Your PC" screen.
- Settings → **Extra features** collapsible section (collapsed and all **Off** by default: Keep names consistent,
  Speakers and voices, Who is spoken to; voice models download only when asked).
- Fixed `_restore()` signal-reentrancy bug that overwrote `parallel`, `glossary`, and `voices` on startup.
- Added **Redo** menu on finished videos (`Re-translate only`, `Listen & translate again` with TinyASR/Whisper,
  `Choose tracks & start over`).
- **Backend, CI & engine fixes:** split `.github/workflows/ci.yml` steps, `llama._check` CUDA PATH fix,
  `BuiltinEngine` log handle + lock + `use_gpu=False` fix (plus clamping), `burn.py` `audio_track`, `TinyASR`
  cancel threading, server-agnostic `llm.py` with optional Bearer `api_key` and error scrubbing (incl.
  `list_models`).
- **Unified `config.json` & single-instance:** one-time migration from `QSettings` into `config.json`;
  `service.py` is free of `PySide6` (GUI, CLI, and MCP share one config); single-instance support via
  `QLocalServer`/`QLocalSocket` hands extra files opened from Explorer to the running window.
- **UI & RTL polish:** `StageBox`/`QueueDelegate`/`LineDelegate` `AlignAbsolute`, `check-dark.svg` checkboxes,
  `chevron-up.svg` spinboxes, RTL `menu-indicator`, non-clipping `LineEditor` with `Ctrl+Enter`/`Esc` shortcuts
  and built-in player `_play_from` (`Play from here`), `FitCombo` anti-elision popups, `TopBar` active-video
  pill, `JobPage` Back button + line search/filter (incl. untranslated) + `Shift subtitle timing` (`±s`) +
  optional per-video `video_note`, `StyleDialog` cached resize + numeric slider labels + target-aware font
  system, `SetupWizard` preserving `speech_model`, and `LinesView` resetting `editing_id` on model reset.
- **New `subloc/ui/translator_dialog.py` (`TranslatorDialog`):** single dialog to switch Built-in vs External
  server (preserving `server_url` when saving built-in), pick local models, set context limit (`4K–32K` with
  total hint), GPU/CPU, parallel requests, `llama.cpp` updates, optional API key (show/hide), dialogue context
  presets/custom, extra translation instructions, and collapsible Temperature + System prompt (`{src}`/`{tgt}`
  placeholders). Clamps corrupt config fields and scrubs API key in test errors.
- **Upgraded `v3` translation prompt (`subloc/translate.py` + `subloc/langs.py`):** completeness-first Rule #1,
  Netflix/Prime natural Arabic, full foreign proper-noun Arabization, removed per-line `max_chars` & length-cap
  cues that caused 4B truncations, deduplicated Arabic letter rule, conditional `has_asr`/`has_special_kinds`/
  `continues` + `SOV_LANGS`. Verified across Italian + English podcast + 880-line English movie.
- **New `Finetune/` workspace:** Phase 1 (1,885 validated batches / 44,203 cues distilled locally via Apache-2.0
  `gemma-4-26B-A4B-it`) and Phase 2 (Heretic Trial 31 + Unsloth BF16 LoRA SFT + multilingual `imatrix` +
  non-thinking `chat_template.jinja` 3× speedup to `4.78s/batch`, `20/20` completeness) are complete and
  published as `https://huggingface.co/Faadred/Subloc-Gemma4-E4B` (`Q4_K_M` default + `Q6_K` option, Apache-2.0);
  optional next phase is `v1.0` (10k–15k batches + DPO).

## Status (2026-11-02)

**v0.2.2 released** (https://github.com/Faadred/Subloc/releases/tag/v0.2.2, tag on `7433466`, `main` = `dev`):
installer `Subloc-0.2.2-setup.exe`, 159 MB, SHA-256 `94cc8cb8…4ba8f878` (GitHub's digest matched). What's new: Find
more models (Hugging Face) and translator engine updates (Next 4), links to Faadred. The installer still bundles
llama.cpp b11457; b11960 is one click away. Tested: the released 0.2.1 updated itself to 0.2.2 (local feed), fresh
install, window opens, both `FEzio78/…` and `Faadred/…` API addresses offer 0.2.2. Notes: `dist/release-notes-v0.2.2.md`.
Not yet done: the user's own hands-on test of the new windows (they'll report back).

## Status (2026-10-25)

**v0.2.1 released** (https://github.com/Faadred/Subloc/releases/tag/v0.2.1, tag on `1bb166b`, `main` = `dev`):
installer `Subloc-0.2.1-setup.exe`, 159 MB, SHA-256 `3a3ce507…740915d5` (GitHub's digest matched). One change:
the in-app updater (Next 0). Tested: update over the released 0.2.0 (in place, one uninstall entry, window opens),
and the updater end to end. From 0.2.1 on, users update from inside the app; 0.2.0 users install 0.2.1 by hand.
Notes: `dist/release-notes-v0.2.1.md` (git-ignored). The live check reads v0.2.1 as installable.

## Status (2026-10-24)

**v0.2.0 released** (https://github.com/Faadred/Subloc/releases/tag/v0.2.0, tag on `769dc79`, `main` = `dev`):
installer `Subloc-0.2.0-setup.exe`, 159 MB, SHA-256 `1bc609f2…a04668e4` (GitHub's digest matched). Tested: fresh
install (a clip end to end to Arabic, window opens) and update over 0.1.0 (in place, old `_internal` cleared, one
uninstall entry). What's new: speakers and voices, who is spoken to, visible feminine ي, "Spoken to" fix, names
with gender, quiet-speech second listen (PLAN.md 2.7, 2.8). Notes: `dist/release-notes-v0.2.0.md` (git-ignored).
Lesson: run the tests with an empty `SUBLOC_DATA` too — CI has no models (a test once loaded a real one).

## Status (2026-10-22)

**v0.1.0 released** (https://github.com/Faadred/Subloc/releases/tag/v0.1.0, tag on `5aebb79`): installer
`Subloc-0.1.0-setup.exe`, 154 MB, notes in Arabic and English.

Done: engine quality pass on 11 real videos / 9 languages (0 missing lines), built-in translator, Setup wizard,
UI in English + Arabic, styles with libass preview, player, burn-in. Home = New project + Recent projects;
Library tab (folders scanned once, Refresh by hand, optional watching); queue kept between sessions, Stop,
keep-awake, notification, optional sleep/shut down after it (60 s countdown, never remembered); no console
windows; logo (Plex Serif S) + opening animation (`ui/intro`, can be turned off); Lucide icons, toasts,
keyboard shortcuts (F1), About; CLI with sub-commands + `--json`, MCP server, shared busy lock. Subtitles in
any of the 17 spoken languages; line width and wrapping per script (`langs.LINE_WIDTH`: ja 13, zh/ko 16, else
42; zh/ja break between characters); same language in and out = the transcript is the result.

Installer (`tools/build.py`, `installer/`): PyInstaller onedir (~0.7 GB: Subloc.exe + subloc-cli.exe) +
Inno Setup, per-user, English + Arabic, Explorer "Make subtitles with Subloc". Bundles llama.cpp's Vulkan build
(llama-server only), libmpv, FFmpeg 9.0.2 (GPL essentials). Setup downloads on NVIDIA PCs only: CUDA libs
(`cuda.py`, pins = uv.lock, test enforces) unless NVIDIA's own CUDA 12 + cuDNN 9 are installed
(`cuda.system_dirs`), and llama.cpp's CUDA build when the built-in translator is chosen. Whisper already in
the standard HF cache is used (`asr.local_model`). The installed app keeps only Windows/NVIDIA folders on its
PATH from its first runtime hook (`installer/rth_system_path.py`): other programs' DLLs on PATH crashed it
(R6034).

## Releasing

1. Bump `version` in `pyproject.toml`; all four checks pass; commit and push `main` (only `main`, never
   `private-history`); GitHub Actions must pass.
2. `.venv\Scripts\python tools\build.py` → `dist\Subloc-<version>-setup.exe`; install it silently into a temp
   folder, open the app, uninstall (`/VERYSILENT /CURRENTUSER /DIR=… /TASKS=""`).
3. Notes in Arabic first, then English, with the installer's SHA-256; show them to the user before publishing.
4. Before publishing, check the commits: noreply author, no personal paths/e-mail, no media, logs or data files.
5. `gh release create v<version> dist\Subloc-<version>-setup.exe --target <full commit id> --title
   "Subloc <version>" --notes-file …` (a short commit id is rejected); compare GitHub's asset digest.

## Next

**Where we left off (2027-01-01):** v0.4.0 is out on GitHub Releases (`f7f546c`, CI green) and
`Subloc-Gemma4-E4B` (`Q4_K_M` + `Q6_K`) is live on Hugging Face (`Faadred/Subloc-Gemma4-E4B`). `main` = `dev`,
clean tree. Nothing is in progress — ask the user what they want next (options include `Subloc-Gemma4-E4B` v1.0
at 10k–15k batches + DPO, code signing, burned-in subtitle OCR, or item 6).

0. **In-app updater — released in 0.2.1 (2026-10-25)**: `subloc/update.py` (check GitHub, download verified by
   GitHub's SHA-256, run the installer quietly into the app folder with `/WAITPID=<pid>` and `/REOPEN=1`), app
   (Update now, progress on the Check for updates button, refuses while anything runs or another Subloc window
   is open, optional daily check), `subloc update [--check]`. Tested end to end in %TEMP% (local feed via
   `SUBLOC_UPDATE_FEED`; 0.2.0 → 0.2.1 from the CLI and from the window's real code, reopened, one uninstall
   entry). Lesson: Inno's "close running apps" step gives up (silent install aborts, rolled back) if Subloc is
   still open ~1 s after the installer starts; the installer now waits for the PID that started it
   (`InitializeSetup`). Testing the in-app path: the app's settings are in the registry (`HKCU\Software\Subloc`),
   so a harness must swap `QSettings` for an INI file.

1. **Speakers and who is spoken to** (released in 0.2.0; next work on `dev`): design + results in PLAN.md 2.7. Built: (a) `voices.py`
   (Nemotron via bundled nemo-speech Vulkan + one ONNX gender classifier; per-line speaker/gender, shown in
   Lines) and (b) translation with scenes, speakers, voices and a `to` field (synthetic test en→ar: Gemma 26B
   12–13 → 21–22 of 22 lines right, E4B 10 → 19–21; Turkish series and an English film with official Arabic:
   fewer wrong feminine forms, the film's listener choice is the weak part). Long audio is diarized in
   10-min windows, ids joined by voice fingerprints (CAM++); names learn their gender; Lines editor "Spoken
   to" fix; scene-first listener pass is an option, not the default (worse on the film). Next: the user tests
   it all in the app; then merge `dev` into `main` when they say so. Also on `dev`: quiet/whispered speech the
   VAD skipped is listened to again (PLAN.md 2.8; film: 621 -> 680 of 713 official lines covered). Ideas: shot changes as scene cuts, the
   listener choice in crowded scenes (the film's weak part).
2. Code signing (SmartScreen warns on the unsigned installer); a test on a clean PC (no Python, no Subloc).
3. Later: one running copy at a time (a second launch hands its files to the first), reading burned-in subtitles
   (research notes in PLAN.md §2.2), live captions for system audio, CapCut-style animated captions, more UI
   languages.
4. **More models + engine updates** (released in 0.2.2, 2026-11-02): Settings/Setup → Find more models
   (Hugging Face search, GGUF only, gated/split repos left out; suggested file = preferred quant that fits the PC,
   `hub.PREFERRED`; downloads checked against HF's LFS SHA-256 into `models/llm/hub/<owner--repo>/`), Settings →
   Translator engine (llama.cpp: follows the *stable* release, which only carries `nightly-tag.txt` naming its
   build since v0.8.0; CUDA 12 + Vulkan Windows builds checked against GitHub's digest; `llama-server --version`
   must start; old build kept for Undo; updates in `<data>/llama/<backend>` with `version.txt`; the engine uses
   the newest of bundled vs data folder). CLI `subloc models --search/--get`, `subloc engine --check/--update/
   --undo`. Left for later (the user's choice): a quick translation self-test after download for a "Tested by
   Subloc" badge; a recommended-models list hosted on GitHub.
5. Side projects the user wants to try (2026-11-02; experiments, not part of the app): (a) a short promo video
   of what Subloc does, made only from synthetic demo material (`tools/make_screenshots.py`), never `vids/`;
   (b) a website idea: people drop a video, the server extracts only the audio, translates it and returns the
   subtitle file. (b) uploads people's media, the opposite of the app's "nothing leaves your PC" promise, so it
   would need its own name/privacy terms and must not reuse the app's privacy claims.

6. **Roadmap (optional, 2026-11-02; the user decides, don't start on your own):**
   - Finish the model features: a quick translation self-test after a download (Arabic + man/woman "you") for a
     "Tested by Subloc" badge; a recommended-models list read from a file in the GitHub repo; bundle llama.cpp
     b11960 in the next installer after testing it with the three Setup models.
   - Trust: code signing (SignPath, free for open source: the user applies), a test on a clean PC (item 2).
   - Translation quality: shot changes as scene cuts, the listener choice in crowded scenes (item 1), the same
     Hugging Face search for speech (Whisper) models.
   - Bigger: reading burned-in subtitles (PLAN.md §2.2, the suggested next big one), image subtitle tracks
     (PGS/VobSub), one running copy, live captions, animated captions, more UI languages (item 3).
   - Suggested order: model features → signing in parallel → burned-in subtitles.
