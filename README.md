<p align="center">
  <img src="docs/screenshots/home-ar.png" width="860" alt="Subloc">
</p>

<div dir="rtl">

# Subloc — ترجمة لأي مقطع فيديو على جهازك

**ترجمة لأي فيلم أو مسلسل أو أنمي، تُصنع على جهازك أنت.** أفلت المقطع في البرنامج، فيستمع إلى الكلام ويكتبه
ثم يترجمه إلى العربية (أو إلى أي لغة من 17 لغة) بذكاء اصطناعي يعمل محليًا. لا يُرفع أي شيء، ولا حساب ولا اشتراك.

صُمّم أولًا للمشاهد العربي ليشاهد مسلسلاته وأفلامه والأنمي المفضلة لديه بأي لغة كانت، وبطريقة سهلة لأي شخص.

### ماذا يفعل؟

- **يستمع ويكتب بسرعة فائقة:** يعمل افتراضيًا بمحرك **TinyASR** على المعالج (أسرع بعشرات الأضعاف من الزمن الحقيقي ودون استهلاك ذاكرة بطاقة الرسوميات، نحو 35 ميغابايت لكل لغة إضافية). ويمكنك في أي وقت اختيار **Whisper** (`large-v3`، `medium`، `small`) من الشاشة الرئيسية أو الإعدادات.
- **يترجم بفهم للسياق وبصياغة كاملة وطبيعية:** يترجم المشهد كاملًا لا السطر وحده باستخدام نموذج **`Subloc-Gemma4-E4B`** المدمج افتراضيًا ([`Faadred/Subloc-Gemma4-E4B`](https://huggingface.co/Faadred/Subloc-Gemma4-E4B)، رخصة Apache 2.0، بنسخة `Q4_K_M` الافتراضية وخيار `Q6_K` الأعلى دقة — يعمل مباشرة دون LM Studio أو Ollama)، ولا يمسّ التوقيت أبدًا. النموذج مضبوط خصيصًا لترجمات Subloc لإنتاج عربية فصحى بيضاء طبيعية بأسلوب منصّات البث دون حذف أي جملة أو عبارة، مع تعريب الأسماء والأماكن وأسماء الأعمال الأجنبية تعريبًا سليمًا. وتظهر للمستخدمين الحاليين رسالة ترقية لمرة واحدة («ما الجديد») للانتقال إليه بسهولة.
- **إعدادات المترجم في مكان واحد:** من **إعدادات المترجم** يمكنك التبديل مباشرة بين المحرّك المدمج (`llama.cpp`) والخادم الخارجي (LM Studio أو Ollama أو أي خادم متوافق مع OpenAI مع مفتاح API اختياري)، وفتح زر **`نماذج Subloc…`** (`Subloc models…`) لاختيار وتنزيل نماذج Subloc الرسمية، وضبط حد السياق (`4K–32K`)، والطلبات المتوازية، والمعالج/بطاقة الرسوميات (GPU/CPU)، ونافذة سياق الحوار، وتعليمات ترجمة إضافية، وخيارات متقدمة لدرجة الحرارة وموجّه النظام، وتحديث `llama.cpp` — دون إعادة تشغيل الإعداد.
- **ملاحظة سياق اختيارية قبل البدء:** يمكنك إضافة ملاحظة اختيارية لكل فيديو (مثل النوع، النبرة، العلاقات أو أسماء الشخصيات) لتوجيه الترجمة قبل انطلاقها.
- **مكتبة البطاقات السينمائية (Cinema Cards):** اعرض مجلداتك كبطاقات بنسبة `2:3` (مع زر للتبديل إلى الشجرة التقليدية في أي وقت)، وتصفّح المسلسلات متعددة المواسم عبر صفحة تفاصيل وتبويبات لكل موسم. تعتمد الملصقات على الصور المحلية أولًا مع شريط اختياري لجلب الملصقات عند الطلب (مطابقة ذكية للعناوين حتى مع استبدال النقطتين بشرطة، وشريط تقدّم مباشر مع زر إيقاف) وبطاقات عناوين أنيقة عند غياب الملصق، كما تسمح دومًا بإنشاء **ترجمة إضافية** بجانب الموجودة (`Video.ar.subloc.srt`) أو استبدالها بالاختيار.
- **ميزات إضافية عند الطلب فقط:** من الإعدادات ← **ميزات إضافية** (معطّلة افتراضيًا ولا تُنزَّل إلا إذا طلبتها): توحيد كتابة الأسماء في كل الحلقات، وتمييز المتحدثين وأصواتهم (رجل/امرأة) وتحديد لمن يُوجَّه الكلام («أنت» لرجل، «أنتي» لامرأة، «أنتم» لمجموعة؛ المؤنث بياء ظاهرة)، وخيار **حفظ ملف `.srt` باللغة الأصلية** (افتراضيًا يُكتب ملف الترجمة المترجَم فقط بجانب الفيديو).
- **لا يفوته الهمس:** يستمع مرة ثانية، بصوت مرفوع، إلى الكلام الهادئ الذي لم يُكتب في المرة الأولى (مع TinyASR وWhisper).
- **يستفيد من الترجمة الموجودة:** إن كان في الملف ترجمة (إنجليزية مثلًا) يترجمها مباشرة، فيكون أسرع وبتوقيت احترافي.
- **يتعامل مع الملفات الحقيقية:** عدة مسارات صوتية، مقاطع بلغات مختلطة (عبر Whisper)، ملفات تالفة، ومجلدات مواسم كاملة.
- **تستطيع التصحيح والإعادة والمراجعة بسهولة:** ابحث في الأسطر وصفِّها (بما في ذلك تصفية الأسطر غير المترجمة)، وانقر أي سطر لتعديله مباشرة (`Ctrl+Enter` للحفظ و`Esc` للإلغاء) أو **شغّل من هنا** داخل مشغّل البرنامج أو أعد ترجمته أو حدّد لمن يُوجَّه. يمكنك أيضًا **إزاحة توقيت الترجمة** بالثواني (`±`) لجميع الأسطر، وتغيير اسم شخصية مرة واحدة فيتغيّر في كل مكان، والرجوع مباشرة إلى الفيديو النشط من الشريط العلوي. كما يتيح زر **إعادة** في الفيديو المكتمل إعادة الترجمة فقط أو إعادة الاستماع بـ TinyASR أو Whisper.
- **نسخة واحدة وإعدادات موحّدة:** فتح ملفات إضافية من مستكشف الملفات يسلّمها مباشرة إلى النافذة المفتوحة، وتشترك الواجهة وسطر الأوامر وخادم MCP في ملف إعدادات واحد (`config.json`).
- **بالشكل الذي تريده:** أنماط للترجمة مع معاينة دقيقة، ومشغّل داخل البرنامج، وتصدير فيديو بترجمة مدمجة للهاتف والتلفاز.
- **بواجهة عربية كاملة** من اليمين إلى اليسار، أو بالإنجليزية.
- **يحدّث نفسه:** من الإعدادات ← البحث عن تحديثات، يُنزَّل الإصدار الجديد ويُتحقَّق منه ويُثبَّت، ثم يفتح البرنامج من جديد.
- **نماذج أحدث دائمًا:** ابحث في Hugging Face من داخل البرنامج عن أي نموذج ترجمة (GGUF)، فيختار الملف المناسب لجهازك
  وينزّله بعد التحقق منه. ويمكن تحديث محرّك الترجمة (llama.cpp) لتشغيل أنواع أحدث من النماذج.
- **من سطر الأوامر أو عبر وكيل ذكاء اصطناعي:** كل ما يفعله البرنامج متاح بالأوامر، وكخادم MCP يستطيع وكيل مثل Claude
  أن يجد المقاطع التي تنقصها ترجمة ويترجمها ويصحّحها لك، وكل ذلك على جهازك.

### الخصوصية

كل شيء يعمل على جهازك، ومنه التعرّف على المتحدثين وأصواتهم. لا تُرسل مقاطعك ولا أصواتها ولا ترجماتها إلى أي مكان.
الاتصال بالإنترنت يقتصر على تنزيل النماذج أثناء الإعداد فقط، والبحث عن تحديثات وتنزيلها من GitHub عندما تطلب ذلك (أو مرة
يوميًا إن فعّلت ذلك)، والبحث عن نماذج في Hugging Face أو عن محرّك ترجمة أحدث في GitHub حين تضغط الزر.
أما ميزة **جلب الملصقات (Fetch posters)** في المكتبة فهي **اختيارية ومعطّلة افتراضيًا**؛ وعند الضغط عليها صراحةً ترسل فقط
اسم العمل المنقّح (العنوان النظيف دون مسارات الفيديو أو أسماء الملفات أو محتوى الوسائط) إلى واجهات بيانات عامة (TVMaze / AniList / iTunes) لتنزيل صورة الغلاف وحفظها محليًا.

### الحالة

الإصدار 0.4.0 لنظام ويندوز: نزّل المثبّت من صفحة [الإصدارات](https://github.com/Faadred/Subloc/releases) وشغّله،
وبعدها تصلك التحديثات من داخل البرنامج.
طريقة التشغيل من الشيفرة والتفاصيل التقنية (بما فيها مساحة عمل [`Finetune/`](Finetune/README.md) لمن يهتم بالضبط الدقيق لنموذج ترجمة محلي متخصّص مثل Gemma 4 E4B) في القسم الإنجليزي أدناه.

**الرخصة:** مفتوح المصدر بموجب GPL-3.0.

</div>

---

# Subloc (English)

**Subtitles for any video, made on your own PC.** Drop in a movie, a series episode or an anime, and get
subtitles in your language — translated by AI running locally. Nothing is uploaded, no account, no
subscription.

Built first for **Arabic** viewers to watch their favorite shows, movies and anime in whatever language
they were made in — and designed so anyone can use it: subtitles can be made in any of 17 languages
(Arabic, English, Spanish, French, German, Japanese, Korean, Chinese, Hindi, Thai and more).

> **Status:** version 0.4.0 for Windows: get the installer from
> [Releases](https://github.com/Faadred/Subloc/releases); after that, updates come from inside the app.

## What it does

- **Listens and writes, fast** — uses **TinyASR** by default on the processor (dozens of times faster than real time, zero GPU memory, ~35 MB per extra language; common languages installed in Setup). Switch to **Whisper** (`large-v3`, `medium`, `small`) anytime in Home or Settings for maximum accuracy on noisy audio, Tagalog, or mixed-language videos.
- **Translates with context — complete and natural** — runs **[`Subloc-Gemma4-E4B`](https://huggingface.co/Faadred/Subloc-Gemma4-E4B)** built in by default (Apache 2.0, `Q4_K_M` ~6.15 GB default + optional `Q6_K` ~7.02 GB for higher precision — standalone, no LM Studio or Ollama needed), fine-tuned specifically for Subloc's `v3` subtitle pipeline. Translates whole scenes without touching timing, producing complete, natural streaming-style Arabic subtitles with no dropped clauses and proper Arabization of foreign names, places, and titles. Existing users also get a one-time **"What's new" upgrade dialog** to switch over cleanly.
- **Translator settings in one place** — open **Translator settings** anytime without re-running Setup to switch between the **Built-in** engine (`llama.cpp`) and an **External server** (LM Studio, Ollama, or any OpenAI-compatible server with an optional API key), click **`Subloc models…`** to browse/download official Subloc models, configure context limit (`4K–32K`), parallel requests, GPU/CPU, dialogue context window, extra translation instructions, advanced temperature and system prompt, and `llama.cpp` updates.
- **Optional per-video context note** — add a brief context note before starting a video (genre, tone, character names, or relationships) to steer the translation.
- **Cinema Cards Library & multi-season drill-down** — browse your movie, series, and anime folders as 2:3 poster cards (with a classic **Tree** view toggle anytime) and drill into multi-season shows with per-season tabs/pills. Posters are local-first, paired with an opt-in poster suggestion banner (**Fetch posters** with smart dash/colon title matching, live progress bar + Stop button) and clean title-only fallback cards. When subtitles already exist, you can always choose an **additional translation** (`Video.ar.subloc.srt`) or replace them.
- **Optional Extra features** — neatly tucked under Settings → **Extra features** (all off by default, voice models downloaded only when you ask): consistent character names across episodes, speaker and man/woman voice detection, listener choice so "you" comes out right in Arabic («هل أنت مستعد؟» to a man, «هل أنتي مستعدة؟» to a woman, «هل أنتم مستعدون؟» to a group — feminine with a visible ي), and an optional toggle to also save the original-language `.srt` (by default only the translated `.srt` is written next to the video).
- **Doesn't miss whispers** — quiet speech the first pass skipped is listened to again, louder (with both TinyASR and Whisper).
- **Uses existing subtitles** — if the file already has subtitles (say, English), it translates those
  instead: faster, with professional timing.
- **Handles real-world files** — several audio tracks, mixed-language videos (with Whisper), damaged downloads (timing
  stays right, you get a warning), whole season folders.
- **Review, fix, and redo easily** — search and filter lines (including untranslated lines), click any line to edit inline (`Ctrl+Enter` to save, `Esc` to cancel), jump straight into the built-in player with **Play from here**, **Shift subtitle timing** (`±` seconds), re-translate, or set who it's spoken to; rename a character once and every line follows. A top-bar pill jumps back to the active video anytime. Finished videos also have a **Redo** menu to re-translate only, re-listen with TinyASR or Whisper, or pick tracks and start over.
- **Single-instance & unified settings** — opening extra files from Explorer hands them to the already-running window; GUI, CLI, and MCP share one unified `config.json`.
- **Looks the way you want** — subtitle styles with an exact preview; play inside the app, or burn the
  subtitles into a new video for phones and TVs.
- **Speaks your language** — English and Arabic interface (full right-to-left layout).
- **Keeps itself up to date** — Settings → Check for updates downloads the new version, checks it, installs
  it and opens Subloc again.
- **Never stuck on old models** — search Hugging Face from Settings for any GGUF translator model; Subloc
  picks the file that suits your PC and downloads it checked. The engine behind the built-in translator
  (llama.cpp) can be updated too, so newer kinds of models keep loading.

| Library (Cards) | مكتبة البطاقات (عربي) |
|---|---|
| ![Library Cards](docs/screenshots/library.png) | ![Library Cards Arabic](docs/screenshots/library-ar.png) |

| Working | Reviewing |
|---|---|
| ![Working](docs/screenshots/working.png) | ![Reviewing](docs/screenshots/review.png) |

| Subtitle style | Setup | واجهة عربية |
|---|---|---|
| ![Style](docs/screenshots/style.png) | ![Setup](docs/screenshots/setup.png) | ![Arabic](docs/screenshots/working-ar.png) |

## How it works

```
video ─► ffmpeg ─► TinyASR (default, CPU) or Whisper (quiet parts heard twice) ─┐
     └─► built-in subtitles (if any) ───────────────────────────────────────────┤
                                                                                ▼
          optional Extra features (off by default):
          speakers + man/woman voice (NVIDIA Nemotron, local) · name list per folder
                                                                                ▼
          local LLM (Subloc-Gemma4-E4B built in by default) translates numbered lines in
          batches with context (timestamps never leave the app; checked line by line)
                                                                                ▼
          Video.ar.srt  +  styled Video.ar.ass  +  optional burned-in MP4
```

The translator is either **built in** (Subloc runs [llama.cpp](https://github.com/ggml-org/llama.cpp)
with **[`Subloc-Gemma4-E4B`](https://huggingface.co/Faadred/Subloc-Gemma4-E4B)** `Q4_K_M` by default, optional `Q6_K`
for 8 GB+ GPUs, or any GGUF model you find with Settings → Find more models) or **your own
server** — LM Studio, Ollama or any OpenAI-compatible address.

### Default setup

Setup is 4 simple steps (Language → Translator → Install → Done) and installs just what most PCs need:

| Part | Default | Download |
|---|---|---|
| Speech | **TinyASR** (common languages; extra languages ~35 MB on demand) | ~0.24 GB |
| Translator | **[`Subloc-Gemma4-E4B`](https://huggingface.co/Faadred/Subloc-Gemma4-E4B)** (`Q4_K_M` built in, fine-tuned for Subloc; optional `Q6_K` ~7.02 GB) | ~6.15 GB |

Total initial download is **~6.4 GB** (plus CUDA libraries on NVIDIA PCs if not already installed).
Want maximum accuracy on heavy whispers/noise or mixed-language videos? Switch **Speech** to **Whisper**
(`large-v3`, `medium`, or `small`) in Home or Settings — it downloads on first use. Want speakers/voices
or consistent series names? Turn them on under Settings → **Extra features** (speakers/voices adds ~0.15 GB).

## Install (Windows 10/11, 64-bit)

Download `Subloc-<version>-setup.exe` from [Releases](https://github.com/Faadred/Subloc/releases) and run it.
No admin rights are needed; the installer is in English and Arabic. On first launch Setup checks your PC,
recommends models and downloads them (and NVIDIA's CUDA libraries if you have an NVIDIA card) into
`%LOCALAPPDATA%\Subloc`. A newer installer updates an installed Subloc in place and keeps its settings and
models. From 0.2.1 Subloc can do that itself: Settings → Check for updates (or `subloc-cli update`) downloads the
new installer, checks it against the SHA-256 GitHub publishes, installs it and opens Subloc again. Uninstalling
asks whether to keep those downloads.

## Run from source (Windows)

Needs [uv](https://docs.astral.sh/uv/) and [7-Zip](https://www.7-zip.org) (to unpack the player library).

```powershell
git clone https://github.com/Faadred/Subloc
cd Subloc
. .\env.ps1 -Setup                         # Python 3.12 + packages, all inside this folder
.venv\Scripts\python tools\fetch_vendor.py # llama.cpp, libmpv, ffmpeg (pinned, checksum-verified)
.\Subloc.bat                               # first launch opens Setup
.venv\Scripts\python tools\build.py        # the installer: dist\Subloc-<version>-setup.exe (needs Inno Setup 6)
```

## Command line and AI agents

Everything the app does also works without the window, with the app's settings
([docs/cli.md](docs/cli.md)):

```powershell
.venv\Scripts\python -m subloc translate "D:\Shows\Season 1"   # a whole folder, subfolders too
.venv\Scripts\python -m subloc translate "movie.mkv" --to en
.venv\Scripts\python -m subloc folder "D:\Shows" --missing     # what still needs subtitles
.venv\Scripts\python -m subloc lines "movie.mkv"               # read (with speakers), then: edit / retranslate / burn
.venv\Scripts\python -m subloc retranslate "movie.mkv" 57 --to woman   # line 57 is said to a woman
.venv\Scripts\python -m subloc --help                          # every command takes --json
```

`subloc mcp` runs Subloc as an MCP server, so an AI agent (Claude Desktop, Claude Code…) can find videos
without subtitles, make them, and fix lines for you, all still on your PC ([docs/agents.md](docs/agents.md)).

## Output

Saved next to the video, so VLC, MPV, Plex and most TVs pick the subtitles up automatically:

| File | What |
|---|---|
| `Video.ar.srt` | translated subtitles (only file written by default) |
| `Video.ar.subloc.srt` | optional additional translation saved alongside existing subtitles |
| `Video.ar.ass` | the same, in your chosen style (when a style is set) |
| `Video.<lang>.srt` | optional original-language transcript (off by default; enable in Settings → Extra features) |
| `Video.subloc.json` | saved progress — stop anytime and continue later |
| `subloc.glossary.json` | names in this folder and how they are written — edit to fix a name everywhere |

## Privacy

Everything runs on your computer, speaker and voice detection included. Videos, audio and subtitles are
never sent anywhere. The only network traffic is downloading models during Setup (from Hugging Face and
GitHub), checking for updates when you ask (or once a day, if you turn that on) and downloading them from
GitHub, searching Hugging Face for models or GitHub for a newer translator engine when you press the button,
talking to the translator server *you* configure, or the **opt-in Fetch posters** button in the Library (off
by default — only sends cleaned show/movie titles to public metadata APIs like TVMaze, AniList, and iTunes
when you explicitly click Fetch posters; never video paths, filenames, or media content).

## Contributing

Bug reports and pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Design notes and the
roadmap are in [PLAN.md](PLAN.md). Interested in fine-tuning a specialized local subtitle model (e.g.
Gemma 4 E4B)? See [`Finetune/`](Finetune/README.md).

## License

[GPL-3.0-or-later](LICENSE), with an additional permission for NVIDIA's CUDA libraries. Third-party
components and their licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Fonts: IBM Plex (OFL-1.1).
