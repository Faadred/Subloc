# Subloc Fine-Tuning Workspace (`Subloc-Gemma4-E4B`)

<div dir="rtl">

## ملخّص سريع (بالعربية)

تهدف مساحة العمل هذه (`Finetune/`) إلى **تخصيص نموذج `Gemma 4 E4B`** (~4.5B معامل نشط / ~8B إجمالي، وحجم ~5.3–5.6 GB بصيغة `Q4_K_M`) لإنتاج **`Subloc-Gemma4-E4B`**: نموذج محلي سريع ومتخصص في ترجمة ترجمات الفيديو (Subtitles) بتنسيق JSON الدقيق الخاص بتطبيق **Subloc (`v3`)** وبأسلوب **الفصحى البيضاء المبسّطة** على غرار Netflix و Prime Video (ترجمة كاملة دون اقتطاع، تعريب الأسماء الأجنبية، احترام جنس المخاطَب بصيغة الياء الظاهرة `أنتي / لكي / كنتي`، وتفادي الأحرف الفارسية)، مع الحفاظ على قدرات النموذج متعددة اللغات.

- **نموذج الأساس:** `google/gemma-4-E4B-it` / `unsloth/gemma-4-E4B-it` (رخصة **Apache 2.0**، أوزان `safetensors` مفتوحة)، مع خطوة اختيارية موصى بها لتشغيل **`p-e-w/heretic` قبل التدريب (Before SFT)** لتقليل الرفض غير المرغوب فيه في حوارات الأفلام الجريئة قبل البدء بـ LoRA SFT. *(أصبح الناتج [`Faadred/Subloc-Gemma4-E4B`](https://huggingface.co/Faadred/Subloc-Gemma4-E4B) الآن النموذج الافتراضي المدمج في Subloc.)*
- **الاستراتيجية المعتمدة:** عدم التدريب على ملفات `OpenSubtitles` العربية الخام المشوّشة؛ بل **تقطير البيانات (Teacher Distillation)** محلياً بتكلفة `$0` باستخدام نماذج Apache 2.0 قوية (`gemma-4-26B-A4B-it` و `gemma-4-31B-it` و `Qwen3-32B`) فوق نصوص مصدرية نظيفة وبنفس نافذة سياق Subloc (`before=8`، `after=3`، `batch=25`)، يليها تحقق آلي صارم عبر `scripts/schema_validator.py`، ثم تشغيل **`p-e-w/heretic`** (اختياري، قبل SFT لمعالجة أي انحراف KL طفيف أثناء التدريب)، ثم تدريب **BF16 LoRA / QLoRA** (عبر Unsloth + TRL داخل **WSL2 Ubuntu**)، ثم **DPO** اختياري، ثم تحويل `GGUF` مع **`imatrix` متعدد اللغات**.
- **العتاد المرجعي:** بطاقة **RTX 4090 (24 GB VRAM)** + **96 GB RAM** على نظام Windows + WSL2 Ubuntu (بيئة Python معزولة تماماً عن `.venv` الخاصة بالتطبيق).
- **للتفاصيل الكاملة والروابط الموثّقة:** راجع [RESEARCH_REPORT.md](RESEARCH_REPORT.md).

</div>

---

## 1. Mission & Target Model

| Item | Specification |
| --- | --- |
| **Target Model Name** | **`Subloc-Gemma4-E4B`** |
| **Base Checkpoint** | [`unsloth/gemma-4-E4B-it`](https://huggingface.co/unsloth/gemma-4-E4B-it) / [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (**Apache 2.0**, ungated BF16 safetensors). *Now published as [`Faadred/Subloc-Gemma4-E4B`](https://huggingface.co/Faadred/Subloc-Gemma4-E4B) and wired as Subloc's default built-in translator (`subloc/catalog.py`). Do NOT train from GGUF-only checkpoints (no `.safetensors`).* |
| **Architecture Specs** | ~4.5B effective / ~8B total parameters, 42 layers with **Per-Layer Embeddings (PLE)**, shared KV layers (`num_kv_shared_layers`), 128K native context. |
| **Runtime Target Size** | **~5.3–5.6 GB** (`Q4_K_M` GGUF with `q8_0` token embeddings & output tensor, fits 6–8 GB GPUs) + `Q6_K` quality reference build. |
| **Primary Objective** | Master Subloc's exact `v3` JSON subtitle format, eliminate 4B clause truncations, nail Netflix/Prime natural MSA Arabic (idiomatic dialogue, full proper-noun Arabization, visible feminine `ي`, zero Persian/Latin leaks, accurate `to`/`speaker`/`voice` agreement), and preserve multilingual fidelity (`en`, `ja`, `ko`, `tr`, `it`, `es`, `fr`, `de` → `ar`, plus ~10% non-Arabic target retention). |

---

## 2. Hardware & Environment Baseline

- **Workstation:** NVIDIA **RTX 4090 (24 GB VRAM, Ada `sm_89`)**, **96 GB system RAM**, Windows host + **WSL2 Ubuntu**.
- **Training environment:** Run Unsloth/TRL inside a **dedicated WSL2 Ubuntu venv** (e.g., `~/venvs/subloc-ft`) using [`Finetune/requirements.txt`](requirements.txt). **Never** install PyTorch/Unsloth training packages into Subloc's Windows runtime `.venv`.
- **Critical WSL2 rules (see [RESEARCH_REPORT.md §3](RESEARCH_REPORT.md)):**
  - Keep a current Windows host NVIDIA driver (570+/580+); **do NOT** install CUDA Toolkit inside WSL2.
  - Set `memory=48GB` under `[wsl2]` in `C:\Users\<User>\.wslconfig` (prevents compiler OOMs with 96 GB host RAM).
  - Install PyTorch CUDA wheels **first**, then `unsloth`; **never** run `pip install -U triton` independently.
  - Set `export TORCH_CUDA_ARCH_LIST="8.9"` if compiling extensions from source.
- **VRAM budget on RTX 4090 (24 GB):**
  - **BF16 LoRA (`load_in_4bit=False`):** ~16–17 GB VRAM — **recommended** for cleaner Arabic gradients.
  - **4-bit QLoRA (`load_in_4bit=True`):** ~10–12 GB VRAM (up to ~17 GB at large context) — maximum headroom for `max_seq_length=8192`.
  - **Full Fine-Tuning (FFT):** 32 GB+ VRAM (out of budget on single 4090).

---

## 3. Directory Map (Tracked vs. Git-Ignored)

Aligned strictly with [`.gitignore`](../.gitignore):

```text
Finetune/
├── README.md                      # [tracked] Bilingual overview & self-contained handoff guide
├── RESEARCH_REPORT.md             # [tracked] Full verified Arabic/English research report (URLs, licenses, stack)
├── requirements.txt               # [tracked] Separate WSL2 training venv dependencies (NOT Subloc .venv)
├── configs/
│   ├── sft_gemma4_e4b.yaml        # [tracked] Starter Unsloth/TRL SFT (+ optional DPO) & GGUF/imatrix config
│   └── dataset_mix.yaml           # [tracked] Language ratios, teacher roles, quality thresholds & eval plan
├── scripts/
│   ├── prepare_sources.py         # [tracked] Downloads clean open sources & packs Subloc v3 windows (.venv)
│   ├── distill_local.py           # [tracked] Resumable local teacher distillation via llama-server (.venv)
│   ├── schema_validator.py        # [tracked] Validates JSONL files against Subloc v3 invariants (.venv)
│   ├── setup_wsl_train.sh         # [tracked] Idempotent WSL2 venv + Heretic + standalone llama.cpp setup
│   ├── run_heretic.sh             # [tracked] Optional pre-SFT refusal suppression with p-e-w/heretic (WSL2)
│   ├── train_sft.py               # [tracked] Unsloth + TRL BF16 LoRA SFT with label-mask sanity check
│   └── export_gguf.sh             # [tracked] BF16 GGUF -> multilingual imatrix -> Q4_K_M & Q6_K quantize
├── data/
│   ├── raw/                       # [git-ignored except .gitkeep] Downloaded corpora & raw source windows
│   ├── processed/                 # [git-ignored except .gitkeep] Filtered SFT/DPO JSONL & rejected pairs
│   └── eval/                      # [git-ignored except .gitkeep] Held-out Gold Eval Set & public benchmark splits
├── checkpoints/                   # [git-ignored] Intermediate LoRA/trainer checkpoints
├── outputs/                       # [git-ignored except .gitkeep] Merged BF16 safetensors/GGUF, imatrix & reports
└── models/                        # [git-ignored except .gitkeep] Heretic base & final Q4_K_M / Q6_K .gguf builds
```

> **Privacy & Copyright Rule:** Never commit raw corpora, copyrighted subtitles, model weights, or private local test media into git.

---

## 4. Exact Subloc `v3` Training JSONL Format

Every training record **must mirror `subloc/translate.py` and `subloc/langs.py` verbatim** so there is zero train/inference mismatch:

- **System prompt:** Generated by `subloc.translate.default_system_prompt(src, tgt, tgt_code, title, voices, given, has_asr=..., has_special_kinds=...)`, which includes `NUMBERS_RULE`, `TARGET_BRIEF["ar"]` (Netflix/Prime natural MSA, translate titles/roles, Arabize foreign proper nouns, visible feminine `ي` like `أنتي / لكي / كنتي / يمكنكي`), and optionally `VOICES_RULE` / `GIVEN_RULE`.
- **User prompt:** Generated by `subloc.translate._user(batch, before, after, continues, src, tgt, tgt_code, who, given, all_given, src_code)`:
  - Optional glossary prefix (`Names and terms — use these spellings whenever the word is that name or term:`).
  - Optional `CONTEXT ONLY — previous lines, do not translate or repeat:` (default `CONTEXT_BEFORE = 8`, paired with previous translations when available).
  - Optional `CONTEXT ONLY — upcoming lines, do not translate:` (default `CONTEXT_AFTER = 3`).
  - Optional `People speaking (voice from the audio):` scene roster when diarization/voices are active.
  - Main batch instruction + optional `continues` note (SOV-aware for `ja`, `ko`, `tr`, `hi`, `ur`, `fa`, etc.) + one JSON cue per line (default `BATCH = 25`):
    - Minimal cue: `{"id": 1, "text": "..."}`
    - Optional keys: `"scene"`, `"speaker"`, `"voice"` (`"man"` / `"woman"`), `"to"`, `"to_voice"`, `"lang"` (when `src == "several languages"`), `"kind"` (`"song"` / `"caption"`), `"continues": true`.
    - **CRITICAL (`v3`):** There is **NO `"max_chars"` field** in input cues (removed in Subloc `v3` because it caused 4B clause truncations).
- **Assistant JSON target:** Matches `subloc.translate.schema_for(batch, to)`:
  - Standard batch: `{"lines": [{"id": 1, "src": "<opening words>", "text": "<complete translation>"}]}`
  - Voices / given-listener batch: `{"lines": [{"id": 1, "src": "<opening words>", "to": "S2", "text": "<complete translation>"}]}`
- **Gemma 4 Chat Template (CRITICAL):**
  - Gemma 4 uses **`<|turn>user\n...<turn|>`** and **`<|turn>model\n...<turn|>`** (NOT Gemma 3's `<start_of_turn>`/`<end_of_turn>`).
  - `subloc/llm.py` sends **`reasoning_effort="none"`** on every call. Train strictly with `chat_template="gemma-4"` (**NOT** `"gemma-4-thinking"`), **never** include `<|channel>thought` blocks in assistant outputs, and apply `train_on_responses_only` (`instruction_part="<|turn>user\n"`, `response_part="<|turn>model\n"`).

### Example Training JSONL Record (Single-Line JSON Object)

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a professional subtitle translator translating video subtitles from English into Arabic.\n\nCore rules:\n... (exact output of subloc.translate.default_system_prompt)"
    },
    {
      "role": "user",
      "content": "CONTEXT ONLY — previous lines, do not translate or repeat:\n[S1] English: Are we still on for tonight?\nArabic: هل ما زلنا على موعدنا الليلة؟\n\nPeople speaking (voice from the audio):\nscene 1: S1 (man), S2 (woman)\n\nTranslate every line below completely into Arabic. Return exactly one output item per id, same ids, in the same order...\nFor each item, copy the opening words of THAT line's original text into \"src\", then who the line is spoken to in \"to\", then write the full, complete translation of that entire line in \"text\".\n\n{\"id\": 10, \"text\": \"Did you bring the new iPhone 15 and the S13 key?\", \"scene\": 1, \"speaker\": \"S1\", \"voice\": \"man\"}\n{\"id\": 11, \"text\": \"Yes, I packed both before leaving Tokyo.\", \"scene\": 1, \"speaker\": \"S2\", \"voice\": \"woman\"}"
    },
    {
      "role": "assistant",
      "content": "{\"lines\": [{\"id\": 10, \"src\": \"Did you bring\", \"to\": \"S2\", \"text\": \"هل أحضرتي هاتف iPhone 15 الجديد ومفتاح S13؟\"}, {\"id\": 11, \"src\": \"Yes, I packed\", \"to\": \"S1\", \"text\": \"نعم، وضبت كليهما قبل مغادرة طوكيو.\"}]}"
    }
  ],
  "meta": {
    "src_code": "en",
    "tgt_code": "ar",
    "source_corpus": "synthetic_example",
    "teacher": "google/gemma-4-26B-A4B-it"
  }
}
```

---

## 5. Quick-Start Workflow (Phase 1 → Phase 5)

1. **Phase 1 — Data Collection & Local Apache-2.0 Distillation (Windows `.venv`):**
   - Gather clean open-licensed source transcripts (`JESC` CC BY-SA 4.0, OPUS `Tatoeba` / `TED2020` / streamed `OpenSubtitles`), strip HTML/watermarks, isolate a SHA-256 held-out eval split, and pack Subloc `v3` windows (`batch=25`, `before=8`, `after=3`):
     ```powershell
     .venv\Scripts\python Finetune\scripts\prepare_sources.py `
       --batches 2000 --eval-lines 450 `
       --out Finetune\data\raw\pilot_sources.jsonl `
       --eval-out Finetune\data\eval\gold_eval_sources.jsonl
     ```
   - Smoke-test local Apache 2.0 distillation (`gemma-4-26B-A4B-it` Q4_K_M, `$0`) with `--limit 5`, then run full overnight resumable distillation:
     ```powershell
     # Auto-download teacher (if needed) and verify 5 batches end-to-end:
     .venv\Scripts\python Finetune\scripts\distill_local.py --download-teacher --limit 5

     # Full resumable pilot run (auto-skips already completed batch_ids):
     .venv\Scripts\python Finetune\scripts\distill_local.py --parallel 2
     ```
2. **Phase 2 — Automated Validation & Filtering (Windows `.venv`):**
   - `distill_local.py` validates every batch inline; re-validate or audit any JSONL file at any time:
     ```powershell
     .venv\Scripts\python Finetune\scripts\schema_validator.py Finetune\data\processed\train_sft.jsonl `
       --write-clean Finetune\data\processed\train_sft_clean.jsonl `
       --write-rejected Finetune\data\processed\rejected_for_dpo.jsonl
     ```
   - Checks strict `{"lines": [...]}` JSON, exact ordered IDs, zero duplicates, `src` anchoring (`subloc.translate.anchored`), `to` addressee validity, zero Persian letters (`subloc.langs._ARABIC_LETTERS` + `چ`), zero disallowed Latin words (allowing alphanumeric codes like `iPhone 15`, `S13`), no stale `max_chars`, no `<|channel>thought` leaks, and length-ratio truncation bounds.
3. **Phase 3 — WSL2 Setup, Optional Pre-SFT `p-e-w/heretic`, & BF16 LoRA SFT:**
   - **Step 3a — One-time idempotent WSL2 Ubuntu setup** (creates `~/venvs/subloc-ft`, pins PyTorch's Triton ABI, installs `Finetune/requirements.txt` + `heretic-llm`, clones & builds standalone `~/tools/llama.cpp`):
     ```bash
     bash Finetune/scripts/setup_wsl_train.sh
     ```
   - **Step 3b — Optional (Recommended) `p-e-w/heretic` refusal suppression *BEFORE* SFT:**
     - **Why BEFORE > AFTER:** Abliteration modifies base weights slightly and introduces a small KL-divergence shift. Running BF16 LoRA SFT **after** Heretic heals that tiny KL drift while teaching Subloc's exact `v3` JSON schema and MSA Arabic style — keeping refusal suppression intact for mature/dramatic film dialogue. Running Heretic **after** SFT risks perturbing carefully tuned JSON formatting and Arabic morphology.
     ```bash
     bash Finetune/scripts/run_heretic.sh \
       --model google/gemma-4-E4B-it \
       --out Finetune/models/gemma-4-E4B-it-heretic
     ```
     *(When Heretic finishes, choose the Pareto-optimal trial with low refusals & minimal KL divergence, save locally to `Finetune/models/gemma-4-E4B-it-heretic`. Skip this step to fall back automatically to `unsloth/gemma-4-E4B-it`.)*
   - **Step 3c — Config dry-run & BF16 LoRA SFT (+ auto-merge to `Finetune/outputs/sft_merged_bf16`):**
     ```bash
     source ~/venvs/subloc-ft/bin/activate

     # Config & JSONL smoke test (also runs on Windows/CI without GPU or Unsloth):
     python Finetune/scripts/train_sft.py --dry-run

     # Full training run (auto-detects Finetune/models/gemma-4-E4B-it-heretic if present):
     python Finetune/scripts/train_sft.py --config Finetune/configs/sft_gemma4_e4b.yaml
     ```
     `train_sft.py` enforces `chat_template="gemma-4"` (no `<|channel>thought`), applies `train_on_responses_only` (`<|turn>user\n` / `<|turn>model\n`), and runs a **mandatory sample-0 label masking sanity check** before step 1! (Initial loss ~13–15 is normal on Gemma 4 E4B.)
   - *(Optional Stage-2 DPO: `lr=2e-6..5e-6`, `beta=0.1..0.3`, 1 epoch on auto-mined `(chosen, rejected)` pairs targeting truncation, stiff calques, Latin leaks, and gender mistakes.)*
4. **Phase 4 — BF16 GGUF Conversion, Multilingual `imatrix` & Quantization (WSL2):**
   - Converts `Finetune/outputs/sft_merged_bf16` → `Finetune/outputs/subloc-gemma4-e4b-bf16.gguf`, builds a balanced multilingual `imatrix` corpus (`Finetune/outputs/imatrix_calib.txt`: 40% AR / 25% EN / 15% JA / 10% KO+TR+EU / 10% Subloc `v3` JSON), computes `Finetune/outputs/subloc-gemma4-e4b.imatrix` (`-ngl 99 --parse-special --output-frequency 10`), and quantizes both **`Q4_K_M`** (~5.5 GB target) and **`Q6_K`** (~6.8 GB reference) with `--token-embedding-type q8_0 --output-tensor-type q8_0`:
     ```bash
     bash Finetune/scripts/export_gguf.sh
     ```
     *(Uses standalone `~/tools/llama.cpp` with `transformers>=5.0.0`, tracking PLE fix [`ggml-org/llama.cpp#22243`](https://github.com/ggml-org/llama.cpp/issues/22243), and prints final sizes + SHA-256 checksums.)*
5. **Phase 5 — Gold Eval Benchmark & Subloc Integration Verification:**
   - Score against `FLORES+` (`devtest`), `IWSLT 2017` (`en-ar`), `OpenSubtitles2024` held-out test sets, and a 400–500 line **Gold Eval Set** (+ private local real-video clips never committed to git).
   - Load `Finetune/models/subloc-gemma4-e4b-Q4_K_M.gguf` inside Subloc via **Settings → Translator settings… → Choose .gguf…** (update Subloc's `llama.cpp` first via **Check for a newer version**), verify `<data_dir>/logs/translator-engine.log`, and compare head-to-head against the stock `HauhauCS` default.

---

## 6. Live Status & Next Steps Checklist

> **For future sessions:** Update these checkboxes as milestones complete.

- [x] **Phase 0 — Workspace & Research Foundation:**
  - [x] Verified open datasets, subtitle APIs, legal/licensing boundaries, and quality hazards ([RESEARCH_REPORT.md](RESEARCH_REPORT.md))
  - [x] Verified Gemma 4 E4B architecture, Apache 2.0 base checkpoints, Unsloth/TRL WSL2 stack, local teachers, DPO & `imatrix` GGUF export ([RESEARCH_REPORT.md](RESEARCH_REPORT.md))
  - [x] Created `Finetune/` directory layout, `.gitignore` rules, `requirements.txt`, and starter YAML configs (`configs/sft_gemma4_e4b.yaml`, `configs/dataset_mix.yaml`)
  - [x] Built & unit-tested `scripts/schema_validator.py` (`tests/test_finetune_validator.py`)
- [x] **Phase 1 — Pilot Data & Gold Eval Set (2k batches + 450 eval lines):**
  - [x] Build `scripts/prepare_sources.py` to sample clean open sources into Subloc `v3` sliding windows
  - [x] Build `scripts/distill_local.py` targeting local `llama-server --jinja` (`gemma-4-26B-A4B-it` / `31B-it` / `Qwen3-32B`)
  - [x] Run `prepare_sources.py` + `distill_local.py` to assemble 2k-batch pilot (1,885 valid batches / 44,203 cues) + held-out Gold Eval Set (450 open-licensed lines across 8 language pairs)
  - [x] Validate pilot dataset with `scripts/schema_validator.py` (100% pass on clean split)
- [x] **Phase 2 — Pilot Training & GGUF Pipeline Smoke Test:**
  - [x] Build `scripts/setup_wsl_train.sh` (WSL2 venv + Triton pin + `heretic-llm` + standalone `llama.cpp`)
  - [x] Build `scripts/run_heretic.sh` (optional pre-SFT refusal suppression with `p-e-w/heretic`)
  - [x] Build `scripts/train_sft.py` with `train_on_responses_only`, `--dry-run`, & mandatory sample-0 label-mask sanity check
  - [x] Build `scripts/export_gguf.sh` (BF16 GGUF → multilingual `imatrix` → `Q4_K_M` & `Q6_K` with `q8_0` embeddings/head)
  - [x] Run WSL2 setup (`PyTorch 2.11+cu128`, `Unsloth 2026.12`, `Transformers 5.24`, `heretic-llm`, standalone `llama.cpp`)
  - [x] Run pre-SFT `p-e-w/heretic` on `google/gemma-4-E4B-it` (Pareto Trial 31: refusals `100/100 → 8/100`, KL `0.0914`)
  - [x] Run 2k-batch pilot BF16 LoRA SFT (`r=32`, `alpha=64`, 2 epochs; `train_loss=0.1312`, `eval_loss=0.1326`) → merge BF16 → multilingual `imatrix` → `Q4_K_M` + `Q6_K`
  - [x] Verify both GGUFs load cleanly in Subloc `BuiltinEngine` (`--jinja`, CUDA) and beat stock baseline on held-out Gold Eval (`20/20 = 100.0%` vs `19/20 = 95.0%`, `0` kasra-only feminine vs `12`)
  - [x] Fix non-thinking Gemma 4 `chat_template.jinja` (`<|channel>thought\n<channel|>` when `not enable_thinking`), publish `Q4_K_M` (default) + `Q6_K` to [`Faadred/Subloc-Gemma4-E4B`](https://huggingface.co/Faadred/Subloc-Gemma4-E4B) (Apache 2.0), and make `Subloc-Gemma4-E4B` Subloc's default built-in translator
- [ ] **Phase 3 — Full v1.0 Scale-Up (10k–15k batches) + Optional DPO:**
  - [ ] Distill & filter full v1 dataset (90% AR mix + 10% multi-target retention)
  - [ ] Train full v1 BF16 LoRA SFT; mine residual failure pairs for Stage-2 DPO if needed
  - [ ] Re-quantize with full multilingual subtitle `imatrix` (`Q4_K_M` + `Q6_K`)
- [ ] **Phase 4 — Final Evaluation & Release Decision:**
  - [ ] Complete head-to-head benchmark vs stock `Gemma4-E4B` & `Gemma 4 26B` (Arabic quality, truncation rate, gender accuracy, non-Arabic retention, tok/s)
  - [x] Publish [`Faadred/Subloc-Gemma4-E4B`](https://huggingface.co/Faadred/Subloc-Gemma4-E4B) (Apache 2.0, `Q4_K_M` default + `Q6_K`) on Hugging Face and wire into `subloc/catalog.py`
