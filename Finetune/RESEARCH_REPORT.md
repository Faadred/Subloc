# التقرير البحثي المبدئي — تخصيص نموذج `Subloc-Gemma4-E4B` لترجمة الفيديو

> **الهدف:** بناء خطة تقنية وقانونية وعملية موثّقة لتدريب وتخصيص نموذج محلي صغير (**`Gemma 4 E4B`**، بحجم ~5.3–5.6 GB بصيغة `Q4_K_M`) ليصبح **`Subloc-Gemma4-E4B`** — مترجم ترجمات فيديو (Subtitles) متعدد اللغات نحو **الفصحى البيضاء المبسّطة** (أسلوب Netflix و Prime Video) متوافقاً 100% مع تنسيق JSON الخاص بتطبيق **Subloc (`v3`)**، مع الحفاظ على قدراته متعددة اللغات.
> **العتاد المرجعي:** بطاقة **NVIDIA RTX 4090 (24 GB VRAM, Ada `sm_89`)** + **96 GB RAM** على نظام Windows + WSL2 Ubuntu.
> **معيار التوثيق:** جميع الروابط (URLs) الواردة في هذا التقرير تم التحقق منها فعلياً أثناء البحث؛ ولم يُختلق أي رابط أو مرجع.

---

## الخلاصة التنفيذية (TL;DR)

1. **لا تدرّب مباشرةً على ملفات `OpenSubtitles` العربية الخام:** ملفات الترجمة المجمّعة عشوائياً مليئة باختلال التزامن، الترجمة الآلية الحرفية الرديئة، تسرّب الأحرف الفارسية (`پ چ ژ گ ک ی`)، خلط اللهجات، وأخطاء جنس المخاطَب لغياب سياق المشهد.
2. **الاستراتيجية الفائزة — خط أنابيب هجين (Clean Sources + Local Apache 2.0 Teacher Distillation + Filtered Anchors):**
   - **المصدر الأساسي للتدريب (80%):** نصوص مصدرية نظيفة ومفتوحة الترخيص (`JESC`، `Blender Open Movies`، `Common Voice`، `LibriSpeech`، وشرائح منتقاة بعناية من `OpenSubtitles2024` / `TED2020`) تُمرّر إلى **نماذج معلّمة محلية مفتوحة الوزن برخصة Apache 2.0 بتكلفة `$0`** (`google/gemma-4-26B-A4B-it` للتوليد السريع، و `google/gemma-4-31B-it` + `Qwen/Qwen3-32B` للمراجعة الصعبة و `DPO`) باستخدام **نفس نافذة سياق Subloc (`batch=25`, `before=8`, `after=3`)** ونفس قواعد `v3`.
   - **بوابة جودة آلية صارمة:** تمرير كل دفعة عبر `Finetune/scripts/schema_validator.py` لرفض أي نقص في المعرّفات أو انزياح في `src` أو اقتطاع أو تسرّب أحرف فارسية/لاتينية، وتوجيه الدفعات الفاشلة إلى مجموعة `rejected` لتدريب **DPO**.
   - **نموذج الأساس:** ابدأ من [`unsloth/gemma-4-E4B-it`](https://huggingface.co/unsloth/gemma-4-E4B-it) أو [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (**Apache 2.0**، أوزان `safetensors` مفتوحة)، **وليس** من `HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive` (فهو `GGUF` فقط ولا يملك `safetensors` للتدريب).
   - **بيئة التدريب والتحويل:** **WSL2 Ubuntu + Unsloth + TRL** (`BF16 LoRA` ~16–17 GB VRAM على RTX 4090، مع `train_on_responses_only` و `chat_template="gemma-4"` بدون تفكير)، ثم تحويل `GGUF` عبر نسخة مستقلة ومحدّثة من `llama.cpp` مع **`imatrix` متعدد اللغات** وحماية أوزان الـ embeddings بـ `q8_0`.

---

## القسم 1: مجموعات البيانات المفتوحة والأكاديمية المتوازية (Open & Academic Parallel Datasets)

### 1.1 مقارنة شاملة لمدونات OPUS والمستودعات الأكاديمية

| المجموعة (Dataset) | الرابط الموثّق (Verified URL) | الترخيص (License) | اللغات وتغطية العربية (`ar`) | الحجم التقريبي | المزايا والعيوب (Pros / Cons) | الدور الموصى به في خلطة Subloc |
| --- | --- | --- | --- | --- | --- | --- |
| **OpenSubtitles2024** | [OPUS](https://opus.nlpl.eu/OpenSubtitles.php) · [HF](https://huggingface.co/datasets/Helsinki-NLP/OpenSubtitles2024) | **ODC-By** (مستودع HF مقيد بموافقة شروط الوصول + عزو `OpenSubtitles.org` + سياسة إزالة) | 92 لغة؛ يغطي الأزواج الثمانية (`en/ja/ko/tr/it/es/fr/de-ar`) + مجموعة `dev/test` معزولة لعام 2024 (2,022 اختبار / 1,786 تحقق) ومجموعة متعددة التوازي لـ 40 لغة | ~7.7M ملف، ~40B كلمة (ضعف v2018؛ ورقة Tiedemann & Luo في LREC 2026، DOI `10.63317/4ivg578ub2ob`) | **المزايا:** أكبر مدونة مفتوحة في مجال الحوارات والترجمات، مع شريحة اختبار 2024 نظيفة. **العيوب:** ترث ضوضاء الترجمات المجتمعية (تزامن، MT، لهجات) ما لم تُفلتر بقسوة. | **استخراج نصوص مصدرية نظيفة + تقييم مرجعي (`dev/test`)**، وشريحة صغيرة جداً مفلترة كمرساة بحثية. |
| **OpenSubtitles v2018** | [OPUS](https://opus.nlpl.eu/OpenSubtitles.php) · [HF](https://huggingface.co/datasets/alamios/OpenSubtitles-v2018) | شروط `OpenSubtitles.org` الموروثة (عزو؛ حذر تجاري) | `ar-en` ~29.8M، `ar-es` ~26.6M، `ar-tr` ~26.5M، `ar-fr` ~20.2M، `ar-it` ~20.0M، `ar-de` ~12.4M، `ja-ar` ~1.83M، `ko-ar` ~1.25M | ~60 لغة، ~3.4B جملة، ~22.2B كلمة عالمياً | **المزايا:** تتضمن درجات محاذاة عصبية (Kouylekov et al., ACL). **العيوب:** ضوضاء عالية في الذيل؛ أزواج `ja-ar` و `ko-ar` مترجمة غالباً عبر وسيط إنجليزي (double-pivot). | مصدر ثانوي لاستخراج حوارات مصدرية (بعد فلترة صارمة بدرجة المحاذاة). |
| **TED2020** | [OPUS](https://opus.nlpl.eu/TED2020.php) | غالباً **CC BY-NC-ND** (غير تجاري / بحثي فقط) | تغطية قوية لـ `ar-en` ولغات متعددة منطوقة (مئات الآلاف إلى ملايين مقاطع حسب الزوج) | ~153.1M جملة عالمياً عبر 100+ لغة (حتى يوليو 2020) | **المزايا:** فصحى بيضاء نظيفة ومراجعة بشرية ممتازة. **العيوب:** أسلوب محاضرات أحادية الصوت (Monologues) لا يعكس الحوار السريع وتبدّل المخاطَبين؛ رخصة غير تجارية. | تدعيم طلاقة الفصحى المسموعة (للتجارب البحثية/الداخلية مع احترام NC-ND). |
| **QED** (QCRI AMARA) | [OPUS](https://opus.nlpl.eu/QED.php) | **للبحث العلمي فقط** (© QCRI، غير تجاري) | تغطية قوية لـ `ar-en` التعليمي + 225+ لغة | ~9,291 زوجاً، ~371M كلمة، ~30M مقطع (~191.9M محاذاة جملية في إحصاء OPUS) | **المزايا:** ترجمات تعليمية دقيقة (Khan Academy / MOOCs). **العيوب:** نبرة تعليمية جافة تفتقر للعامية الدرامية والكوميديا والأنمي؛ غير تجاري. | مرجع ثانوي للمصطلحات العلمية والتعليمية (بحثي فقط). |
| **Tatoeba** | [OPUS](https://opus.nlpl.eu/Tatoeba.php) · [HF](https://huggingface.co/datasets/ymoslem/Tatoeba-Translations) | **CC BY 2.0 FR / CC BY** (متساهلة مع العزو) | تغطي `ar` مع `ja, ko, tr, en, es, fr, de, it` | ~24.2M جملة عالمياً | **المزايا:** **أنظف رخصة تجارية/مفتوحة** بين مدونات الحوار القصير. **العيوب:** جمل مفردة بلا سياق مشهد، وتحتوي على **لهجات عربية (مصري/شامي/عراقي)** يجب فلترتها! | مرساة نظيفة متعددة اللغات (بعد فلترة اللهجات لإبقاء الفصحى فقط). |
| **CCMatrix / NLLB / MultiCCAligned** | [CCMatrix](https://opus.nlpl.eu/CCMatrix.php) · [NLLB](https://opus.nlpl.eu/NLLB) · [MultiCCAligned](https://opus.nlpl.eu/MultiCCAligned) | غامضة (مجمّعة من Common Crawl؛ نماذج NLLB-200 تحت **CC BY-NC 4.0**) | تغطية ضخمة لكل اللغات الثمانية مع العربية | 17.1B / 22.7B / 2.4B جملة عالمياً | **المزايا:** حجم هائل. **العيوب:** نصوص ويب/أخبار/متاجر وليست ترجمات فيديو، ووضع حقوقي غامض للاستخدام التجاري. | **أولوية منخفضة جداً** — لا توصى لتدريب أسلوب الترجمة. |
| **OPUS-100** | [HF](https://huggingface.co/datasets/Helsinki-NLP/opus-100) | غير محددة صراحةً في بطاقة HF (ترث مصادر OPUS) | حتى 1M تدريب / 2K تحقق / 2K اختبار للزوج (`en-ar` وغيرها) | ~4.77 GB مضغوطة | **المزايا:** جاهزة وسريعة لأخذ عينات متعددة اللغات. **العيوب:** متمحورة حول الإنجليزية وترث ضوضاء المصدر. | عينات خفيفة لمنع النسيان الكارثي (Anti-forgetting replay). |
| **FLORES+ / FLORES-200** | [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) · [FLORES](https://huggingface.co/datasets/facebook/flores) | **`cc-by-sa-4.0`** (`flores_plus`) | 200+ لغة ولهجة بما فيها `arb_Arab` (فصحى) وجميع اللغات المصدرية الثمانية | ~1,000 `dev` + ~1,000 `devtest` لكل لغة | **المزايا:** معيار التقييم الذهبي متعدد اللغات. **العيوب:** جمل موسوعية/إخبارية وليست حوار أفلام. | **للتقييم فقط (EVAL ONLY — ممنوع التدريب عليها إطلاقاً!)** لقياس جودة الترجمة وعدم التراجع. |
| **IWSLT 2017 (`en-ar`)** | [HF](https://huggingface.co/datasets/IWSLT/iwslt2017) | **`cc-by-nc-nd-4.0`** | زوج `en-ar` منطوق (مجال محاضرات TED) | ~27.75 MB تحميل (~58.74 MB بعد التوليد) | **المزايا:** معيار أكاديمي موثوق للغة المنطوقة. **العيوب:** غير تجاري/بلا اشتقاق، نبرة محاضرات. | **معيار تقييم إضافي** للنصوص المنطوقة `en → ar`. |
| **JESC** (Japanese-English Subtitle Corpus) | [Stanford](https://nlp.stanford.edu/projects/jesc) · [GitHub](https://github.com/rpryzant/JESC) · [HF](https://huggingface.co/datasets/nntsuzu/JESC) | **`CC BY-SA 4.0`** | زوج `ja-en` (لا يحتوي على عربية مباشرة) | **>3.2M** زوج حواري (~2.8M مقطع معالج) | **المزايا:** **أقوى بنك حوار ياباني طبيعي (أنمي ودراما)** برخصة مفتوحة واضحة! **العيوب:** بعض المحاذاة المشوّشة؛ يحتاج تقطيراً إلى العربية. | **المصدر الأول لحصة اليابانية (25%):** أخذ السطور اليابانية وتقطيرها مباشرة إلى العربية (مع إمكانية استخدام الإنجليزية كمرجع للمعلّم فقط عند الحاجة). |
| **KFTT** | [HF `may-ohta/kftt`](https://huggingface.co/datasets/may-ohta/kftt) · [HF `nntsuzu/KFTT`](https://huggingface.co/datasets/nntsuzu/KFTT) | بحث مفتوح (مشتق من ويكيبيديا) | `ja-en` ثقافي وموسوعي | متوسط | **المزايا:** غني بأسماء الأعلام والمصطلحات الثقافية اليابانية. **العيوب:** نبرة ويكيبيديا الرسمية. | داعم ثانوي لتعريب الأسماء والمصطلحات اليابانية. |
| **AraBench & MADAR** | [AraBench](https://huggingface.co/datasets/arbml/AraBench) · [Roots](https://huggingface.co/datasets/bigscience-data/roots_ar_arabench) · [MADAR](https://madar.camel-lab.com/) · [CAMeL-Lab](https://github.com/CAMeL-Lab) · [MADAR-TUN](https://huggingface.co/datasets/tunis-ai/MADAR-TUN) | MADAR: **CC BY-NC / NC-SA**؛ أجزاء Roots تحت CC-BY/Apache مع احتفاظها بشروط المصدر | MADAR Subtask 1: ~2,000 جملة × 25 مدينة عربية + الفصحى (+ EN/FR) | تقييم/تطبيع لهجات عربية | **المزايا:** ممتازة لفهم اللهجات وبناء/معايرة مصنّفات اللهجة. **العيوب:** **لا تُستخدم أبداً كمخرجات عربية** عند التدريب على الفصحى! | **فلترة اللهجات فقط** (أو تدريب تحويل اللهجة → فصحى في مسار منفصل مستقبلاً). |
| **مرايا إضافية على HF** | [`ailsntua/gambit-plus`](https://huggingface.co/datasets/ailsntua/gambit-plus) (`tr-ar`) · [`parallel-sentences-opensubtitles`](https://huggingface.co/datasets/sentence-transformers/parallel-sentences-opensubtitles) | يُتحقق من كل بطاقة قبل أي استخدام تجاري | `tr-ar` و `en/ja/ko-ar` | متوسطة/جاهزة | **المزايا:** توفر وقت التجميع لتجارب `tr-ar`/`ja-ar`/`ko-ar`. **العيوب:** تتطلب تدقيق المصدر والترخيص. | تجارب سريعة للتركية واليابانية والكورية بعد تدقيق الجودة. |

### 1.2 مصادر نصوص وفيديو مفتوحة الترخيص لتقطير المعلّم (Clean Open Transcript Sources)

لإنتاج بيانات تقطير عالية الجودة وقانونية بالكامل (بإمكانية إعادة التوزيع في النماذج المفتوحة):
1. **أفلام Blender Studio المفتوحة** — [`studio.blender.org/films`](https://studio.blender.org/films): حوارات سينمائية حقيقية متعددة الشخصيات بملفات `.srt` رسمية، معظمها تحت **CC BY 2.5 / 3.0 / 4.0** (*Elephants Dream*, *Big Buck Bunny*, *Sintel*, *Tears of Steel*, *Spring*). **تنبيه:** استثنِ فيلم *Agent 327: Operation Barbershop* لأن رخصته **CC BY-ND 2.0** (تمنع الأعمال المشتقة).
2. **Mozilla Common Voice** — [`commonvoice.mozilla.org`](https://commonvoice.mozilla.org/): رخصة **CC0 (ملك عام)**؛ جمل منطوقة قصيرة ونظيفة عبر `ar, ja, ko, tr, en, es, fr, de, it`.
3. **LibriSpeech** — [`openslr/librispeech_asr`](https://huggingface.co/datasets/openslr/librispeech_asr): رخصة **CC BY 4.0** (~1,000 ساعة نصوص إنجليزية نظيفة، نبرة سردية/أدبية).
4. **Google FLEURS** — [`google/fleurs`](https://huggingface.co/datasets/google/fleurs): رخصة **CC BY 4.0** (100+ لغة تشمل `ar, ja, ko, tr`) — مثالية **لاختبار خط Subloc كاملاً من الصوت إلى الترجمة (ASR → Translation)**!

---

## القسم 2: مواقع ومنصات الترجمة المجتمعية والإرشاد القانوني والجودة

> **تنبيه مهم:** هذه المنصات تستضيف ترجمات أعمال تجارية محمية بحقوق النشر (أفلام، مسلسلات، أنمي). تُذكر هنا لتوثيق المنظومة ولأغراض **المشاهدة الشخصية أو التقييم المحلي الخاص غير المُعاد توزيعه فقط** — **يُحظر** سحبها وتجميعها كبيانات تدريب عامة.

### 2.1 مقارنة مواقع الترجمة والواجهات البرمجية (APIs)

| المنصة | الرابط وواجهة API الموثّقة | حالة الـ API والحدود | أقوى اللغات والتغطية | ملاحظات الجودة والحالة الحالية |
| --- | --- | --- | --- | --- |
| **OpenSubtitles.com** *(البديل الحديث لـ `.org`)* | [`api.opensubtitles.com/api/v1/`](https://api.opensubtitles.com/api/v1/) · [التوثيق](https://opensubtitles.stoplight.io/) · القديم: [`opensubtitles.org`](https://www.opensubtitles.org/) | **REST API نشط** (`Api-Key` + Bearer + `User-Agent`). واجهة `.org` XML-RPC **أُغلقت نهائياً أواخر 2023**. المجاني: ~10–20 تحميل/يوم (حتى 300 بشارات المساهمة؛ مجهول ~5/يوم)؛ VIP: 1,000 تحميل/يوم. | أضخم أرشيف عالمي وعربي (`en, ja, ko, tr` والأوروبية). | تباين هائل في جودة العربية (خليط بين ترجمات احترافية وترجمات آلية خام رديئة). |
| **SubDL** | [`subdl.com`](https://subdl.com) · [`api.subdl.com/api/v1/subtitles`](https://api.subdl.com/api/v1/subtitles) | **REST API نشط** (`api_key`). المجاني: 2,000 بحث / 50 تحميل/يوم؛ مجهول ~300/يوم؛ Pro: 30,000 بحث / 2,000 تحميل/يوم. | ملايين الملفات في 90+ لغة؛ **أرشيف عربي قوي ونشط** متوافق مع نسخ WEB-DL/BluRay. | وجهة رئيسية بعد إغلاق Subscene. **احذر:** الفئات المدفوعة تتضمن ترجمات مولّدة بالذكاء الاصطناعي (قد تسبب دورات MT رديئة). |
| **SubSource** *(الوريث الأبرز لـ Subscene)* | [`subsource.net`](https://subsource.net) · [`api.subsource.net/api/v1`](https://api.subsource.net/api/v1) | **REST API نشط** (`X-API-Key`). المجاني: 60 طلب/دقيقة، 1,800/ساعة، 7,200/يوم. | **مجموعة عربية مجتمعية قوية جداً** تكمل إرث Subscene. | أفضل بديل مجتمعي منقّح للعربية إلى جانب SubDL. |
| **Jimaku.cc** *(الوريث الحديث لـ Kitsunekko)* | [`jimaku.cc`](https://jimaku.cc) · [توثيق API](https://jimaku.cc/api/docs) | **REST API نشط** (مفتاح من إعدادات الحساب؛ مدعوم في Bazarr و Jimakufin؛ تنزيل ZIP جماعي). | **ترجمات يابانية (`.srt`/`.ass`) للأنمي والدراما اليابانية** مفهرسة بمعرّفات AniList وبحث ضبابي JP/Romaji/EN. | يدمج أرشيف Kitsunekko التاريخي مع البث الجديد — ممتاز كمصدر مرجعي لتقييم النصوص اليابانية. |
| **Kitsunekko** *(أرشيف تاريخي)* | `kitsunekko.net` (غير مستقر) · مرايا GitHub في [`Ajatt-Tools`](https://github.com/Ajatt-Tools) | لا يوجد API حديث؛ الموقع القديم يعاني توقفات ومشاكل أمنية. | أرشيف تاريخي ضخم لترجمات الأنمي اليابانية المفرّغة يدوياً ومن البث التلفزيوني. | عملياً حلّ محله `Jimaku.cc`، والأرشيف محفوظ في `Ajatt-Tools`. |
| **AnimeTosho** | [`animetosho.org`](https://animetosho.org) | لا يوجد REST API مخصص للنصوص؛ فهرس RSS/بحث متكامل مع Bazarr. | إصدارات الأنمي ومسارات softsub/hardsub (قوي في `en` و `ja` وبعض `ar`). | مجمّع إصدارات وليس واجهة نصوص مستقلة. |
| **Podnapisi / Addic7ed / TVsubtitles** | [`podnapisi.net`](https://www.podnapisi.net) · [`addic7ed.com`](https://www.addic7ed.com) · [`tvsubtitles.net`](http://www.tvsubtitles.net) | لا توجد واجهات REST رسمية حديثة (حماية Cloudflare/تعطّل قوالب HTML/توقفات متقطعة). | قوية في الأوروبية/الإنجليزية؛ **العربية شحيحة أو قديمة**. | أولوية منخفضة مقارنةً بـ OpenSubtitles.com و SubDL و SubSource. |
| **Subscene / Subf2m / YTS-Subs** | *(مغلقة / غير مستقرة)* | **أُغلق Subscene نهائياً في مايو 2024** (احذر المواقع المقلّدة). `Subf2m` يبدّل نطاقاته باستمرار، و `YTS-Subs` غير مستقر. | كانت مراكز ضخمة للعربية سابقاً. | **تحذير مهم:** لا تعتمد على شروحات قديمة تشير إلى Subscene. |

### 2.2 الإرشاد القانوني والتراخيص (Legal & Licensing Guidance)

- **الترجمات والـ Fansubs أعمال مشتقة (Derivative Works):** بموجب **اتفاقية برن (المادة 8 — حق الترجمة)** وقوانين حقوق النشر الوطنية (مثل 17 U.S.C. § 101)، تُعد الترجمات والـ Closed Captions أعمالاً مشتقة من السيناريو والعمل السمعي البصري الأصلي. وتقضي المحاكم الأوروبية وغيرها بأن إنشاء وتوزيع الـ Fansubs دون ترخيص ينتهك حقوق المالك حتى لو وُزّعت مجاناً كملفات `.srt`.
- **التمييز بين الاستخدامات:**
  1. **بيانات التدريب المفتوحة / الأوزان القابلة للنشر العام:** التزم بـ **المدونات المفتوحة المتساهلة** (`Tatoeba` CC BY، `Common Voice` CC0، `LibriSpeech` CC BY 4.0، `Blender Open Movies` CC BY مع استثناء *Agent 327*، و `JESC` CC BY-SA 4.0 مع احترام شرط ShareAlike) + **التقطير المحلي عبر معلمين برخصة Apache 2.0**.
  2. **المدونات البحثية غير التجارية (`TED2020`, `QED`, `IWSLT 2017`, `MADAR`, `OpenSubtitles2024`):** ممتازة للبحث والتقييم الداخلي، مع وجوب احترام قيود NC/ND وسياسات الإزالة وعدم إعادة نشر النصوص الخام.
  3. **ملفات الأفلام/المسلسلات التجارية (أو مواقع الترجمة المجتمعية وملفات الاختبار المحلية الخاصة):** تبقى **محلية وخاصة 100% لأغراض التقييم الشخصي فقط** — لا تُرفع إلى Git ولا تُنشر ضمن أي مجموعة بيانات.

### 2.3 سبع مخاطر جودة في ملفات الترجمة الخام — ولماذا يتفوق التقطير (Teacher Distillation) بـ 10×

1. **اختلال التزامن واختلاف معدل الإطارات (Timing Desync / FPS Drift):** اختلاف النسخ (23.976 مقابل 25 fps أو النسخ الممتدة) يربط سطراً عربياً بسطر أجنبي خاطئ (وحتى خوارزميات تداخل التوقيت مثل Al-Obaidli et al. 2016 وإعادة التقييم العصبي Kouylekov et al. 2018 لا تحلها كلياً).
2. **تلوّث الترجمة الآلية الخام (MT Junk):** آلاف الرفوعات الجديدة هي ترجمات آلية حرفية غير محرّرة تسبّب «انهيار النموذج» نحو صياغة ركيكة جامدة.
3. **أخطاء الترجمة بالوسيط الإنجليزي (Double-Pivot على `ja/ko/tr → ar`):** أغلب ترجمات الأنمي والدراما العربية مترجمة عن الإنجليزية لا عن الأصل، مما يضيّع صيغ الاحترام والفروق الدقيقة والضمائر المحذوفة.
4. **تسرّب الأحرف الفارسية والأردية (`پ چ ژ گ ک ی`):** شائع جداً في ملفات OpenSubtitles ويلوّث مخرجات النموذج بحروف غير عربية قياسية.
5. **خلط اللهجات مقابل معيار Netflix للفصحى البيضاء:** اختلاط المصري والشامي والخليجي داخل نفس العمل، بينما يشترط دليل Netflix للترجمة العربية (`partnerhelp.netflixstudios.com`) **فصحى حديثة سلسة وطبيعية** وقاعدة 42 حرفاً للسطر / سطرين كحد أقصى.
6. **أخطاء جنس المخاطَب والمتكلم (Grammatical Gender):** المدونات القائمة على «جملة مقابل جملة» لا تملك سياق المشهد ولا تستطيع تعليم النموذج اختيار المؤنث (`أنتي / لكي / كنتي`) أو الجمع (`أنتم`) بناءً على السياق والمتحدثين، بعكس التقطير داخل نافذة Subloc (`before=8`, `after=3`, `speaker`/`voice`/`to`)!
7. **الإعلانات والوسوم وتواقيع المترجمين:** روابط المواقع وعبارات `ترجمة فلان` ووسوم HTML المكسورة تُفسد تدريب LoRA بشدة في نماذج 4B.

---

## القسم 3: منظومة التدريب الدقيق والتقطير والتحويل لـ `Gemma 4 E4B`

### 3.1 نماذج الأساس والتراخيص (Base vs. Uncensored Checkpoints)

| النموذج / المستودع | الصيغة | الترخيص | قابل للتدريب مباشرة؟ | الملاحظات والتوصية |
| --- | --- | --- | --- | --- |
| [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) | Safetensors (BF16) | **Apache 2.0** (غير مقيد، تجاري مسموح) | **نعم (موصى به)** | الإصدار الرسمي من Google DeepMind؛ بعكس Gemma 2/3، أصبحت Gemma 4 تحت Apache 2.0 بالكامل! |
| [`unsloth/gemma-4-E4B-it`](https://huggingface.co/unsloth/gemma-4-E4B-it) | Safetensors | **Apache 2.0** | **نعم (الأفضل مع Unsloth)** | نسخة مطابقة مستضافة لدى Unsloth ومهيّأة للتحميل السريع مع خط تدريب Unsloth. |
| [`unsloth/gemma-4-E4B-it-unsloth-bnb-4bit`](https://huggingface.co/unsloth/gemma-4-E4B-it-unsloth-bnb-4bit) | 4-bit BnB Safetensors | **Apache 2.0** | **نعم (QLoRA)** | جاهزة لـ QLoRA منخفض استهلاك الذاكرة (~10–12 GB VRAM). |
| [`HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive`](https://huggingface.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive) | **GGUF فقط** (+ `mmproj`) | موسوم `license: gemma` | **لا (لا يوجد `.safetensors`)** | النموذج الافتراضي الحالي في `subloc/catalog.py` (`Q4_K_M`, 5.34 GB). لا يمكن تدريبه مباشرةً في Unsloth/PEFT. |
| بدائل مجتمعية منزوعة الرفض (`Safetensors`) | BF16 Safetensors | راجع بطاقة كل مستودع | نعم (اختياري عند الحاجة فقط) | أمثلة HF repo IDs: `InfinimindCreations/gemma-4-E4B-it-uncensored`، `PhillyLabs/Gemma-4-E4B-IT-ABLITERATED-UNCENSORED-PHILADELPHIA-CLASS`، `wangzhang/gemma-4-E4B-it-abliterix`، `huihui-ai/Huihui-gemma-4-E4B-it-abliterated`. |

**التوصية:** ابدأ التدريب من **`unsloth/gemma-4-E4B-it`** (Apache 2.0). تدريب SFT على حوارات أفلام واقعية (بما فيها العامية والجدال الدرامي المشروع) يعالج معظم حالات الرفض المبالغ فيها تلقائياً دون مخاطرة تدهور الجودة التي قد يسبّبها الـ abliteration العنيف؛ ولا تلجأ لقاعدة abliterated إلا إذا أظهر التقييم الذهبي رفضاً فعلياً لترجمة حوارات عادية.

### 3.2 الخصائص المعمارية الحرجة في `Gemma 4 E4B` (نقاط تمنع أخطاء صامتة!)

- **حجم المعاملات:** **~4.5B نشط** / **~8B إجمالي** على القرص، مع **42 طبقة** و **Per-Layer Embeddings (PLE)** (`gemma4.embedding_length_per_layer_input`) و **مشاركة طبقات KV (`num_kv_shared_layers`)** وسياق أصلي **128K**.
- **قيمة الخسارة الابتدائية طبيعية عند ~13–15:** يوثّق فريق Unsloth أن خسارة بداية التدريب على E2B/E4B تبدأ حول **13–15** (بينما 26B/31B تبدأ عند 1–3) بسبب البنية المعمارية — فلا توقف التدريب ظناً بوجود خلل.
- **تغيير رموز القالب (CRITICAL — مختلفة عن Gemma 3!):**
  استبدلت Gemma 4 رمزي `<start_of_turn>`/`<end_of_turn>` بـ **`<|turn>`** و **`<turn|>`**:
  ```text
  <|turn>user
  ...<turn|>
  <|turn>model
  ...<turn|>
  ```
- **تعطيل نمط التفكير (Thinking Mode) لتطابق Subloc:**
  يرسل `subloc/llm.py` الخيار `reasoning_effort="none"` في كل طلب؛ لذا يجب التدريب بقالب **`chat_template="gemma-4"`** (**وليس** `"gemma-4-thinking"`), مع **خلو مخرجات المساعد تماماً من `<|channel>thought ... <channel|>`**، والتأكد من بقاء قالب Jinja سليماً في ملف GGUF لأن `subloc/engine.py` يشغّل `llama-server.exe` مع `--jinja`.

### 3.3 إعداد Unsloth + TRL على RTX 4090 (WSL2 Ubuntu مقابل Windows)

- **البيئة الموصى بها:** **WSL2 Ubuntu** (وليس Python على Windows مباشرة) داخل بيئة افتراضية مستقلة (`~/venvs/subloc-ft`) لا تمسّ `.venv` الخاصة بـ Subloc.
- **قواعد WSL2 الحاسمة:**
  1. ثبّت أحدث تعريف NVIDIA على Windows (570+/580+) و **لا تثبّت CUDA Toolkit داخل WSL2**.
  2. حدّد ذاكرة WSL2 في `C:\Users\<User>\.wslconfig` لتجنب قتل المجمّع (مع 96 GB RAM على الجهاز):
     ```ini
     [wsl2]
     memory=48GB
     ```
  3. ثبّت PyTorch بـ CUDA أولاً ثم `unsloth`، و **لا تشغّل `pip install -U triton` منفرداً أبداً** (يكسر توافق Triton المجمّع مع PyTorch).
  4. عند الحاجة لبناء إضافات CUDA من المصدر: `export TORCH_CUDA_ARCH_LIST="8.9"` (RTX 4090 Ada).
- **ميزانية VRAM المقاسة (من [توثيق Unsloth لـ Gemma 4](https://unsloth.ai/docs/models/gemma-4/train.md)):**
  - **4-bit QLoRA (`load_in_4bit=True`):** **~10–12 GB VRAM** (حتى ~17 GB مع سياقات طويلة).
  - **BF16 LoRA (`load_in_4bit=False`):** **~16–17 GB VRAM** — يتسع بأريحية على RTX 4090 (24 GB) ويعطي تدرجات أنظف لصرف وإملاء العربية!
  - **Full Fine-Tuning (FFT):** يتطلب **32 GB+ VRAM** (خارج حدود 4090 واحدة).

| أداة التدريب | الرابط الموثّق | نقاط القوة | التوصية لـ Subloc |
| --- | --- | --- | --- |
| **Unsloth + TRL (WSL2)** | [GitHub](https://github.com/unslothai/unsloth) · [Gemma 4 Guide](https://unsloth.ai/docs/models/gemma-4/train.md) · [TRL](https://huggingface.co/docs/trl/index) | أقل استهلاك VRAM، أسرع LoRA على بطاقة واحدة، يعالج مشكلة `num_kv_shared_layers` في Gemma 4 تلقائياً، ويدعم `train_on_responses_only`. | **الخيار الأساسي المعتمد** لـ SFT و DPO. |
| **Vanilla HF TRL** | [`SFTTrainer`](https://huggingface.co/docs/trl/sft_trainer) · [`DPOTrainer`](https://huggingface.co/docs/trl/dpo_trainer) · [`ORPO`](https://huggingface.co/docs/trl/trainer) | مرجعي ومحدّث فورياً؛ واجهة نظيفة. | بديل احتياطي إذا ظهر تعارض إصدار في Unsloth. |
| **Axolotl / LLaMA-Factory** | [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) · [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | مناسب للتوسع متعدد البطاقات أو واجهة ويب سريعة. | طبقة تجريد إضافية غير ضرورية لـ 4090 واحدة وتصعّب تنقيح قناع قوالب JSON. |

### 3.4 وصفة SFT + Completion-Only Loss + DPO / ORPO

#### المرحلة 1 — التدريب الموجّه (SFT LoRA) مع حجب خسارة الموجه (Completion-Only Loss)
- **حجب الموجه إلزامي (`train_on_responses_only`):** يحسب الخسارة على رد JSON الخاص بالمساعد فقط (`-100` لباقي الرموز):
  ```python
  from unsloth.chat_templates import train_on_responses_only

  trainer = train_on_responses_only(
      trainer,
      instruction_part="<|turn>user\n",
      response_part="<|turn>model\n",
  )
  ```
  *فحص إلزامي قبل بدء التدريب:* فك تشفير الرموز غير `-100` للعينة `0` وتأكد أنها تبدأ بـ `{"lines":[` وتنتهي بـ `<turn|>` فقط (خطأ `All labels in your dataset are -100` يعني عدم تطابق `instruction_part`/`response_part` مع القالب المولّد).
- **المعاملات الفائقة المبدئية (`configs/sft_gemma4_e4b.yaml`):**
  - `r = 32` (`16` للتجربة المبدئية 2k، و `32`–`64` للنسخة الكاملة)، `lora_alpha = 64`، `lora_dropout = 0`، جميع طبقات الإسقاط السبعة (`q/k/v/o/gate/up/down_proj`)، `use_gradient_checkpointing = "unsloth"`.
  - `max_seq_length = 8192`، `per_device_train_batch_size = 1`، `gradient_accumulation_steps = 16` (حجم دفعة فعلي **16**).
  - `learning_rate = 1e-4` (لـ BF16 LoRA) إلى `2e-4` (لـ QLoRA) مع `cosine` و `warmup_ratio = 0.05`، `num_train_epochs = 2`، `bf16 = True`، `optim = "adamw_8bit"`.

#### المرحلة 2 (اختيارية) — ضبط التفضيلات (DPO / ORPO) للقضاء على الأخطاء المتبقية
- **توليد أزواج `(chosen, rejected)` تلقائياً بلا كتابة يدوية:**
  - **الاقتطاع (Truncation):** `chosen` = ترجمة المعلّم الكاملة، `rejected` = إخراج E4B الأساسي الذي بتر آخر الجملة.
  - **الحرفية (Literalism):** `chosen` = صياغة طبيعية محاورة (`31B-it`)، `rejected` = ترجمة حرفية جامدة.
  - **تسرّب اللاتينية / الفارسية:** `chosen` = عربية معرّبة نظيفة، `rejected` = إخراج يترك `Milan`/`Tokyo` أو أحرف فارسية.
  - **جنس المخاطَب (`to` / `voice`):** `chosen` = مطابقة صحيحة للمؤنث/الجمع، `rejected` = تذكير خاطئ على نفس الموجه.
  - **كسر JSON / انزياح `id`:** `chosen` = JSON سليم، `rejected` = مخرج مكسور أو ناقص.
- **معاملات `DPOTrainer`:** `learning_rate = 2e-6` إلى `5e-6` (أقل بـ 20–50× من SFT لتفادي تدهور النحو العربي!)، `beta = 0.1`–`0.3`، `num_train_epochs = 1`. (بديل `ORPOTrainer` متاح إذا احتجت دمجاً في مرحلة واحدة دون نموذج مرجعي في الذاكرة.)

### 3.5 النماذج المعلّمة المحلية (Apache 2.0) مقابل قيود API التجارية

| خيار المعلّم | الترخيص / الشروط | ملاءمة RTX 4090 (24 GB) | السرعة والتكلفة | الحكم |
| --- | --- | --- | --- | --- |
| **Gemini API / Batch API** | **مقيّدة:** تحظر [شروط Gemini API](https://ai.google.dev/gemini-api/terms) (*Use Restrictions*) استخدام الخدمة لبناء نماذج منافسة أو استخراج/نسخ النماذج. | سحابي | خصم 50% عبر Batch API ([الأسعار](https://ai.google.dev/gemini-api/docs/pricing)) | **تجنّبه لتقطير نموذج عام قابل لإعادة التوزيع.** |
| [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) | **Apache 2.0** (حرية كاملة في التقطير والنشر!) | ~16–18 GB (`Q4_K_M`, MoE ~4B نشط) — **مثالي على 4090** | **~150–180 tok/s** سياق قصير (~90–110 سياق ممتلئ)، **`$0`** | **المعلّم الأساسي الأفضل** لتقطير 10k–15k دفعة خلال ليالٍ قليلة! |
| [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) | **Apache 2.0** | ~22–24 GB (`Q4_K_M` كثيف؛ يتطلب ضبط السياق أو `q8_0`/`q4_0` KV) | **~35–45 tok/s**، **`$0`** | **حَكَم الجودة والمشاهد الصعبة** وتوليد أزواج `chosen` لـ DPO. |
| [`Qwen/Qwen3-32B`](https://huggingface.co/Qwen/Qwen3-32B) | **Apache 2.0** | تفريغ جزئي إلى 96 GB RAM أو `IQ4_XS` | أبطأ من MoE 26B، **`$0`** | **مراجع ثانٍ ممتاز لليابانية والكورية والصينية** (فك الفاعل المحذوف والضمائر). |

### 3.6 دليل تحويل `GGUF` ومعايرة `imatrix` متعددة اللغات (`llama.cpp`)

1. **استخدم نسخة كاملة ومستقلة من [`llama.cpp`](https://github.com/ggml-org/llama.cpp):** لأن `subloc/cuda.py` يحذف كل الأدوات عدا `llama-server.exe` وملفات DLL (لا يحتوي على `llama-imatrix` أو `llama-quantize`).
2. **ثبّت `transformers >= 5.0.0`** عند تشغيل `convert_hf_to_gguf.py` لتجنب أخطاء `.keys()` على ملفات إعداد Gemma 4.
3. **تابع مشكلة PLE في `llama.cpp`:** المشكلة [`ggml-org/llama.cpp#22243`](https://github.com/ggml-org/llama.cpp/issues/22243) تخص طبقات Per-Layer Embeddings في Gemma 4 E2B/E4B — احرص دائماً على تحديث `llama.cpp` قبل التكميم وتحديث المحرك داخل Subloc (**إعدادات المترجم ← التحقق من إصدار أحدث**)، وقارن عدة ترجمات عربية بين نسخة BF16 ونسخة GGUF للتأكد من التطابق.
4. **الأوامر الدقيقة للتصدير:**
   ```python
   # 1. دمج LoRA في أوزان BF16 (داخل بيئة WSL2)
   model.save_pretrained_merged(
       "Finetune/outputs/subloc-gemma4-e4b-merged-bf16",
       tokenizer,
       save_method="merged_16bit",
   )
   ```
   ```bash
   # 2. التحويل إلى BF16 GGUF غير مضغوط
   python /path/to/llama.cpp/convert_hf_to_gguf.py \
     Finetune/outputs/subloc-gemma4-e4b-merged-bf16 \
     --outtype bf16 \
     --outfile Finetune/models/subloc-gemma4-e4b-bf16.gguf

   # 3. حساب مصفوفة الأهمية (imatrix) على نص ترجمات متعدد اللغات (وليس ويكيبيديا إنجليزية!)
   #    الخلطة: 40% عربي | 25% إنجليزي | 15% ياباني | 10% كوري+تركي | 10% قوالب JSON Subloc مع <|turn>
   /path/to/llama.cpp/build/bin/llama-imatrix \
     -m Finetune/models/subloc-gemma4-e4b-bf16.gguf \
     -f Finetune/data/processed/calibration_multilingual_subs.txt \
     -o Finetune/models/subloc-gemma4-e4b.imatrix.gguf \
     -ngl 99 --parse-special --output-frequency 10

   # 4. التكميم إلى Q4_K_M مع حماية أوزان الحروف والمخرجات على q8_0 (للحفاظ على دقة العربية و PLE)
   /path/to/llama.cpp/build/bin/llama-quantize \
     --imatrix Finetune/models/subloc-gemma4-e4b.imatrix.gguf \
     --token-embedding-type q8_0 \
     --output-tensor-type q8_0 \
     Finetune/models/subloc-gemma4-e4b-bf16.gguf \
     Finetune/models/subloc-gemma4-e4b-Q4_K_M.gguf \
     Q4_K_M

   # 5. نسخة Q6_K المرجعية للمقارنة الدقيقة مع BF16
   /path/to/llama.cpp/build/bin/llama-quantize \
     --imatrix Finetune/models/subloc-gemma4-e4b.imatrix.gguf \
     Finetune/models/subloc-gemma4-e4b-bf16.gguf \
     Finetune/models/subloc-gemma4-e4b-Q6_K.gguf \
     Q6_K
   ```
5. **التحقق داخل Subloc:** افتح **إعدادات المترجم… ← اختر ملف `.gguf`…** واختر `subloc-gemma4-e4b-Q4_K_M.gguf`؛ راقب السجل `<data_dir>/logs/translator-engine.log` وتأكد أن `llama-server.exe ... --jinja --no-webui` يعمل بسلاسة دون أخطاء قالب أو إعادة محاولة JSON.

---

## القسم 4: خلطة البيانات الموصى بها وبوابات الجودة وتصميم مجموعة التقييم

### 4.1 نسب اللغات والأنواع وحجم التدريب (`configs/dataset_mix.yaml`)

- **التقسيم العام للغة الهدف (لمنع النسيان الكارثي):**
  - **90% نحو العربية (`→ ar`)** بأسلوب Subloc `v3` (الفصحى البيضاء المبسّطة، الياء الظاهرة للمؤنث، تعريب الأسماء الأجنبية).
  - **10% احتفاظ متعدد اللغات (`→ es / fr / de / en / ja`)** لضمان عدم تدهور قدرة النموذج على اللغات الأخرى في Subloc.
- **توزيع اللغات المصدرية داخل شريحة العربية (90%):**
  - **40% الإنجليزية (`en`):** أفلام، مسلسلات، بودكاست، مقابلات، نصوص Blender/TED/LibriSpeech.
  - **25% اليابانية والأنمي (`ja`):** حوارات أنمي ودراما يابانية مباشرة `ja → ar` من `JESC` (دون ترجمة وسيطة).
  - **15% الكورية (`ko`):** حوارات دراما وبرامج كورية مباشرة `ko → ar`.
  - **10% التركية (`tr`):** حوارات دراما تركية مباشرة `tr → ar`.
  - **10% الأوروبية وغيرها (`it, es, fr, de, ru, zh, mixed`):** لتغطية سياقات Subloc متعددة اللغات وحالات تبدّل اللغة (`"lang"`).
- **تغطية ميزات Subloc `v3` داخل الدفعات:** ~25% دفعات مع `speaker`/`voice`/`to` (لتعليم مطابقة جنس المخاطَب بدقة)، ~20% دفعات مع قائمة مصطلحات (`glossary`)، ~30% دفعات تتضمن `"continues": true` (خصوصاً للغات `SOV` مثل `ja/ko/tr`)، و 0% حقل `max_chars` الملغى.
- **الحجم الموصى به:**
  - **النسخة التجريبية (Pilot):** **2,000 دفعة** (~40,000–50,000 سطر ترجمة) — تثبت سلامة خط البيانات والتدريب والتحويل خلال يومين.
  - **الإصدار الأول الكامل (`v1`):** **10,000–15,000 دفعة** (~250,000–350,000 سطر) — كافية لتخصص عميق لـ LoRA دون إجهاد مفرط أو حفظ حرفي.

### 4.2 بوابات الجودة الآلية (Automated Quality Gates)

تنفَّذ آلياً قبل أي تدريب عبر [`Finetune/scripts/schema_validator.py`](scripts/schema_validator.py):
1. **سلامة البنية والـ JSON الصارم:** تطابق `{"lines": [...]}`، خلو تام من `<|channel>thought`، وخلو تام من حقل `max_chars` القديم.
2. **اكتمال المعرّفات وترتيبها:** صفر نقص، صفر تكرار، صفر معرّفات مخترعة، وتطابق تام مع ترتيب الإدخال.
3. **رسوّ الاقتباس (`src` Anchoring):** التحقق عبر `subloc.translate.anchored` من أن كل سطر يقتبس بداية سطره الصحيح (منع الانزياح بين السطور).
4. **سلامة حقل `to`:** عند وجود `speaker`/`voice`، وجود `"to"` لكل سطر واستحالة مخاطبة المتحدث لنفسه (`to != speaker`).
5. **نظافة العربية:** رفض أي حرف فارسي/أردي (`subloc.langs._ARABIC_LETTERS` + `چ`)، ورفض الكلمات اللاتينية المتسرّبة (مثل `Milan`/`Tokyo`/`CEO`) مع السماح بأكواد الطرازات الرقمية (`iPhone 15`, `S13`, `86`).
6. **حارس الاقتطاع والتمدد:** رفض نسب الطول الشاذة (`len(tgt)/len(src)` أقل من `0.30` أو أكبر من `3.00` للغات غير CJK، وأقل من `0.70` أو أكبر من `6.50` للغات CJK الكثيفة).
7. **تنظيف المصادر الخام:** إزالة تواقيع المترجمين والروابط والإعلانات، فلترة اللهجات غير الفصحى، وإزالة تكرار العبارات النمطية (`نعم`، `حسناً`).

### 4.3 تصميم مجموعة التقييم الذهبية (Gold Eval Set — 400 إلى 500 سطر معزول)

لا تدخل أي عينة تقييم في التدريب إطلاقاً، وتُقاس النتائج على مسارين متوازيين:
1. **المقاييس العامة القابلة للتكرار:** `FLORES+` (`devtest` لكل اللغات → `arb_Arab` + فحص عدم النسيان لـ `en → fr/es`)، و `IWSLT 2017` (`en-ar`)، ومجموعة اختبار `OpenSubtitles2024` المعزولة.
2. **مجموعة التقييم الذهبية الخاصة بـ Subloc (400–500 سطر):**
   - ~160 سطراً إنجليزياً (حوارات سريعة، تعابير اصطلاحية، جمل طويلة مزدوجة الجُمل، أكواد منتجات).
   - ~120 سطراً يابانياً/أنمي (ضمائر محذوفة، صيغ احترام، `continues: true` بلغة SOV).
   - ~70 سطراً كورياً + ~50 سطراً تركياً + ~50 سطراً أوروبياً (`it/es/fr/de`).
   - شريحة مخصصة (~100 سطر مدمجة أعلاه) تحوي بيانات `speaker`/`voice`/`to` لاختبار دقة تذكير/تأنيث وجمع المخاطَب بالياء الظاهرة (`أنتي / لكي / كنتي`)، إلى جانب اختبارات عملية محلية خاصة (غير مرفوعة على Git) داخل التطبيق نفسه.

---

## القسم 5: خطة العمل القابلة للتنفيذ والتقديرات الواقعية (Phase 1 → Phase 4)

| المرحلة | الأنشطة الأساسية | الزمن التقريبي (على RTX 4090) | القرص المطلوب | استهلاك VRAM |
| --- | --- | --- | --- | --- |
| **Phase 1: تجهيز المصادر والتقطير التجريبي (Pilot)** | بناء `prepare_sources.py` + `distill_local.py`؛ تقطير **2,000 دفعة** بـ `gemma-4-26B-A4B-it` (~120–160 tok/s)؛ تمريرها على `schema_validator.py`؛ بناء Gold Eval Set (450 سطراً). | ~4–6 ساعات برمجة + ~3–5 ساعات تقطير محلي | ~15–20 GB (نصوص + نموذج المعلّم `26B` إن لم يكن موجوداً) | ~17–18 GB (`26B-A4B-it` Q4_K_M) |
| **Phase 2: تدريب Pilot وتجربة خط التصدير كاملاً** | إعداد WSL2 venv (`requirements.txt`, `.wslconfig memory=48GB`)؛ بناء `train_sft.py`؛ تدريب 2 epochs (`BF16 LoRA` r=16)؛ دمج BF16 → `convert_hf_to_gguf` → `imatrix` → `Q4_K_M` + `Q6_K`؛ اختبار داخل Subloc. | ~1–2 ساعة إعداد + ~1–2 ساعة تدريب + ~20 دقيقة تحويل/تكميم | ~35–40 GB (وزن أساسي ~16 GB + مدمج ~16 GB + GGUFs ~12 GB) | ~16–17 GB (BF16 LoRA) أو ~10–12 GB (QLoRA) |
| **Phase 3: التوسع الكامل `v1` (10k–15k دفعة) + DPO اختياري** | تقطير 12,000 دفعة (90% AR + 10% replay)؛ مراجعة العينات الصعبة بـ `31B-it` / `Qwen3-32B`؛ تدريب `BF16 LoRA` (`r=32`, 2 epochs)؛ استخراج أزواج الفشل وتشغيل 1 epoch DPO (`lr=3e-6, beta=0.2`). | ~18–28 ساعة تقطير (على ليلتين) + ~5–8 ساعات SFT + ~1–2 ساعة DPO | ~60–80 GB إجمالي (بما فيه نقاط الحفظ المؤقتة) | ~16–18 GB (SFT/DPO) / ~22–24 GB (`31B-it` عند استخدامه) |
| **Phase 4: التقييم النهائي والتحقق في Subloc وقرار النشر** | مقارنة `Subloc-Gemma4-E4B` (`Q4_K_M` و `Q6_K`) ضد `HauhauCS E4B` و `26B-A4B` على Gold Eval و `FLORES+` و `IWSLT 2017`؛ قياس نسبة الاقتطاع، دقة التأنيث، صفر أخطاء JSON، سرعة tok/s؛ نشر الأوزان على HF (Apache 2.0) إن تجاوزت معايير القبول. | ~3–5 ساعات تقييم ومراجعة بشرية | ~12 GB للمخرجات النهائية (`Q4_K_M` ~5.5 GB + `Q6_K` ~6.8 GB) | ~6.5–8 GB تشغيل فعلي داخل Subloc |

---

## القسم 6: فهرس الروابط والمصادر الموثّقة (Verified Reference URLs)

### المدونات ومجموعات البيانات
- OPUS Portal: https://opus.nlpl.eu/
- OpenSubtitles (OPUS / HF 2024 / HF v2018): https://opus.nlpl.eu/OpenSubtitles.php · https://huggingface.co/datasets/Helsinki-NLP/OpenSubtitles2024 · https://huggingface.co/datasets/alamios/OpenSubtitles-v2018
- TED2020 / QED / Tatoeba: https://opus.nlpl.eu/TED2020.php · https://opus.nlpl.eu/QED.php · https://opus.nlpl.eu/Tatoeba.php · https://huggingface.co/datasets/ymoslem/Tatoeba-Translations
- CCMatrix / NLLB / MultiCCAligned / OPUS-100: https://opus.nlpl.eu/CCMatrix.php · https://opus.nlpl.eu/NLLB · https://opus.nlpl.eu/MultiCCAligned · https://huggingface.co/datasets/Helsinki-NLP/opus-100
- FLORES+ / FLORES / IWSLT 2017: https://huggingface.co/datasets/openlanguagedata/flores_plus · https://huggingface.co/datasets/facebook/flores · https://huggingface.co/datasets/IWSLT/iwslt2017
- JESC / KFTT: https://nlp.stanford.edu/projects/jesc · https://github.com/rpryzant/JESC · https://huggingface.co/datasets/nntsuzu/JESC · https://huggingface.co/datasets/may-ohta/kftt · https://huggingface.co/datasets/nntsuzu/KFTT
- AraBench / MADAR: https://huggingface.co/datasets/arbml/AraBench · https://huggingface.co/datasets/bigscience-data/roots_ar_arabench · https://madar.camel-lab.com/ · https://github.com/CAMeL-Lab · https://huggingface.co/datasets/tunis-ai/MADAR-TUN
- Niche HF pairs: https://huggingface.co/datasets/ailsntua/gambit-plus · https://huggingface.co/datasets/sentence-transformers/parallel-sentences-opensubtitles
- Open Transcript Sources: https://studio.blender.org/films · https://commonvoice.mozilla.org/ · https://huggingface.co/datasets/openslr/librispeech_asr · https://huggingface.co/datasets/google/fleurs

### مواقع ومنصات الترجمة (للتوثيق والتقييم المحلي فقط)
- OpenSubtitles.com API: https://api.opensubtitles.com/api/v1/ · https://opensubtitles.stoplight.io/ · https://www.opensubtitles.org/
- SubDL: https://subdl.com · https://api.subdl.com/api/v1/subtitles
- SubSource: https://subsource.net · https://api.subsource.net/api/v1
- Jimaku.cc / Ajatt-Tools / AnimeTosho: https://jimaku.cc · https://jimaku.cc/api/docs · https://github.com/Ajatt-Tools · https://animetosho.org
- Legacy / secondary sites: https://www.podnapisi.net · https://www.addic7ed.com · http://www.tvsubtitles.net

### النماذج وأدوات التدريب والتكميم والتراخيص
- Base & Subloc checkpoints: https://huggingface.co/google/gemma-4-E4B-it · https://huggingface.co/unsloth/gemma-4-E4B-it · https://huggingface.co/unsloth/gemma-4-E4B-it-unsloth-bnb-4bit · https://huggingface.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive
- Open-weight local teachers (Apache 2.0): https://huggingface.co/google/gemma-4-26B-A4B-it · https://huggingface.co/google/gemma-4-31B-it · https://huggingface.co/Qwen/Qwen3-32B
- Unsloth & TRL: https://unsloth.ai/docs/models/gemma-4/train.md · https://unsloth.ai/docs/ · https://unsloth.ai/docs/basics/fine-tuning-llms-with-unsloth · https://github.com/unslothai/unsloth · https://github.com/huggingface/trl · https://huggingface.co/docs/trl/index · https://huggingface.co/docs/trl/sft_trainer · https://huggingface.co/docs/trl/dpo_trainer · https://huggingface.co/docs/trl/trainer
- Alternative trainers: https://github.com/axolotl-ai-cloud/axolotl · https://github.com/hiyouga/LLaMA-Factory
- `llama.cpp` & PLE issue: https://github.com/ggml-org/llama.cpp · https://github.com/ggml-org/llama.cpp/issues/22243
- Gemini API Terms & Pricing: https://ai.google.dev/gemini-api/terms · https://ai.google.dev/gemini-api/docs/pricing
