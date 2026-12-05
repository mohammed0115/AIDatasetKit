# AIDatasetKit — Execution roadmap (G0.1 → G12)

**المصدر:**

- مبني على `docs/evidence/POST_G0_CAPABILITY_REALITY_AUDIT.md` (commit `9e82bd7` على `main`).
- المعرّفات `Gx-NN` تشير إلى صفوف جدول التدقيق.
- لا تقديرات زمنية؛ الحجم فقط: `S` / `M` / `L` / `XL`.

**قواعد لكل موجة:**

- موجة واحدة في كل تفويض.
- commits صغيرة وأحادية الغرض.
- لا skip لإخفاء فشل.
- CI على Windows وLinux لكل SHA يُعتمد.
- الموجة لا تُغلق إلا بمعيار قبول مُثبت بتشغيل.

**نسبة البوابة** = بنود `SUPPORTED_AND_TESTED` ÷ البنود المنطبقة. تُعاد حسابها من جدول التدقيق بعد كل موجة، ولا تُقدَّر.

---

## G0.1 — Hotfix قبل G1 (**منجز: PASS**، انظر `docs/evidence/G0_1_PROFILING_PERFORMANCE_HOTFIX_REPORT.md`)

| البند | المحتوى |
|---|---|
| Objective | إزالة P0-1: تراجع أداء الـprofiling الذي أدخله `79e7cc8` |
| Proven | عقد ترتيب المتعادلات صحيح ومُختبَر (`TestTieOrderDoesNotDependOnTheMachine`) |
| Gap | `_ties_in_order_of_appearance` حلقة Python بوصول pandas لكل عنصر؛ 100k × 20 = 21.48 s مقابل 2.34 s قبل الإصلاح |
| Wave | vectorize: `pd.factorize(series, use_na_sentinel=...)`، ثم `np.bincount`، ثم `np.argsort(-counts, kind="stable")` على ترتيب الظهور. عداد exact_tally للأعداد الصحيحة الضخمة كما هو |
| Tests | الاختبارات الحالية دون تعديل؛ اختبار حراسة أداء جديد (profile لـ100k × 20 تحت حد متسامح مُعلَن، مثل 10 s على CI)؛ fixtures لا تتغير |
| Acceptance | `test_counting` كله يمر؛ Golden دون تغيير؛ 100k × 20 ≤ 1.5 × زمن `fd4cdd2` على الجهاز نفسه؛ CI 10/10 |
| Stop | أي تغيير في fixture، أو في ترتيب مُعلَن، يوقف الموجة |
| Complexity | **S** |

---

## G1 — Ingestion (بعد G1-W10: 84.62%، 22 من 26؛ الإجمالي 114/232 = 49.14%)

**Objective:** إدخال عام وآمن للجداول، مع كشف صريح لبنية الملف، ودون أي قراءة صامتة خاطئة.

**Proven:** CSV بفاصلة وUTF-8 عبر CLI؛ DataFrame في الذاكرة؛ رفض الأعمدة المكررة؛ عدد الصفوف والأعمدة والذاكرة؛ رسالة واضحة للصيغة غير المدعومة.

**Gaps:**

- ~~**P0-2:** فاصل غير `,` يُقرأ خطأً دون تحذير.~~ **مغلق في G1-W1.**
- **P1:** XLSX وParquet وJSON/JSONL واستنتاج التواريخ وحدود الموارد وchunking مُنجزة في W1–W9. الترميزات الصريحة مُنجزة. اكتشاف الترميز التلقائي غير مخطط (G1-17 يبقى `PARTIAL`).
- **P2:** PostgreSQL ما زال مفتوحًا. XLS (G1-05) = `SUPPORTED_AND_TESTED` في G1-W10. Feather وSQLite وExcel sheets (G1-24) مُنجزة.
- **P3:** XML وYAML.
- المستندات: `OUT_OF_SCOPE`.

**Waves:**

| Wave | المحتوى | Depends | Complexity |
|---|---|---|---|
| G1-W1 ✅ **منجزة** (`docs/evidence/G1_W1_INGESTION_FOUNDATION_REPORT.md`) | حزمة `aidatasetkit.ingestion` (طبقة فوق `core`): `load_table(path \| frame \| records, *, options) -> LoadedTable(frame, metadata)`. metadata فيها الصيغة، والترميز، والفاصل، والرأس، والصفوف والأعمدة، والذاكرة، والتحذيرات. CSV مع كشف الفاصل (رفض صريح عند الغموض)، وترميز صريح، وTSV، وrecords (list of dicts). خطأ منظم لكل من الصيغة غير المدعومة والمدخل المشوه والمدخل الفارغ. CLI يستخدم الطبقة الجديدة | G0.1 | M |
| G1-W2 ✅ **منجزة** (`docs/evidence/G1_W2_RESOURCE_GOVERNANCE_REPORT.md`) | حدود موارد مُعلَنة (bytes، rows، columns) وخطأ `ResourceLimitError`. استنتاج التواريخ من النص لم يُنفَّذ | W1 | M |
| G1-W3 ✅ **منجزة** (`docs/evidence/G1_W3_FORMAT_READERS_REPORT.md`) | Parquet وFeather (pyarrow كـextra اختياري)؛ JSON وJSONL | W1 | M |
| G1-W4 (PASS؛ CI الفرع وCI على main 10/10، انظر `docs/evidence/G1_W4_XLSX_READER_REPORT.md`) | XLSX (openpyxl كـextra) مع sheets واختيار صريح للـsheet؛ رفض ملفات الماكرو | W1 | M |
| G1-W5 (PASS؛ CI الفرع وCI على main 10/10، انظر `docs/evidence/G1_W5_CHUNKED_PROFILING_REPORT.md`) | chunked profiling للملفات الكبيرة أو sampling مُعلَن، مسجّل في الـartifact | W2 | L |
| G1-W6 (PASS؛ CI الفرع وCI على main 10/10، انظر `docs/evidence/G1_W6_SQLITE_READER_REPORT.md`) | SQLite read-only عبر `sqlite3` من stdlib؛ جدول عادي واحد، بلا SQL من المتصل؛ بلا views أو virtual أو shadow | W1 | S |
| G1-W7 (PASS؛ CI الفرع وCI على main 10/10، انظر `docs/evidence/G1_W7_EXCEL_SHEET_EVIDENCE_REPORT.md`) | إغلاق دليل اختيار ورقة `.xlsx`: اسم مطابق حرفيًا أو الورقة الوحيدة المؤهلة، `source_selector` من النوع `sheet`، والاسم داخل بصمة الإعداد. الأوراق المخفية تبقى مؤهلة. أوراق المخططات لا تُحسب. `max_field_length` على الورقة المختارة فقط. G1-24 = `SUPPORTED_AND_TESTED`. التقدم G1 19/26 = 73.08% والإجمالي 111/232 = 47.84% | W4, W6 | S |
| G1-W8 (PASS؛ CI الفرع وCI على main 10/10، انظر `docs/evidence/G1_W8_DATE_TEXT_INFERENCE_REPORT.md`) | تعرّف ISO الصارم من النص كدليل فقط: `YYYY-MM-DD` و`YYYY-MM-DDTHH:MM:SS` مع كسور ثانية اختيارية و`Z` أو إزاحة `±HH:MM`. عتبة 8 قيم غير فارغة، ومطابقة 100% لكامل العمود، بلا عيّنة. لا تحويل، ولا تغيّر في `detected_kind` أو الحكم أو بصمة البيانات أو بصمة الإعداد. البصمة الدلالية تتغير بالدليل المكتوب. المخطط `1.4`. الوضع المُقطَّع لا يمسح التواريخ. G1-22 = `SUPPORTED_AND_TESTED`. التقدم G1 20/26 = 76.92% والإجمالي 112/232 = 48.28% | W1 | M |
| G1-W9 (PASS؛ CI الفرع وCI على main 10/10، انظر `docs/evidence/G1_W9_RECORD_ITERABLES_REPORT.md`) | `load_table` يستهلك iterable متزامنًا من mappings مرة واحدة، بحد `max_records + 1`، وينسخه نسخًا سطحيًا إلى DataFrame واحد بنوع `records`. المولّد يُغلق. بلا async، وبلا dict أو set أو range كمصدر. الواجهة تبقى DataFrame فقط. G1-13 = `SUPPORTED_AND_TESTED`. التقدم G1 21/26 = 80.77% والإجمالي 113/232 = 48.71% | W1 | M |
| G1-W10 (PASS؛ CI الفرع وCI على main 10/10، انظر `docs/evidence/G1_W10_XLS_READER_REPORT.md`) | قراءة `.xls` محلية كورقة واحدة عبر xlrd على extra `excel`. `.xlsx` يبقى على openpyxl. اختيار الورقة والدليل وحدود الورقة المختارة تتبع عقد `.xlsx`. الصيغ: النتيجة المخزنة فقط، بلا تقييم. خلية الخطأ تُرفض. الماكرو يُتجاهل بلا فحص أمني وبلا حكم سلامة. القراءة محدودة بحجم الملف وليست تدفقًا. G1-05 = `SUPPORTED_AND_TESTED`. التقدم G1 22/26 = 84.62% والإجمالي 114/232 = 49.14% | W4, W7 | M |

**Tests:**

- fixtures صغيرة مُولَّدة داخل الاختبار: فواصل `,` و`;` وtab و`|`، ترميزات utf-8 وutf-8-sig وlatin-1 وcp1256، ملف فارغ، رأس فقط، أسطر مشوهة، صيغ خاطئة الامتداد.
- لكل صيغة: قراءة، ثم profile، ثم مقارنة مع DataFrame مرجعي.
- اختبارات حدود الموارد.
- CI على المنصتين، مع extras وبدونها.

**Acceptance:**

- كل مدخل غامض إما يُقرأ صحيحًا أو يُرفض بخطأ منظم؛ **لا قراءة صامتة خاطئة**. الـprobe يُحوَّل إلى اختبار.
- كل صيغة مُعلنة لها اختبار قراءة ذهابًا وإيابًا.
- كل رفض يحمل صنف خطأ من `AIDatasetKitError`.
- metadata الإدخال تظهر في `audit.json`.

**Stop:** أي صيغة تحتاج اعتمادًا إلزاميًا جديدًا في النواة تتوقف لقرار المالك (تبقى extra).

---

## G2 — Profiling & Quality (72.73%: 16 من 22)

**Proven:** القيم المفقودة، التكرار، التفرد، الإحصاءات الوصفية، القيم اللانهائية، القيم الثابتة، القيم الشاذة، VIF، الـfindings وأدلتها، الفحوص المرتبطة بالهدف، ووصف أعمدة datetime الأصلية (المدى والتباعد والفجوات عند cadence صريح).

**Gaps:**

- **P2:** الأصفار والقيم السالبة، أطوال النص، السلاسل الفارغة، شكل التوزيع في الـprofile، قيم خارج قاعدة مجال، عقد موحد للصفوف المتأثرة.

**Waves:**

- **G2-W1 (PASS؛ CI الفرع وCI على main 10/10، انظر `docs/evidence/G2_W1_DATETIME_PROFILING_REPORT.md`):** `DatetimeSummary` وتحليل تباعد زمني محدود، مع فجوات منفصلة عند cadence ثابت وصريح فقط. G2-16 = `SUPPORTED_AND_TESTED`. التقدم G2 16/22 = 72.73% والإجمالي 115/232 = 49.57%.
- **G2-W2 (S):** `TextSummary` (الطول، السلاسل الفارغة) وفحص السلاسل الفارغة.
- **G2-W3 (S):** عدّ الأصفار والقيم السالبة، وskew وkurtosis في `NumericSummary`، مع migration للـfingerprint.

**Acceptance:** لكل حقل جديد: اختبار، وmigration مسجّل في السلسلة، وfixture لكل pandas major.

**Stop:** أي finding جديد يغيّر verdict الـGolden يتوقف لمراجعة.

---

## G3 — Cleaning & Transformation (11.76%: 2 من 17)

**Objective:** عمليات جدولية عامة **منفصلة** عن خط أنابيب النموذج، تعيد جدولًا جديدًا مع سجل عمليات.

**Gaps (P1):** filter، group-by، aggregate، join، derived columns، de-duplication، type conversion، date normalisation. **(P2):** rename، reshape، normalisation للنصوص والفئات. **(P3):** sort.

**Waves:**

- **G3-W1 (L):** `aidatasetkit.transform` مع `Operation` بدون حالة ومسجَّلة. كل عملية تنتج `(frame, OperationRecord)`، والمصدر لا يتغير. تبدأ بـ filter وselect وrename وcast وdedupe.
- **G3-W2 (M):** group-by وaggregate، مع سياسة NaN معلنة.
- **G3-W3 (M):** derived columns بتعبيرات آمنة: دوال مُسجَّلة، **لا `eval`**.
- **G3-W4 (M):** date normalisation وreshape.

**Tests:** الثبات (المصدر لا يتغير)، سجل العمليات قابل للتسلسل ومُفَهرس في الـprovenance، الحالات الحدية (فارغ، NaN، أنواع مختلطة).

**Stop:** لا تُعاد كتابة preprocessing؛ G3 لا يغيّر مسار النموذج.

---

## G4 — EDA & Statistics (69.23%: 9 من 13)

**Gaps (P2):** الارتباط الفئوي (contingency، chi-square، Cramér's V)؛ اختبارات المقارنة (t، Mann-Whitney) مع الافتراضات مُعلنة؛ ملخص متعدد المتغيرات؛ مخرَج مقروء لـEDA.

**Waves:**

- **G4-W1 (M):** `association` في `statistics`.
- **G4-W2 (M):** `compare_groups` مع القيود.
- **G4-W3 (S):** قسم statistics في التقرير.

**Acceptance:** مطابقة scipy المرجعية؛ رفض الحالات المنحلة بـ`DomainError`؛ مخرجات deterministic.

---

## G5 — Trends & Comparisons (0%: 0 من 15)

**Depends:** G1-W2 (التواريخ)، G3-W2 (التجميع).

**Waves:**

- **G5-W1 (M):** time aggregation، التغير المطلق والنسبي مع سياسة القسمة على صفر والفترات المفقودة.
- **G5-W2 (M):** rolling metrics والمتوسطات المتحركة.
- **G5-W3 (M):** مقارنات dataset A مقابل B، وsegment مقابل segment، وقبل مقابل بعد، والفعلي مقابل المستهدف.
- **G5-W4 (L):** trend detection، وanomaly candidates زمنية، ومؤشرات موسمية. كلها «candidates» لا «حقائق».

**Stop:** forecasting خارج G5 إلا بتفويض منفصل.

---

## G6 — Segmentation & Scoring primitives (16.67%: 2 من 12)

**Depends:** G3-W2.

**Waves:**

- **G6-W1 (M):** segmentation بالأعمدة، والتقسيم الرقمي بسياسة معلنة، وsegmentation بالقواعد (قواعد يمررها المستدعي).
- **G6-W2 (M):** percentile ranks، وscaling كـprimitive، وweighted وcomposite metrics بأوزان يمررها المستدعي.
- **G6-W3 (S):** profile لكل segment ومقارنة بين segments.

**Stop:** أي تسمية أعمال (مثل «فرصة جيدة») أو أوزان مجال خارج المكتبة.

---

## G7 — Multi-dataset & Schema (46.15%: 6 من 13)

**Waves:**

- **G7-W1 (PASS؛ CI الفرع على `2c39c7e` وCI على main `4d24109` 10/10 — انظر `docs/evidence/G7_W1_SCHEMA_CONTRACT_REPORT.md`):** `SchemaContract` (أعمدة مطلوبة واختيارية، أنواع، مفاتيح) مع تقرير انتهاكات منظم بمسارات الحقول. **إضافات باعتماد صاحب المستودع:** قوائم `allowed_values` المغلقة للفئات، والإلزام المشروط، وسياسة الأعمدة الزائدة `allow`/`report`/`refuse`. المخطط `1.6`. التقدم G7 6/13 = 46.15% والإجمالي 121/232 = 52.16%.
- **G7-W2 (M):** joins مع تحقق 1:1 و1:N وتقرير المفاتيح المفقودة.
- **G7-W3 (M):** تجميع ومقارنة عبر datasets.

---

## G8 — Visualization & Reporting (65.22%: 15 من 23)

**Gaps:**

- **P1:** line وtime series.
- **P2:** تصدير الرسوم إلى ملف، رسوم داخل التقرير، Markdown، CSV exports.
- **P3:** Excel وPDF.

**Waves:**

- **G8-W1 (M):** line وtime series (بعد G2-W1).
- **G8-W2 (S):** `render_to_file(png/svg)`، ونشر الرسوم ضمن الـrun الذري.
- **G8-W3 (M):** تقرير Markdown، وتصدير CSV للجداول. CSV يحتاج **تحييد الصيغ** (`=`، `+`، `-`، `@`).

---

## G9 — AI-ready context (66.67%: 8 من 12)

**Waves:**

- **G9-W1 (M):** أقسام statistics وvisualizations في الـartifact، مع migration.
- **G9-W2 (S):** JSON Schema منشور واختبار تحقق عليه.
- **G9-W3:** trends وsegments وcomparisons، بعد G5 وG6.

**Acceptance:** الحجم محدود ومُختبَر؛ determinism؛ لا قيم خام افتراضيًا.

---

## G10 — Provenance / Security / Privacy / Errors (57.14%: 16 من 28)

**Waves:**

- **G10-W1 (S):** أخطاء منظمة للصيغة غير المدعومة والمدخل المشوه وحدود الموارد (تتقاطع مع G1).
- **G10-W2 (S):** اختبارات حراسة: لا استيراد شبكي أو LLM أو telemetry، ولا pickle أو eval (فحص AST في الاختبارات)، ولا قيم في السجلات.
- **G10-W3 (M):** سجل تشغيل موحد (operation، parameters، result) عبر G3 وG5.

---

## G11 — Performance & Certification (23.81%: 5 من 21)

**Waves:**

- **G11-W1 (M):** benchmarks حتمية (بيانات مُولَّدة بـseed، أحجام 10k و100k و1M)، تُسجَّل مع الـSHA. حراسة تراجع في CI بحدود متسامحة.
- **G11-W2 (S):** macOS وPython 3.13 في المصفوفة.
- **G11-W3 (S):** `-W error` ثم lint ثم type check، تدريجيًا.

**Stop:** لا تشديد لحدود الأداء بحيث يصبح CI متذبذبًا.

---

## G12 — Masari consumer certification (14.29%: 2 من 14)

**Depends:** G1 وG3 وG5 وG6 وG7 وG8 وG9.

**Wave:** مجموعة سيناريوهات تكامل عامة بلا منطق Masari. جداول مُولَّدة تمثل «فرص»، «إيرادات»، «محتوى»، وكل سيناريو يستدعي API عامًا فقط.

**Acceptance:** الأسئلة الخمسة عشر في `docs/MASARI_INTEGRATION.md` تنتقل إلى `SUPPORTED_AND_TESTED` أو `NOT_APPLICABLE`، مع اختبار لكل منها.

---

## ترتيب مقترح

```text
G0.1 → G1-W1 → G1-W2 → G10-W1 → G2-W1 → G3-W1 → G3-W2 → G5-W1 → G6-W1 → G7-W1 → G8-W1 → G9-W1 → G11-W1 → (the rest) → G12
```

الترتيب يتبع الاعتماديات المذكورة في كل بوابة. كل خطوة تحتاج تفويضًا منفصلًا.

---

## Requests after 0.1.0a1 (registered, not scheduled)

| ID | Date | Source | Request | Status |
|----|------|--------|---------|--------|
| REQ-TEXT-001 | 2026-12-05 | a downstream consumer (feedback item D5) | Text dataset checks: (1) duplicate detection after Arabic-aware normalisation (diacritics, tatweel, alef/yaa/taa-marbuta variants, whitespace and punctuation); (2) train/test cross-split leakage of identical or near-identical texts; (3) PII detection in free text (emails, phone numbers, national IDs), reported as counts and digests, never raw. | REGISTERED — not built, not scheduled; needs an owner decision on scope and a design (normalisation must be documented and reversible in evidence; PII patterns must not become a compliance claim, see `docs/privacy.md`). |
| REQ-DEPS-001 | 2026-12-05 | a downstream consumer (assessment item ADK-14) | Make scipy and scikit-learn optional (core-only install for audit/profiling users). | REGISTERED — not built; cost assessed in D-087 (lazy imports at ~30 sites, extras split, two CI cells, re-certification of ML/statistics capabilities); needs an owner decision on packaging. |
