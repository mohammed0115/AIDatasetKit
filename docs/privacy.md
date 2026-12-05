# Privacy

An audit artifact is meant to be shared — committed to a repository, attached to
a CI run, sent to a colleague. So the default is that it does not contain your
data.

## What is never in an artifact by default

- Raw cell values.
- The most frequent value of a column. This is the one profiling field that holds
  real data — for an email column it is somebody's address, for a free-text
  column a sentence out of your dataset — and it is replaced by a SHA-256 digest.
- Values quoted inside a quality finding. `constant_column` and
  `near_constant_column` name the value that dominates a column, and
  `possible_numeric_stored_as_text` lists example cells that failed to parse.
  Evidence removes them from both the `details` and the message text; a digest in
  one and the address in the other would be no protection at all. This is not a
  list of known offenders: **any** text in a finding's details is hashed unless
  its key is a name this library defines, so a check added later is private
  without anyone remembering to update anything.

## What *is* in an artifact

Be clear-eyed about this. An artifact still reveals:

- **Column names.** `patient_hiv_status` is disclosive even with no values.
- **Row and column counts**, missing counts, distinct counts, ratios.
- **Data types** and detected kinds.
- **Numeric summary statistics** — min, max, mean, quartiles. A minimum and a
  maximum are real values from your data.
- **Target class labels** — `churn`, `stay`. Needed to interpret the audit at
  all.
- **One-hot output names**, which contain the *categories* of encoded columns:
  `City_Riyadh`, `City_Jeddah`.
- **Anything you supplied as configuration.** An ordinal order
  (`["remission", "stage_1", "stage_4"]`) and an explicit mapping
  (`{"M": 1, "F": 0}`) are recorded verbatim under `config.settings.preprocessing`.
- **Quality thresholds** you configured, recorded under `config.settings.thresholds`.

Two of those deserve a note.

**One-hot output names.** Feature lineage exists to tell you what a column became,
and for a one-hot encoding those names *are* the categories. The exposure is
bounded: only low-cardinality columns are encoded by default, because a column
above the cardinality threshold is held back for review rather than encoded. If
your low-cardinality categories are themselves sensitive, do not share the
artifact.

**Configuration you supplied.** Ordinal orders and explicit mappings are *your*
values, not values the tool discovered in the data, which is why they are not
redacted: an audit that hid them could not show that the order you supplied was
the order that was applied, and the config fingerprint could not tell two
different orderings apart. But they are still category names. If you wrote
`ordinal_orders={"stage": ["remission", "stage_4_metastatic"]}`, those strings are
in the artifact. `--include-values` does not control this and never did.

## Opting in to raw values

```bash
aidatasetkit audit train.csv --target Churn --include-values
```

This turns redaction **off everywhere**, not only for one field: the most
frequent value of each column *and* every value quoted inside a quality finding
are written in plain text. It is occasionally what you want when auditing your
own non-sensitive data and it is never a safe default. The choice is recorded in the artifact's config
section and changes the config fingerprint, so an artifact always says which mode
produced it.

### Numeric most frequent values only (D-072)

```bash
aidatasetkit audit train.csv --reveal-numeric-dominant
```

A narrower opt-in, with redaction still on: a column's most frequent value is
written in plain text **when it is a finite number** (not a boolean, not
text), in the column evidence and in the `constant_column` and
`near_constant_column` findings. Text, booleans and every other value quoted in
a finding stay digests. Python: `AuditBuilder(reveal_numeric_dominant_values=True)`.
It is recorded as `reveal_numeric_dominant_values: true` in the config section
and changes the config fingerprint; with `--include-values` it changes
nothing.

It stays off by default because a number can be as identifying as a name: the
most frequent salary in a payroll extract is somebody's salary. For a numeric
column that is nearly constant the digest protects less than it seems, since
the median and quartiles (published as numeric summary statistics) usually
equal the dominant value; the default keeps one rule for every column rather
than a type-dependent exception.

## Hashes are identifiers, not encryption

The digests in an artifact exist so two runs can be compared: *has the most
common value changed since last week?* They are **not** a privacy mechanism in
the cryptographic sense. A SHA-256 of a value from a small or guessable domain
can be reversed by trying candidates — a digest of a boolean, a country code, or
a category from a known list offers no protection at all.

Treat a digest as an identifier for a value, not as a way of hiding one.

## AI analytical contexts

`build_analytical_context`, `build_multi_dataset_context` and `result_payload`
build a document meant for an AI agent. With `redact_values=True` (the default)
two controls apply. The first is the boundary; the second is only a safety net.

**1. Result tables are default-deny.** `result_payload` exports a result-table
cell in clear only when its column is:

- a numeric (or boolean) **measure** whose name is not personal or
  identifier-like, and whose values do not look like codes — every value with
  eight or more digits (phone numbers, national IDs), or ten or more distinct
  integers of one width (customer codes);
- a **period** or **structural** column the producer declares (the period of a
  temporal result; the metric, statistic and status columns of a segment
  comparison);
- named by you in `allow_columns`, or declared `"measure"` / `"period"` in
  `column_roles`.

Group labels the producer declares (`group_by` columns, compared segments,
frequency categories) and columns you declare `"label"` follow `label_policy`:
`"digest"` (default), `"redact"` or `"clear"`. Everything else — text, dates,
nested values, identifier-like numbers — becomes `"[redacted]"`. Text is never
exported by inference. The same hidden values are replaced wherever the producer
repeats them in its own evidence (per-group rows, segment parameters, keyed
denominators), including when you pass a producer result to
`build_analytical_context` directly.

Every decision is recorded in the payload under `result_privacy`: the treatment
of each column, the columns you allowed, the redacted and digested columns and
cell counts. Redaction is disclosed, never silent.

**2. Best-effort redaction of every payload (defence in depth).** Keys are
normalised (Unicode NFKC, invisible and bidi characters removed, camelCase and
kebab-case split, case folded, Arabic letters folded and the article ال
stripped) and matched on tokens in English and Arabic. Under a personal key
(e-mail, phone, national ID, passport, IBAN, address, birth date, a person's
name, credentials) every value of any type is redacted, inside tuples and
nested lists too. Under a value key (`values`, `*_value`) text is redacted and
numbers survive. Anywhere, text containing an e-mail address or shaped like a
phone/ID digit run is redacted, as is a mapping key shaped like one. The section
`limitations` list what was redacted and where; `provenance.redaction_policy`
names both policies.

**What this does not do.** No PII detector is complete, and this one does not
claim to be:

- A mapping you build yourself is protected only by the second control. A free
  text field under a neutral key, or an identifier number under a neutral name,
  passes through. Put result tables through `result_payload`.
- **Column names are exported** (`result_columns`, row keys, redaction notes).
  A column name can itself be disclosive.
- A **digest is not encryption**: labels from a small or guessable domain can be
  recovered by trying candidates (see below).
- There is **no minimum group size**. A sum per customer is one customer's
  record in aggregate form, even with a digested label.
- Numeric measures are real values. A maximum is a real observation.
- Name matching fails closed for numbers too: a measure called
  `phone_calls` or `automobile_sales` is redacted until you declare it with
  `column_roles` or `allow_columns`.
- `redact_values=False` turns every control off.

**Dataset text is data, not instructions.** Wrap the context as data when you
hand it to a model; JSON structure alone does not prevent prompt injection.

## Dashboards

A dashboard export copies the declared columns of computed results. Values of a
group or category column are data: a series per e-mail address exports every
address. By default (`label_policy="digest"`) the series of a grouped temporal or
financial panel, the categories and groups of a frequency panel, and any other
non-numeric column that is not the producer's period or metric name are exported
as `sha256:` digests. `label_policy="clear"` exports them verbatim and is your
decision. Each panel records its policy and label columns under `privacy`.
Dashboard titles, notes you supply and column names are exported as given; there
is no minimum-group-size suppression.

## Your responsibility

AIDatasetKit writes files to the directory you choose. What happens to them
afterwards is outside its control. Before publishing an artifact:

- Read it. It is JSON with sorted keys and it is meant to be read.
- Check the column names against your disclosure rules.
- Check the numeric summaries — a minimum and a maximum are real observations.
- If you used `--include-values`, assume it contains data.

## No compliance claims

This project makes no claim of compliance with GDPR, HIPAA, SOC 2, or any other
framework, and holds no certification. It produces evidence that may be useful
in such a conversation. It does not conclude one.
