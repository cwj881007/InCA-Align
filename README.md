# Prioritizing source-control imaging in persistent septic shock using in-context-adapted contrastive image–text alignment

**InCA-Align** pairs a portal-venous CT volume with the radiology report available at scoring time. The endpoint is whether a documented source-control procedure begins within 24 hours of CT acquisition.

The project supports two research workflows. An adjudicated examination table is sufficient for retrospective analysis of recorded scores. Training the image and text encoders requires linked volumes and reports.

## One examination, two time windows

| At acquisition and scoring | During follow-up |
| --- | --- |
| Confirm adult ICU eligibility, persistent septic shock, at least six hours of continuous vasopressor use and a nontrauma contrast-enhanced abdominopelvic CT. | Record percutaneous or endoscopic drainage, exploration with source control or re-laparotomy. Two reviewers assess the endpoint and a third resolves disagreement. |
| Use only text already linked to the scan. Keep prospective examinations without a linked report in the coverage denominator. | Admit an examination to prospective context only after its outcome has been adjudicated. Exclude the query itself. |

### Where the examinations enter the study

| Period | Role | Patients | Eligible CTs | Scored CTs |
| --- | --- | ---: | ---: | ---: |
| 2019–2023 | Sites A and B · derivation | 3,248 | 4,345 | 4,345 |
| 2019–2023 | Sites A and B · internal evaluation | 812 | 1,101 | 1,101 |
| 2019–2023 | Site C · external evaluation | 1,145 | 1,515 | 1,515 |
| April–June 2025 | All sites · silent period | 1,022 | 1,374 | 1,360 |
| July–September 2025 | All sites · assisted period | 1,028 | 1,372 | 1,352 |

The table follows the manuscript's cohort counts. Site C reserved a further 64 examinations for context before external evaluation. Sites A and B split patients 80/20. The prospective comparison is observational.

## Working from the study directory

Use Python 3.12 or later. Run the commands below from `code/`. Install the dependencies and review the published cohort totals without opening any examination files.

```sh
python -m pip install -r requirements.txt
python -m source_control published-counts
```

The three centres' records are restricted. The manuscript describes access to the de-identified examination table by request to the corresponding author. Use only de-identified data. Keep authorised files under `records/` and encoder resources under `resources/`. The field names and storage formats below are project conventions.

## Start with an adjudicated table

```sh
python -m source_control inventory --derived records/analysis.csv
python -m source_control audit --derived records/analysis.csv --charts
```

Inventory accepts a table without scores. Analysis uses the internal cohort to select the highest cutoff reaching 90% sensitivity and applies the same cutoff to the other cohorts. Add `--require-study` to compare all included cohort totals and reject differences before analysis. Equal totals alone cannot establish record identity.

<details>
<summary>Examination table · fields, clocks and score panels</summary>

Supply one row per eligible examination in UTF-8 CSV, TSV or JSONL. Use dotted column names in delimited files and nested objects in JSONL. To use different CSV or TSV headers, pass `--columns records/columns.json`. Its keys are project field names and its values are the corresponding headers. Only mapped columns are imported.

| Field | Meaning |
| --- | --- |
| `key`, `person`, `deidentified` | Unique examination code, stable patient code and confirmation of prior de-identification |
| `site`, `partition` | Site A, B or C and one of `derivation`, `internal`, `bank`, `external`, `silent`, `assisted`. A supplied inner split uses `fit` and `validation` in place of `derivation`. |
| `taken`, `age` | CT acquisition in ISO 8601 with the site UTC offset and age in years |
| `scored`, `report_words` | Supply at least one. Zero words indicate an abstention. |
| `event`, `procedure_min` | Adjudicated Boolean outcome and optional procedure onset in minutes after CT |
| `scored_at`, `series_at`, `decision_at`, `procedure_at`, `final_report_at`, `ack_at` | Optional observed clocks with UTC offsets |
| `probabilities.paired` | Primary probability for every scored evaluation examination during analysis |

Boolean cells accept `true`, `false`, `1` and `0`. Leave unknown cells empty. Use `never` for a documented absence of acknowledgement in delimited files. JSONL uses Boolean values and an explicit null for an unacknowledged alert. Omit unknown fields.

Clinical fields under `clinical` include `sex` (F or M), `sofa`, `qsofa`, `lactate` (mmol/L), `norepinephrine` (µg/kg/min), `icu_days`, `deprivation` (1–5), `ventilation`, `aki`, `immunosuppression`, `surgery` and `malignancy`.

Under `audit`, supply `series_min`, `decision_min` and `final_report_min` relative to acquisition. `ack_min` measures time from alert. When only clocks are supplied, the project uses score time as the alert origin. Use `compute_ms` for processing time. Optional workflow fields include `clinician`, `changed`, `review`, `review_min`, `review_usd`, `compute_usd`, `integration_usd`, `duplicate`, `linkage_error`, `ignored`, `override` and `missing_feed`. Adjudicated review categories are `near_miss`, `explained` and `harm`.

Recorded comparators under `probabilities` include `ct`, `report`, `early`, `late`, `no_context`, `fine_tune`, `clinical` and `qsofa`. Context and component analyses use `k0`, `k4`, `k8`, `k16`, `k64`, `k128`, `other_site`, `text`, `image`, `permuted` and `unaligned`. The primary model supplies the 32-examination setting. Each comparison must cover the same scored rows within its cohort.

</details>

## Start with CT volumes and reports

Place the linked manifest in `records/exams.jsonl`. For the PubMedBERT revision listed in `NOTICE`, place `config.json`, `vocab.txt` and `pytorch_model.bin` in `resources/biomedbert/`.

```sh
python -m source_control inventory --read-volumes
python -m source_control fit masked
python -m source_control fit paired
python -m source_control audit --charts
```

<details>
<summary>Linked manifest · eligibility, imaging and adjudication</summary>

Use the same examination and patient codes, site, de-identification flag, acquisition time, age, clinical fields and retrospective assignments. Acquisition dates determine the prospective period.

- **Eligibility** uses `icu`, `sepsis3_shock`, `pressor_hours`, `contrast`, `trauma`, `phase` and `region`. Select `portal_venous` and `abdomen_pelvis`.
- **Imaging** uses a relative `volume` path to a numeric NPY array in z, y, x order, with Hounsfield units and `spacing_xyz` in millimetres.
- **Text** uses `report`, `linked` and `scored_at`. Prospective abstentions may omit unavailable image and text fields.
- **Follow-up** uses `followup_hours`, `procedures`, `reviews` and `released`. Each procedure carries `minutes` from CT and a `kind` of `percutaneous`, `endoscopic`, `exploration` or `relaparotomy`. Supply two Boolean votes and a third when they disagree. Record outcome availability in `released`.

By default, the source manifest must preserve the original outer assignments. If only the derivation assignment is available, the project reserves 10% of derivation patients for validation. This fraction is an engineering choice.

</details>

### How the modalities meet

The CT encoder pools 16-slice blocks at 1.5 × 1.5 × 3 mm spacing. PubMedBERT pools tokens into sentences and sentences into a report, with a 512-token budget. The encoders project each modality to 256 dimensions. Training combines symmetric contrastive loss at temperature 0.07 with half the binary classification loss.

The site context contains 32 labelled examinations. The model compares each query with two attention-weighted class prototypes at temperature 0.1. A logistic link fitted on derivation data maps the difference in cosine similarities to a probability.

`design/paired.yaml` separates the reported training settings from engineering choices such as the image field, masking fraction and stopping patience. `design/contrasts.yaml` defines the comparison grid and monitoring intervals. Use `fit panel` to train the full set of encoder variants. A separate target-site partition is required for gradient adaptation.

## Reading the analysis

| File | What to inspect |
| --- | --- |
| `runs/inventory.json` | Patient and examination counts, coverage and available input characteristics |
| `cohort_comparison.json` | Observed and published counts side by side for each study phase |
| `tables.json` | Cohort characteristics, discrimination, calibration, decision curves, context comparisons, workflow timing and subgroups |

Table analysis writes to `runs/derived/`. Linked data analysis writes to `runs/fitted/`, or to `runs/recorded/` when `audit --recorded records/scores.jsonl` joins a separate file of examination codes and probabilities. The `--charts` option adds figures. Scored examinations form the denominator for alert burden. Eligible examinations form the denominator for coverage. Missing onset times leave adjudicated outcomes intact and limit procedure-time comparisons.
