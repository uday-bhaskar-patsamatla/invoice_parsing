# Document field verification baseline

This dissertation asks when a second visual inspection improves an extracted field. A model can read both amounts on an invoice and still put the balance due in the invoice total field. The experiment compares accepting the first answer, reading the region around the requested label, asking a stronger reader to inspect the full page, and sending the field for review. Accuracy, coverage, and processing cost must be considered together.

The current baseline starts with single-page printed English receipts and invoices. The initial fields are company, date, and total for SROIE receipts, and `gross_amount`, `contract_num`, and `advertiser` for independently screened VRDU Ad-buy invoices. Registration forms are the held-out document family. The field definitions also support a generic invoice schema for local documents. The baseline verifies whether an extracted value is supported by the page and associated with the requested field.

The implementation follows the [design and first experiment brief](docs/Field_Verification_Research_Start.docx), the [submitted abstract](docs/Document_Field_Verification_Humanized%20%281%29%20%281%29.docx), and the [research proposal](docs/Topic_3_Document_Verification_Research_Proposal%20%281%29.docx).

## Run the baseline

The [benchmark run report](BENCHMARK_RESULTS.md) records the locked SROIE and VRDU cohorts, results, and audit files.

Use Python 3.11 or later and install the dependencies. The planned experiment backend is Tesseract 5 with English language data. `--ocr auto` prefers Tesseract and uses Apple Vision on macOS when Tesseract is unavailable. Specify the engine explicitly when collecting comparable results.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m docintel run --image /path/to/invoice.pdf --schema invoice \
  --out .runs/invoice.jsonl
```

The JSONL record includes OCR words, candidate values and their labels, page number, bounding boxes, review reasons, and timing. Boxes are `[left, top, right, bottom]` in pixels on the rasterized or orientation-corrected image, with the origin at top left. Other schemas are `receipt`, `vrdu_ad_buy`, and `registration`. The `.meta.json` file records the backend, run settings, and prediction checksum.

## Reproduce the label-swap smoke test

```bash
python -m docintel demo --out .runs/demo
python -m docintel run --requests .runs/demo/requests.jsonl \
  --out .runs/demo/predictions.jsonl
python -m docintel score --predictions .runs/demo/predictions.jsonl \
  --gold .runs/demo/gold.jsonl --out .runs/demo/metrics.json \
  --audit .runs/demo/audit.jsonl --compare ocr_rules first_amount
```

Each of 12 generated pairs holds the values in place and swaps `Current invoice total` and `Balance due`. On the local Apple Vision run, the first-amount diagnostic accepted 24 of 24 fields and returned 12 wrong values. OCR plus label and row rules also accepted 24 of 24 and returned zero wrong values. This constructed fixture verifies the scoring and label-association path. macOS Vision may require running from a regular terminal when the host sandbox restricts image services.

A separate smoke run used five official VRDU Ad-buy training PDFs screened as single-page invoices. OCR plus rules accepted eight of 15 fields, with one wrong accepted field and seven referrals. All five gross amounts were correct. All five contract or order identifiers required review. The smoke cohort and aggregate metrics are in `.runs/vrdu-smoke`. This small development sample checks the real-data path and shows where field coverage needs work. [Official VRDU release](https://github.com/google-research-datasets/vrdu).

## Stage the development datasets

Download and extract the official Task 3 training images and entity files from [SROIE](https://rrc-red.cvc.uab.es/?ch=13&com=tasks). Use the official [VRDU release and splits](https://github.com/google-research-datasets/vrdu) for Ad-buy and Registration. Review VRDU Ad-buy source PDFs independently of their annotations and record the filenames of eligible invoices in `invoice-ids.txt`. The Ad-buy parent collection also includes documents such as orders, so this list defines the invoice cohort. Staging validates field keys against the release metadata. [Ad-buy field metadata](https://raw.githubusercontent.com/google-research-datasets/vrdu/main/ad-buy-form/main/meta.json), [Registration field metadata](https://raw.githubusercontent.com/google-research-datasets/vrdu/main/registration-form/main/meta.json).

```bash
python -m docintel stage-sroie --root data/sroie/train \
  --release YOUR_SROIE_RELEASE --part train --limit 25 --out .runs/sroie-pilot
python -m docintel stage-vrdu --root data/vrdu/ad-buy-form --schema vrdu_ad_buy \
  --split-file /path/to/official-split.json --invoice-ids /path/to/invoice-ids.txt \
  --release YOUR_VRDU_COMMIT --part train --limit 25 --out .runs/ad-buy-pilot
python -m docintel validate-splits .runs/sroie-pilot/requests.jsonl .runs/ad-buy-pilot/requests.jsonl
```

Staging produces `requests.jsonl` for inference, `gold.jsonl` for scoring, and `lock.json` with checksums and exclusions. `--limit` samples deterministically after eligibility checks, up to the number available. Check `eligible` in the lock file before treating the pilot as a 25-plus-25 cohort. Add shared `group` IDs for known near duplicates before locking the split manifests. The validator detects document IDs, exact file duplicates, and declared groups across partitions. Reserve the official test partitions and keep form labels out of training and threshold selection.

For user-supplied labelled images, the same format works. The `image` path is relative to the requests file. `fields` can select a subset of a schema. A missing reference defaults to `unannotated`. Use `absent` only for an independently confirmed absent field. `illegible` and `ambiguous` are also valid reference statuses.

```json
{"id":"example-1","image":"pages/invoice.png","schema":"invoice","fields":["invoice_total"],"source":"local-invoices","split":"train","group":"example-1"}
```

```json
{"id":"example-1","fields":{"invoice_total":{"status":"value","value":"USD 9,971.00"}}}
```

## Run the frozen readers

Install `requirements-vlm.txt` with a PyTorch build for the experiment hardware. Run on a CUDA machine with locally cached model snapshots. Record immutable checkpoint SHAs and use the same snapshots, prompts, and generation settings throughout the pilot. The adapter uses the [Transformers Qwen3-VL interface](https://huggingface.co/docs/transformers/model_doc/qwen3_vl). Model cards are available for the [4B reader](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and the [8B reader](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).

```bash
python -m pip install -r requirements-vlm.txt
python -m docintel run --image /path/to/non-study-page.png --schema invoice \
  --mode vlm --small-revision YOUR_40_CHARACTER_4B_SHA --out .runs/qwen-smoke.jsonl
python -m docintel run --requests .runs/ad-buy-pilot/requests.jsonl \
  --mode paired --ocr tesseract --control \
  --small-revision YOUR_40_CHARACTER_4B_SHA --strong-revision YOUR_40_CHARACTER_8B_SHA \
  --out .runs/ad-buy-pilot/predictions.jsonl
python -m docintel score --predictions .runs/ad-buy-pilot/predictions.jsonl \
  --gold .runs/ad-buy-pilot/gold.jsonl --out .runs/ad-buy-pilot/metrics.json \
  --audit .runs/ad-buy-pilot/audit.jsonl --compare crop strong_field
```

Use `--small-model` and `--strong-model` with local snapshot directories if needed. `vlm` performs one shared 4B call per page. `strong` performs one shared 8B call per page. `paired` collects the first pass, the OCR baseline, a target-label crop read by the 4B model, a single-field full-page read by the 8B model, and one 8B call answering all requested fields. `--control` adds the single-field 4B full-page read. The two checkpoints run in separate passes to limit GPU memory use. Both rereads receive the same field definition and their image. The raw model output, parse failures, token confidence when alignable, device time, and peak allocated CUDA memory are recorded. A crop may yield a value or a referral. Only the full page reader can propose absence.

## Read the research outputs

| Output | Contents |
| --- | --- |
| `predictions.jsonl` | Blind outputs, OCR evidence, candidate scores, and measured operation costs by document |
| `metrics.json` | Coverage, accepted error on labelled fields, error bounds for unknown references, complete-document accuracy, field counts, review volume, latency and cost by method and source |
| `audit.jsonl` | Per-field predictions, references, and paired-action outcomes including corrections, harmful revisions, reviews and unavailable crops |

The scorer uses field-specific money, date, identifier, and name normalization. Current defaults use day-first dates and MYR for SROIE, and month-first dates and USD for the invoice and VRDU schemas. Confirm locale and currency defaults against the development sample before locking them. The audit can flag an initial answer near a rival label or a value with no matching OCR span. Final error taxonomy labels require inspecting the page.

Optional paired intervals resample whole document groups within each source. The scorer charges shared page calls once per document and reports raw time by device plus weighted seconds per page using the brief’s default CPU weight of 0.05. Model loading and the collector’s second-pass file reload are logged as run overhead. Use held-out comparisons only after selecting thresholds on development data. The brief proposes 80% coverage per financial domain and a compute limit of 1.30 times the plain reader. The current code collects and scores the alternatives. A trained selector and matched-budget policy results depend on the paired development pilot.
