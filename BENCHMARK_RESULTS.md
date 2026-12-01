# Document field verification benchmark results

Run date 1 December 2026. The first experiment uses 25 SROIE training receipts and 25 VRDU Ad-buy training invoices. A separate run applies the same OCR rules and threshold to 27 held-out VRDU Registration forms. The reports use the dissertation’s field definitions and normalization. They are pilot results for these cohorts.

## OCR and label rules

| Cohort | Documents | Requested fields | Accepted correct | Accepted wrong | Referred | Coverage | Error among accepted labelled fields |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SROIE receipts, training | 25 | 75 | 23 | 30 | 22 | 70.7% | 56.6% |
| VRDU Ad-buy invoices, training | 25 | 75 | 30 | 2 | 43 | 42.7% | 6.3% |
| VRDU Registration Amendment forms, held-out test | 27 | 81 | 11 | 23 | 47 | 42.0% | 67.6% |

Coverage is accepted fields divided by requested fields. Accepted error is wrong accepted fields divided by accepted fields with a usable reference. The OCR method accepted zero unknown references in these cohorts.

- **Receipts.** The company header rule accepted all 25 company names, with 22 errors. It accepted 16 dates, all correct. It accepted 12 totals, of which 4 were correct. [Metrics](.runs/benchmarks/sroie/ocr-metrics.json) · [Field audit](.runs/benchmarks/sroie/ocr-audit.jsonl)
- **Ad-buy invoices.** The rules accepted 18 gross amounts, 17 of them correct, and all 10 accepted advertiser names were correct. Contract or order identifiers had 21 referrals and 1 accepted error. Two of the 75 requested fields had no usable reference. [Metrics](.runs/benchmarks/ad-buy/ocr-metrics.json) · [Field audit](.runs/benchmarks/ad-buy/ocr-audit.jsonl)
- **Registration forms.** The OCR rules accepted 11 registration numbers, all correct, and 23 registrant names, all wrong under the scorer. The selected Amendment subset had no usable `file_date` references. All 27 date fields went to review. The forms scored here represent one held-out template and the single-page restriction. [Metrics](.runs/benchmarks/registration/ocr-metrics.json) · [Field audit](.runs/benchmarks/registration/ocr-audit.jsonl)

## Financial vision pilot

The pinned Qwen3-VL-4B-Instruct model accepted all 150 fields on its first pass. It returned 2 errors among 75 labelled receipt fields and 9 among 73 labelled invoice fields. The two accepted invoice fields without a usable reference are tracked separately. The first pass extracted every requested field correctly on 23 of 25 fully labelled receipts and 14 of 23 fully labelled invoices. [4B metrics](.runs/benchmarks/financial/4b-phase-metrics.json) · [4B audit](.runs/benchmarks/financial/4b-phase-audit.jsonl)

The 4B crop was available for 91 fields. As a uniform replacement, the crop corrected 3 initially wrong values and turned 21 initially correct values into wrong ones. Thirteen of those harmful revisions were receipt totals. Among initially correct fields that returned an answer from the crop, 19 of 32 with repeated target labels were harmed, compared with 2 of 36 with a single target label. These are descriptive counts from the pilot. [Field audit](.runs/benchmarks/financial/4b-phase-audit.jsonl)

The 4B model used PyTorch MPS float16 with checkpoint `ebb281ec70b05090aa6165b016eac8ec08e71b17`. The original 8B checkpoint `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` stalled locally during the float16 transfer and during inference after a bfloat16 retry. The exploratory 8B run uses an affine 4-bit, group-size-64 MLX conversion of the same checkpoint with data-free round-to-nearest quantization. Both readers use greedy decoding, at most 128 generated tokens and a 1,572,864-pixel image area cap on the M4 Pro. Differences in precision and runtime affect interpretation of the 8B comparison. [4B model](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) · [8B model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b)

### Full financial comparison

| Cohort | Method | Accepted | Wrong / accepted labelled | Accepted unknown | Corrected | Harmed | Mean seconds per document |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Receipts | 4B first pass | 75/75 | 2/75 | 0 | — | — | 7.23 |
| Receipts | 4B target-label crop replacement | 32/75 | 13/32 | 0 | 0 | 13 | 10.34 |
| Receipts | 4-bit 8B one full-page call per field | 75/75 | 2/75 | 0 | 1 | 1 | 24.52 |
| Receipts | 4-bit 8B one call per page | 75/75 | 2/75 | 0 | — | — | 6.43 |
| Invoices | 4B first pass | 75/75 | 9/73 | 2 | — | — | 7.96 |
| Invoices | 4B target-label crop replacement | 44/75 | 12/43 | 1 | 3 | 8 | 13.03 |
| Invoices | 4-bit 8B one full-page call per field | 75/75 | 2/73 | 2 | 8 | 1 | 28.17 |
| Invoices | 4-bit 8B one call per page | 75/75 | 2/73 | 2 | — | — | 7.39 |

Crop and per-field timing include the original 4B page call. The 8B one-call-per-page comparator starts directly with the 8B reader. GPU-path seconds count in full and CPU seconds use the study weight of 0.05 for the compute ratios. A uniform 8B field reread cost 3.40 times the base reader on receipts and 3.55 times on invoices. The operating points vary in coverage, runtime and precision. The planned matched-budget comparison remains open. [Metrics](.runs/benchmarks/financial/paired-mlx-4bit-metrics.json) · [Run settings](.runs/benchmarks/financial/paired-mlx-4bit.jsonl.meta.json)

Among 148 labelled fields, at least one action corrected 9 distinct first-pass errors. This is below the proposed 10-correction pilot threshold. Both actions returned an answer on 75 labelled fields. Of those, 24 were correct only after the full-page reread, and 0 were correct only after the crop. The trial measures the two available actions and their harms before learning or deploying a routing policy. [Action summary](.runs/benchmarks/financial/paired-mlx-4bit-actions.json) · [Field audit](.runs/benchmarks/financial/paired-mlx-4bit-audit.jsonl)

### Same-reader field-of-view control

The first five locked documents from each financial source contributed 30 labelled fields. With one full-page call per field, the same 4B model answered all 30 fields and returned 3 wrong values. The crop answered 14 and returned 5 wrong values. On the 14 fields answered by both conditions, the crop returned 5 wrong values and the full-page condition returned 1. [Control metrics](.runs/benchmarks/financial/control/metrics.json) · [Control audit](.runs/benchmarks/financial/control/audit.jsonl)

## Frozen 4B reader on registration forms

The unchanged 4B reader accepted 65 of 81 requested fields and referred 16. It made 4 errors among 53 accepted fields with a reference. It also returned 12 accepted filing dates without reference annotations. The accepted error rate across all accepted fields is bounded by 6.2% and 24.6% depending on those unknown outcomes. The forms were used for this frozen baseline evaluation. Training a verification policy and evaluating that policy on registration remain separate experiments. [4B metrics](.runs/benchmarks/registration/4b-metrics.json) · [4B audit](.runs/benchmarks/registration/4b-audit.jsonl)

## Data and settings

- **SROIE.** The organizer download endpoint was unavailable from this machine. The run used the 626-receipt training shard from the CC BY 4.0 mirror, pinned to `bffe40c26759f3376ec2b3ae9031dbba54cd587c`. The test shard was reserved. [Release and mirror provenance](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/tree/bffe40c26759f3376ec2b3ae9031dbba54cd587c) · [Run lock](.runs/benchmarks/sroie/lock.json) · [Download checksum](data/benchmarks/sroie/provenance.json)
- **VRDU Ad-buy.** The official release was pinned to `04a4df7ac5cc694e51c48115c03fe428f0e240cc`. The training partition of `DeepForm-unk_template-train_200-test_153-valid_100-SD_2.json` yielded 31 single-page invoices with a confirmed invoice heading. Screening used PDF text or OCR of the source page and was independent of field labels. The remaining 169 documents were multipage or lacked a confirmed invoice title. The pilot sampled 25 eligible invoices. [Official release](https://github.com/google-research-datasets/vrdu/tree/04a4df7ac5cc694e51c48115c03fe428f0e240cc) · [Run lock](.runs/benchmarks/ad-buy/lock.json) · [Screening record](data/benchmarks/vrdu/ad-buy-form/screening.json)
- **VRDU Registration.** The same release supplied `FARA-lv3-unk_Amendment-train_100-test_300-valid_100-SD_2.json`. All 27 single-page PDFs in its 300-document test partition were included. Form annotations went only to scoring and were never used to choose thresholds. This run measures the frozen OCR rules on a different document family. [Run lock](.runs/benchmarks/registration/lock.json) · [Screening record](data/benchmarks/vrdu/registration-form/screening.json)
- **OCR.** Tesseract 5.5.5, English, page segmentation mode 11, and a rule threshold of 0.55. VRDU PDFs were rasterized at 200 dpi. The 25-document training samples use seed 2026. The request hashes, source PDF hashes and split hashes are in the run locks. The combined split check found 50 training documents and 27 test documents with no overlapping IDs, exact image hashes or declared groups.

## Reproduce the benchmark cohorts

The workspace keeps the staged requests, separate references, predictions and audits under `.runs/benchmarks`. The download helpers accept only the pinned training shard for SROIE and the named VRDU release partitions. They require `huggingface-hub` 1.21.0 and `pyarrow` 25.0.0 in addition to the baseline dependencies for the SROIE import.

```bash
export PATH="$PWD/data/benchmarks/tools/ocr/bin:$PATH"
python3 -m scripts.fetch_sroie --out data/benchmarks/sroie
python3 -m scripts.fetch_vrdu ad-buy-form --out data/benchmarks/vrdu
python3 -m scripts.fetch_vrdu registration-form --out data/benchmarks/vrdu
python3 -m docintel validate-splits .runs/benchmarks/sroie/requests.jsonl \
  .runs/benchmarks/ad-buy/requests.jsonl .runs/benchmarks/registration/requests.jsonl
```

The baseline commands and model setup are documented in the [project README](README.md). Use the locked paths to reproduce the current run without drawing another sample.
