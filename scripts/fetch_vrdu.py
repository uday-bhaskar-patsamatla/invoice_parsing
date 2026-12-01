"""Fetch the pinned VRDU cohorts and screen only source images before annotation download."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen

import pypdfium2

from docintel.data import checksum, normalize_split, read_page, write_json
from docintel.layout import rows_from_words
from docintel.ocr import read_tesseract, resolve_backend

REVISION = '04a4df7ac5cc694e51c48115c03fe428f0e240cc'
ROOT = f'https://raw.githubusercontent.com/google-research-datasets/vrdu/{REVISION}'
SPLITS = {
    'ad-buy-form': ('DeepForm-unk_template-train_200-test_153-valid_100-SD_2.json', 'train'),
    'registration-form': ('FARA-lv3-unk_Amendment-train_100-test_300-valid_100-SD_2.json', 'test'),
}
INVOICE_LINE = re.compile(r'(?:(?:official billing|official|billing|tax|advertising|media|station)\s+)?invoice\s*[.:]?', re.I)


def fetch(url, target, max_bytes):
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    headers = {'User-Agent': 'docintel-research'}
    with urlopen(Request(url, headers=headers), timeout=25) as response:
        contents = response.read(max_bytes + 1)
    if len(contents) > max_bytes:
        raise ValueError('download exceeds declared byte limit')
    temporary = target.with_suffix(target.suffix + '.part')
    temporary.write_bytes(contents)
    temporary.replace(target)


def is_invoice(text: str) -> bool:
    return any(INVOICE_LINE.fullmatch(line.strip()) for line in text[:2200].splitlines())


def screen_pdf(path, invoices):
    with pypdfium2.PdfDocument(path) as pdf:
        if len(pdf) != 1:
            return 'multiple_pages'
        if not invoices:
            return 'eligible'
        page = pdf[0]
        text = page.get_textpage().get_text_bounded()
    if is_invoice(text):
        return 'eligible'
    if len(text.strip()) < 100:
        image = read_page(path, dpi=150)
        rows = rows_from_words(read_tesseract(image))
        header = '\n'.join(row.text for row in rows if row.box[1] <= 0.40 * image.height)
        if is_invoice(header):
            return 'eligible'
    return 'invoice_title_unconfirmed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', choices=SPLITS)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.out / args.corpus
    split_name, part = SPLITS[args.corpus]
    source = f'{ROOT}/{args.corpus}'
    split_path = root / split_name
    fetch(f'{source}/few_shot-splits/{split_name}', split_path, 300_000)
    names = normalize_split(json.loads(split_path.read_text()))[part]
    invoices = args.corpus == 'ad-buy-form'
    if invoices:
        resolve_backend('tesseract')

    def download(name):
        path = root / 'main' / 'pdfs' / name
        last_error = None
        for _ in range(3):
            try:
                fetch(f'{source}/main/pdfs/{quote(name)}', path, 15_000_000)
                return path, None
            except (OSError, ValueError) as error:
                last_error = error
                if getattr(error, 'code', None) == 404 or isinstance(error, ValueError):
                    break
        return path, f'download_failed: {last_error}'

    records, hashes = [], set()
    with ThreadPoolExecutor(max_workers=10) as pool:
        for index, (path, error) in enumerate(pool.map(download, names), 1):
            if error:
                reason = error
            else:
                try:
                    reason = screen_pdf(path, invoices)
                except (OSError, ValueError, pypdfium2.PdfiumError) as caught:
                    reason = f'ineligible_pdf: {caught}'
            if reason == 'eligible':
                digest = checksum(path)
                if digest in hashes:
                    reason = 'duplicate_pdf_sha256'
                hashes.add(digest)
            records.append({'filename': path.name, 'screening_result': reason})
            if index % 50 == 0:
                print(f'{args.corpus}: screened {index}/{len(names)}', flush=True)
    eligible = [record['filename'] for record in records if record['screening_result'] == 'eligible']
    write_json(root / 'screening.json', {'release': REVISION, 'official_split': split_name,
               'partition': part, 'eligible': len(eligible), 'screened': len(records), 'records': records})
    (root / 'eligible.txt').write_text(''.join(name + '\n' for name in eligible), encoding='utf-8')
    print(f'{args.corpus}: {len(eligible)}/{len(records)} eligible {part} documents', flush=True)
    if not eligible:
        return 1
    fetch(f'{source}/main/meta.json', root / 'main' / 'meta.json', 40_000)
    fetch(f'{source}/main/dataset.jsonl.gz', root / 'main' / 'dataset.jsonl.gz', 180_000_000)
    return 0


if __name__ == '__main__':
    sys.exit(main())
