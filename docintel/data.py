from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

from PIL import Image, ImageOps

from .fields import SCHEMAS

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp', '.bmp'}


class MultiplePages(ValueError):
    pass


def read_page(path: Path, dpi: int = 200) -> Image.Image:
    if path.suffix.lower() == '.pdf':
        import pypdfium2 as pdfium

        try:
            with pdfium.PdfDocument(path) as pdf:
                if len(pdf) != 1:
                    raise MultiplePages(f'Expected exactly one page in {path.name}, found {len(pdf)}.')
                page = pdf[0]
                try:
                    bitmap = page.render(scale=dpi / 72)
                    try:
                        return bitmap.to_pil().convert('RGB')
                    finally:
                        bitmap.close()
                finally:
                    page.close()
        except pdfium.PdfiumError as error:
            raise OSError(f'Cannot rasterize {path.name}: {error}') from error
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f'Unsupported input extension: {path.suffix}')
    with Image.open(path) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise MultiplePages(f'Expected one image frame in {path.name}.')
        image = ImageOps.exif_transpose(image)
        if 'A' in image.getbands() or 'transparency' in image.info:
            background = Image.new('RGBA', image.size, 'white')
            return Image.alpha_composite(background, image.convert('RGBA')).convert('RGB')
        return image.convert('RGB')


def checksum(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def read_jsonl(path):
    opener = gzip.open if path.suffix == '.gz' else Path.open
    with opener(path, 'rt', encoding='utf-8-sig') as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f'{path}:{line_number}: {error.msg}') from error
            if not isinstance(record, dict):
                raise ValueError(f'{path}:{line_number}: expected an object.')
            yield record


@contextmanager
def atomic_text(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8') as file:
        try:
            yield file
            file.close()
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)


def dump_record(file, record):
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=file)


def write_json(path, record):
    with atomic_text(path) as file:
        print(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False), file=file)


def load_requests(path):
    request_keys = {'id', 'image', 'schema', 'fields', 'source', 'split', 'group', 'image_sha256'}
    ids, splits = set(), {}
    for record in read_jsonl(path):
        unexpected = record.keys() - request_keys
        if unexpected:
            raise ValueError(f'Unexpected request keys {sorted(unexpected)}. Put annotations in the gold manifest.')
        identifier = record['id']
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError(f'Empty or duplicate document ID: {identifier!r}')
        ids.add(identifier)
        schema = SCHEMAS[record['schema']]
        keys = record.get('fields', [field.key for field in schema])
        if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
            raise ValueError(f'{identifier}: invalid requested field names: {keys}')
        fields = [field for field in schema if field.key in keys]
        if not fields or len(fields) != len(keys):
            raise ValueError(f'{identifier}: invalid requested field names: {keys}')
        image = (path.parent / record['image']).resolve()
        digest = checksum(image)
        if record.get('image_sha256', digest) != digest:
            raise ValueError(f'{identifier}: document checksum mismatch.')
        for dependency in (digest, record.get('group', identifier)):
            split = record.get('split', 'inference')
            if splits.setdefault(dependency, split) != split:
                raise ValueError(f'{identifier}: a duplicate image or document group crosses splits.')
        yield {**record, 'fields': [field.key for field in fields], 'image_sha256': digest}, image, fields
    if not ids:
        raise ValueError('No documents in the request manifest.')


def reference(value=None):
    if isinstance(value, str) and value.strip():
        return {'status': 'value', 'value': value.strip()}
    return {'status': 'unannotated'}


def write_manifests(out, documents, *, source, schema, split, release, metadata, requested_fields=None):
    if not documents:
        raise ValueError('No eligible documents. Check the dataset path, cohort, and exclusions.')
    out.mkdir(parents=True, exist_ok=True)
    image_dir = out / 'pages'
    image_dir.mkdir(exist_ok=True)
    requests, gold = out / 'requests.jsonl', out / 'gold.jsonl'
    with atomic_text(requests) as request_file, atomic_text(gold) as gold_file:
        for identifier, image_path, page, labels, group in documents:
            if page is not None:
                stem = hashlib.sha256(identifier.encode()).hexdigest()[:16]
                staged = image_dir / f'{stem}.png'
                page.save(staged)
            else:
                staged = image_path
            dump_record(request_file, {'id': identifier, 'image': os.path.relpath(staged, out),
                        'image_sha256': checksum(staged), 'schema': schema,
                        'source': source, 'split': split, 'group': group,
                        **({'fields': requested_fields} if requested_fields else {})})
            dump_record(gold_file, {'id': identifier, 'fields': labels})
    write_json(out / 'lock.json', {'source': source, 'schema': schema, 'split': split,
               'release': release, 'documents': len(documents), 'requests_sha256': checksum(requests),
               'gold_sha256': checksum(gold), **metadata})


def choose_documents(entries, limit, seed):
    if not limit or len(entries) <= limit:
        return entries
    return sorted(random.Random(seed).sample(entries, limit), key=lambda item: item[0])


def stage_sroie(args):
    root = args.root.resolve()
    images = {}
    for image in sorted(root.rglob('*')):
        if image.suffix.lower() in IMAGE_SUFFIXES and image.is_file():
            if image.stem in images:
                raise ValueError(f'Duplicate SROIE receipt name {image.stem}. Use a single official partition.')
            images[image.stem] = image
    annotations = {}
    for path in sorted(root.rglob('*')):
        if path.suffix.lower() not in {'.txt', '.json'} or path.stem not in images:
            continue
        content = path.read_text(encoding='utf-8-sig', errors='replace').lstrip()
        if not content.startswith('{'):
            continue  # Receipt transcription files contain OCR lines, not Task 3 objects.
        record = json.loads(content)
        if isinstance(record, dict) and {'company', 'date', 'total', 'address'} & record.keys():
            if path.stem in annotations:
                raise ValueError(f'Duplicate SROIE field annotations for {path.stem}.')
            annotations[path.stem] = record
    included, excluded = [], []
    for stem, path in sorted(images.items()):
        if stem not in annotations:
            excluded.append({'id': stem, 'reason': 'no_task3_annotation'})
            continue
        try:
            read_page(path)
        except (OSError, MultiplePages) as error:
            excluded.append({'id': stem, 'reason': str(error)})
            continue
        labels = {field.key: reference(annotations[stem].get(field.key)) for field in SCHEMAS['receipt']}
        included.append((f'sroie:{stem}', path, None, labels, f'sroie:{stem}'))
    write_manifests(args.out, choose_documents(included, args.limit, args.seed), source='sroie', schema='receipt',
                    split=args.part, release=args.release,
                    metadata={'seed': args.seed, 'eligible': len(included), 'excluded': excluded})


def normalize_split(raw):
    keys = {'train': ('train',), 'valid': ('valid', 'validation', 'dev'), 'test': ('test', 'split')}
    groups = {}
    seen = set()
    for name, alternatives in keys.items():
        matches = [raw[key] for key in alternatives if key in raw]
        if len(matches) != 1 or not isinstance(matches[0], list):
            raise ValueError(f'Expected one VRDU split list for {name}.')
        entries = matches[0]
        if any(not isinstance(item, str) or not item or Path(item).name != item for item in entries):
            raise ValueError(f'Invalid VRDU filename in {name}.')
        if len(set(entries)) != len(entries) or seen.intersection(entries):
            raise ValueError('Duplicate document within or across VRDU splits.')
        groups[name] = entries
        seen.update(entries)
    return groups


def validate_splits(args):
    ids, assignments, counts = set(), {}, {}
    for manifest in args.requests:
        for request, _, _ in load_requests(manifest):
            identifier = request['id']
            if identifier in ids:
                raise ValueError(f'Document {identifier} is present in more than one manifest.')
            ids.add(identifier)
            split = request.get('split', 'inference')
            counts[split] = counts.get(split, 0) + 1
            for key in (request['image_sha256'], request.get('group', identifier)):
                if assignments.setdefault(key, split) != split:
                    raise ValueError(f'{identifier}: a duplicate image or document group crosses splits.')
        print(f'{checksum(manifest)}  {manifest}')
    print(json.dumps(counts, sort_keys=True))


def stage_vrdu(args):
    import pypdfium2 as pdfium

    root = args.root.resolve() / 'main'
    schema = args.schema
    source = 'vrdu-ad-buy' if schema == 'vrdu_ad_buy' else 'vrdu-registration'
    if schema == 'vrdu_ad_buy' and args.invoice_ids is None:
        raise ValueError('VRDU Ad-buy requires --invoice-ids from an independent invoice screening pass.')
    if schema == 'registration' and args.invoice_ids is not None:
        raise ValueError('--invoice-ids is for VRDU Ad-buy only.')
    if schema == 'vrdu_ad_buy' and args.eligible_ids is not None:
        raise ValueError('--eligible-ids is for VRDU Registration only.')
    meta = root / 'meta.json'
    raw_fields = json.loads(meta.read_text(encoding='utf-8'))['entity_name_to_match_func']
    fields = SCHEMAS[schema]
    if missing := {field.key for field in fields} - raw_fields.keys():
        raise ValueError(f'Missing VRDU release field keys: {sorted(missing)}')
    groups = normalize_split(json.loads(args.split_file.read_text(encoding='utf-8')))
    split = groups[args.part]
    screening = args.invoice_ids or args.eligible_ids
    allowlist = set(screening.read_text(encoding='utf-8').splitlines()) if screening else set(split)
    annotations = root / 'dataset.jsonl.gz'
    if not annotations.is_file():
        annotations = root / 'dataset.jsonl'
    selected = set(split) & allowlist
    records = {}
    for record in read_jsonl(annotations):
        filename = record['filename']
        if filename not in selected:
            continue
        if filename in records:
            raise ValueError(f'Duplicate VRDU annotation record for {filename}.')
        records[filename] = record['annotations']
    included, excluded = [], []
    for name in sorted(split):
        if name not in allowlist or name not in records:
            reason = 'not_invoice_allowlisted' if args.invoice_ids else 'not_eligible_allowlisted'
            excluded.append({'id': name, 'reason': reason if name not in allowlist else 'no_annotation_record'})
            continue
        path = root / 'pdfs' / name
        if not path.is_file():
            excluded.append({'id': name, 'reason': 'missing_pdf'})
            continue
        try:
            with pdfium.PdfDocument(path) as pdf:
                if len(pdf) != 1:
                    raise MultiplePages(f'Expected one page, found {len(pdf)}.')
        except (MultiplePages, OSError, pdfium.PdfiumError) as error:
            excluded.append({'id': name, 'reason': str(error)})
            continue
        labels = {}
        for field in fields:
            mentions = [mention for key, group in records[name] if key == field.key for mention in group]
            labels[field.key] = reference(mentions[0][0]) if len(mentions) == 1 else reference()
            if len(mentions) > 1:
                labels[field.key]['reason'] = 'multiple_mentions_for_scalar_field'
            elif len(mentions) == 1 and len(mentions[0]) > 1:
                labels[field.key]['box_vrdu'] = mentions[0][1]
        included.append((f'{source}:{name}', path, None, labels, f'{source}:{name}'))
    sample = choose_documents(included, args.limit, args.seed)
    staged = [(identifier, path, read_page(path, args.dpi), labels, group)
              for identifier, path, _, labels, group in sample]
    write_manifests(args.out, staged, source=source, schema=schema, split=args.part, release=args.release,
                    metadata={'seed': args.seed, 'dpi': args.dpi, 'eligible': len(included), 'excluded': excluded,
                              'meta_sha256': checksum(meta), 'split_sha256': checksum(args.split_file),
                              'annotations_sha256': checksum(annotations), 'source_pdf_sha256':
                              {identifier: checksum(path) for identifier, path, _, _, _ in sample},
                              'invoice_ids_sha256': checksum(args.invoice_ids) if args.invoice_ids else None,
                              'eligible_ids_sha256': checksum(args.eligible_ids) if args.eligible_ids else None})
