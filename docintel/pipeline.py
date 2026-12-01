from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from .data import atomic_text, checksum, dump_record, load_requests, read_page, write_json
from .fields import SCHEMAS, answer
from .layout import choose, inspect, rows_from_words, spans
from .ocr import backend_version, read_tesseract, read_vision, resolve_backend


class Checkpoints:
    def __init__(self, directory, documents, args, ocr_version):
        self.directory = directory
        self.loaded = 0
        if directory is None:
            return
        config = {name: getattr(args, name) for name in ('small_model', 'small_revision', 'strong_model',
                  'strong_revision', 'device', 'max_new_tokens', 'max_image_pixels', 'dpi', 'ocr_threshold', 'control')}
        config['requests'] = [request for request, _, _ in documents]
        config['ocr'] = ocr_version
        config['implementation'] = {name: checksum(Path(__file__).with_name(name))
                                    for name in ('pipeline.py', 'fields.py', 'layout.py', 'ocr.py', 'vlm.py')}
        lock = directory / 'lock.json'
        if lock.is_file():
            if json.loads(lock.read_text(encoding='utf-8')) != config:
                raise ValueError('Checkpoint settings or input changed. Use a new --checkpoint-dir.')
        else:
            write_json(lock, config)

    def path(self, phase, entry):
        return self.directory / phase / f'{entry}.json' if self.directory is not None else None

    def get(self, phase, entry):
        path = self.path(phase, entry)
        if path is not None and path.is_file():
            self.loaded += 1
            return json.loads(path.read_text(encoding='utf-8'))
        return None

    def set(self, phase, entry, data):
        path = self.path(phase, entry)
        if path is not None:
            write_json(path, data)


def run(args):
    if args.requests:
        documents = list(load_requests(args.requests))
    else:
        fields = SCHEMAS[args.schema]
        documents = [({'id': args.image.stem, 'schema': args.schema, 'image': str(args.image.resolve()),
                       'source': 'local', 'split': 'inference', 'fields': [f.key for f in fields],
                       'image_sha256': checksum(args.image)}, args.image, fields)]
    output = args.out.resolve()
    protected = {path.resolve() for _, path, _ in documents}
    if args.requests:
        protected.add(args.requests.resolve())
    metadata_path = output.with_suffix(output.suffix + '.meta.json')
    if protected.intersection({output, metadata_path}):
        raise ValueError('Output and metadata paths must differ from the input files.')
    paired = args.mode == 'paired'
    use_ocr = paired or args.mode == 'ocr'
    started = perf_counter()
    versions = {}
    if use_ocr:
        backend = resolve_backend(args.ocr)
        ocr = read_tesseract if backend == 'tesseract' else read_vision
        versions['ocr'] = backend_version(backend)
    if args.mode != 'ocr':
        from .vlm import QwenReader
    checkpoints = Checkpoints(args.checkpoint_dir, documents, args, versions.get('ocr'))
    small = None
    if args.mode == 'strong':
        strong = QwenReader(args.strong_model, args.strong_revision, args.device, args.max_new_tokens,
                            args.max_image_pixels)
        versions['strong'] = strong.metadata

    records = []
    for index, (request, path, fields) in enumerate(documents):
        cached = checkpoints.get('small', index)
        if cached is not None:
            records.append(cached)
            continue
        if (args.mode == 'vlm' or paired) and small is None:
            small = QwenReader(args.small_model, args.small_revision, args.device, args.max_new_tokens,
                               args.max_image_pixels)
            versions['small'] = small.metadata
            checkpoints.set('small', 'metadata', small.metadata)
        seconds = perf_counter()
        image = read_page(path, args.dpi)
        costs = {'image': {'seconds': perf_counter() - seconds, 'device': 'cpu'}}
        record = {'request': request, 'image_size': image.size, 'costs': costs,
                  'predictions': {}, 'evidence': {}, 'model_calls': {}}
        predictions, calls = record['predictions'], record['model_calls']
        if args.mode == 'vlm' or paired:
            predictions['small'], calls['small'] = small.read(image, fields)
        if args.mode == 'strong':
            predictions['strong_page'], calls['strong_page'] = strong.read(image, fields)
        if use_ocr:
            seconds = perf_counter()
            words = ocr(image)
            costs['ocr'] = {'seconds': perf_counter() - seconds, 'device': 'cpu'}
            seconds = perf_counter()
            rows = rows_from_words(words)
            costs['layout'] = {'seconds': perf_counter() - seconds, 'device': 'cpu'}
            seconds = perf_counter()
            evidence = {field.key: inspect(rows, field, image.size, predictions.get('small', {}).get(field.key))
                        for field in fields}
            costs['evidence'] = {'seconds': perf_counter() - seconds, 'device': 'cpu'}
            seconds = perf_counter()
            predictions['ocr_rules'] = {field.key: choose(field, evidence[field.key], args.ocr_threshold)
                                        for field in fields}
            costs['ocr_rules'] = {'seconds': perf_counter() - seconds, 'device': 'cpu'}
            seconds = perf_counter()
            diagnostic = {}
            for field in fields:
                if field.kind == 'money':
                    first = next((span.text for row in rows for span in spans(row, field)), None)
                    diagnostic[field.key] = answer(field, first, reason='no_amount_read')
            if diagnostic:
                predictions['first_amount'] = diagnostic
                costs['first_amount'] = {'seconds': perf_counter() - seconds, 'device': 'cpu'}
            record['evidence'] = evidence
            record['ocr_words'] = [asdict(word) for word in words]
        if paired:
            predictions['crop'] = {}
            if args.control:
                predictions['small_field'] = {}
            for field in fields:
                box = evidence[field.key]['crop_box']
                if box:
                    result, calls[f'crop:{field.key}'] = small.read(image.crop(box), [field], crop=True)
                    predictions['crop'].update(result)
                else:
                    predictions['crop'][field.key] = answer(field, reason='unavailable_crop')
                if args.control:
                    result, calls[f'small_field:{field.key}'] = small.read(image, [field])
                    predictions['small_field'].update(result)
        records.append(record)
        if paired:
            checkpoints.set('small', index, record)
            if index == 0 or (index + 1) % 5 == 0 or index + 1 == len(documents):
                print(f'4B and OCR phase: {index + 1}/{len(documents)} documents', flush=True)

    if small is not None:
        small.close()
    if paired:
        if 'small' not in versions:
            versions['small'] = checkpoints.get('small', 'metadata')
        strong = None
        for index, (_, path, fields) in enumerate(documents):
            cached = checkpoints.get('strong', index)
            if cached is not None:
                records[index] = cached
                continue
            if strong is None:
                # Release the 4B reader before loading the 8B weights.
                strong = QwenReader(args.strong_model, args.strong_revision, args.device, args.max_new_tokens,
                                    args.max_image_pixels)
                versions['strong'] = strong.metadata
                checkpoints.set('strong', 'metadata', strong.metadata)
            record = records[index]
            seconds = perf_counter()
            image = read_page(path, args.dpi)
            record['costs']['collection_reload'] = {'seconds': perf_counter() - seconds, 'device': 'cpu'}
            predictions, calls = record['predictions'], record['model_calls']
            predictions['strong_field'] = {}
            for field in fields:
                result, calls[f'strong_field:{field.key}'] = strong.read(image, [field])
                predictions['strong_field'].update(result)
            predictions['strong_page'], calls['strong_page'] = strong.read(image, fields)
            checkpoints.set('strong', index, record)
            if index == 0 or (index + 1) % 5 == 0 or index + 1 == len(documents):
                print(f'8B phase: {index + 1}/{len(documents)} documents', flush=True)
        if 'strong' not in versions:
            versions['strong'] = checkpoints.get('strong', 'metadata')
    if (args.mode == 'strong' or paired) and strong is not None:
        strong.close()
    with atomic_text(output) as file:
        for record in records:
            dump_record(file, record)
    write_json(metadata_path, {'prediction_sha256': checksum(output), 'mode': args.mode, 'versions': versions,
               'requests_sha256': checksum(args.requests) if args.requests else None,
               'documents': len(records), 'collection_wall_seconds': perf_counter() - started,
               'checkpoint_records_loaded': checkpoints.loaded,
               'dpi': args.dpi, 'ocr_threshold': args.ocr_threshold if use_ocr else None,
               'matched_small_full_page_control': args.control})
    print(f'{len(records)} document(s) written to {output}')
