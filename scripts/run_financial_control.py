"""Repeat one field per full-page 4B call on five locked documents per financial source."""

import argparse
from collections import Counter
import json
from pathlib import Path

from docintel.data import atomic_text, dump_record, load_requests, read_jsonl, read_page, write_json
from docintel.vlm import QwenReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('.runs/benchmarks/financial'))
    args = parser.parse_args()
    root = args.run
    checkpoints = root / 'checkpoints'
    config = json.loads((checkpoints / 'lock.json').read_text(encoding='utf-8'))
    documents = list(load_requests(root / 'requests.jsonl'))
    if [request for request, _, _ in documents] != config['requests']:
        raise ValueError('The financial request manifest changed after checkpointing.')
    selected = Counter()
    sample = []
    for index, (request, path, fields) in enumerate(documents):
        source = request['source']
        if selected[source] < 5:
            selected[source] += 1
            sample.append((index, request, path, fields))
    if selected != {'sroie': 5, 'vrdu-ad-buy': 5}:
        raise ValueError('The control requires five documents per financial source.')
    output = root / 'control'
    ids = {request['id'] for _, request, _, _ in sample}
    reader = QwenReader(config['small_model'], config['small_revision'], config['device'],
                        config['max_new_tokens'], config['max_image_pixels'])
    with atomic_text(output / 'predictions.jsonl') as file:
        for index, request, path, fields in sample:
            record = json.loads((checkpoints / 'small' / f'{index}.json').read_text(encoding='utf-8'))
            if record['request'] != request:
                raise ValueError('The saved 4B output refers to a different document.')
            image = read_page(path, config['dpi'])
            predictions = {}
            for field in fields:
                result, trace = reader.read(image, [field])
                predictions.update(result)
                record['model_calls'][f'small_field:{field.key}'] = trace
            record['predictions']['small_field'] = predictions
            dump_record(file, record)
            print(f"Full-page 4B control finished document {request['id']}", flush=True)
    with atomic_text(output / 'gold.jsonl') as file:
        for row in read_jsonl(root / 'gold.jsonl'):
            if row['id'] in ids:
                dump_record(file, row)
    write_json(output / 'lock.json', {'documents': sorted(ids), 'selection': 'first five per source in locked manifest',
               'reader': reader.metadata})
    reader.close()


if __name__ == '__main__':
    main()
