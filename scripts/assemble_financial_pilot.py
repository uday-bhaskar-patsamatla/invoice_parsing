"""Join the already-staged financial training cohorts for paired inference."""

import argparse
from itertools import zip_longest
import os
from pathlib import Path

from docintel.data import atomic_text, checksum, dump_record, load_requests, read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('.runs/benchmarks'))
    args = parser.parse_args()
    sources = [args.runs / name for name in ('sroie', 'ad-buy')]
    output = args.runs / 'financial'
    manifests = [directory / 'requests.jsonl' for directory in sources]
    references = [directory / 'gold.jsonl' for directory in sources]
    documents = [list(load_requests(path)) for path in manifests]
    counts = [len(cohort) for cohort in documents]
    if counts != [25, 25]:
        raise ValueError(f'The planned pilot requires 25 documents per financial source. Found {counts}.')
    if any(item[0].get('split') != 'train' for cohort in documents for item in cohort):
        raise ValueError('The paired feasibility pilot uses financial training documents.')
    with atomic_text(output / 'requests.jsonl') as file:
        for pair in zip_longest(*documents):
            for request, image, _ in pair:
                dump_record(file, {**request, 'image': os.path.relpath(image, output.resolve())})
    with atomic_text(output / 'gold.jsonl') as file:
        for source in references:
            for row in read_jsonl(source):
                dump_record(file, row)
    write_json(output / 'lock.json', {'documents': sum(counts), 'cohort_sizes': counts,
               'requests_sha256': checksum(output / 'requests.jsonl'),
               'gold_sha256': checksum(output / 'gold.jsonl'),
               'source_locks': {source.name: checksum(source / 'lock.json') for source in sources}})
    print(f'{sum(counts)} financial training documents ready in {output}')


if __name__ == '__main__':
    main()
