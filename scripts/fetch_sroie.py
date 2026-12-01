"""Materialize the pinned 626-receipt SROIE training mirror without downloading its test shard."""

import argparse
import json
from pathlib import Path
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as parquet

from docintel.data import checksum, write_json

REPOSITORY = 'jsdnrs/ICDAR2019-SROIE'
REVISION = 'bffe40c26759f3376ec2b3ae9031dbba54cd587c'
SHARD = 'data/train-00000-of-00001.parquet'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    path = Path(hf_hub_download(REPOSITORY, SHARD, repo_type='dataset', revision=REVISION,
                                local_dir=args.out / 'mirror', cache_dir=args.out / 'cache'))
    data = parquet.ParquetFile(path)
    if data.metadata.num_rows != 626:
        raise ValueError(f'Expected 626 training rows, found {data.metadata.num_rows}')
    image_dir = args.out / 'train' / 'images'
    label_dir = args.out / 'train' / 'entities'
    for directory in (image_dir, label_dir):
        directory.mkdir(parents=True, exist_ok=True)
    keys = set()
    for batch in data.iter_batches(batch_size=16, columns=['key', 'image', 'entities']):
        for row in batch.to_pylist():
            key, image = row['key'], row['image']
            if not re.fullmatch(r'[A-Za-z0-9_-]+', key) or key in keys:
                raise ValueError(f'Unexpected or duplicate receipt identifier: {key!r}')
            keys.add(key)
            suffix = Path(image['path'] or '').suffix.lower()
            if suffix not in {'.jpg', '.jpeg', '.png'}:
                suffix = '.jpg'
            (image_dir / f'{key}{suffix}').write_bytes(image['bytes'])
            (label_dir / f'{key}.json').write_text(json.dumps(row['entities']), encoding='utf-8')
    write_json(args.out / 'provenance.json', {'repository': REPOSITORY, 'revision': REVISION,
               'partition': 'train', 'parquet_sha256': checksum(path), 'rows': len(keys)})
    print(f'{len(keys)} SROIE training receipts ready in {args.out / "train"}', flush=True)


if __name__ == '__main__':
    main()
