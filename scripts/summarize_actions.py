"""Count paired verification headroom using a completed financial field audit."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from docintel.data import read_jsonl, write_json

ACTIONS = ('crop', 'strong_field')


def summarize(fields):
    counts = Counter()
    for methods in fields:
        if not all(action in methods for action in ('small', *ACTIONS)):
            raise ValueError('The audit does not contain both verification actions for every requested field.')
        initial, crop, page = (methods[method] for method in ('small', *ACTIONS))
        counts['requested'] += 1
        if initial['reference']['status'] not in {'value', 'absent'}:
            counts['unlabelled'] += 1
            continue
        counts['labelled'] += 1
        if initial['correct'] is False and (crop['correct'] is True or page['correct'] is True):
            counts['distinct_initial_errors_corrected'] += 1
        if initial['correct'] is True and (crop['correct'] is False or page['correct'] is False):
            counts['distinct_initial_correct_harmed'] += 1
        if crop['transition'] == 'unavailable':
            counts['crop_unavailable'] += 1
        else:
            counts['available_pairs'] += 1
            if crop['correct'] is None or page['correct'] is None:
                counts['available_pairs_with_review'] += 1
            elif crop['correct'] != page['correct']:
                counts['answered_pairs_with_disagreement'] += 1
                counts['crop_only_correct' if crop['correct'] else 'full_page_only_correct'] += 1
    keys = ('requested', 'labelled', 'unlabelled', 'distinct_initial_errors_corrected', 'distinct_initial_correct_harmed',
            'crop_unavailable', 'available_pairs', 'available_pairs_with_review', 'answered_pairs_with_disagreement',
            'crop_only_correct', 'full_page_only_correct')
    return {key: counts[key] for key in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    by_field = defaultdict(dict)
    for row in read_jsonl(args.audit):
        if row['method'] in ('small', *ACTIONS):
            if row['split'] != 'train' or row['source'] not in {'sroie', 'vrdu-ad-buy'}:
                raise ValueError('This summary is for the two financial training cohorts.')
            key = (row['source'], row['id'], row['field'])
            if row['method'] in by_field[key]:
                raise ValueError(f'Duplicate action for {key}')
            by_field[key][row['method']] = row
    if len(by_field) != 150:
        raise ValueError(f'Expected all 150 pilot fields, found {len(by_field)}.')
    by_source = {source: summarize(methods for key, methods in by_field.items() if key[0] == source)
                 for source in ('sroie', 'vrdu-ad-buy')}
    write_json(args.out, {'financial': summarize(by_field.values()), 'by_source': by_source})


if __name__ == '__main__':
    main()
