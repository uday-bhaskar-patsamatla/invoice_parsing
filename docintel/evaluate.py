from collections import Counter, defaultdict
import random
from statistics import mean, median, quantiles

from .data import atomic_text, checksum, dump_record, read_jsonl, write_json
from .fields import SCHEMAS, normalize

KNOWN = {'value', 'absent'}
REFERENCE_STATUSES = KNOWN | {'unannotated', 'illegible', 'ambiguous'}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def compare(prediction, reference, field):
    if reference['status'] not in KNOWN or prediction['status'] not in KNOWN:
        return None
    if prediction['status'] != reference['status']:
        return False
    return (reference['status'] == 'absent' or
            prediction['normalized'] == normalize(reference['value'], field))


def transition(first, revised, reference, field):
    if revised['reason'] == 'unavailable_crop':
        return 'unavailable'
    if reference['status'] not in KNOWN:
        return 'unknown_reference'
    if revised['status'] == 'review':
        return 'invalid_recheck' if revised['reason'] in {'invalid_json', 'invalid_field_value', 'bad_format',
                                                          'missing_key'} else 'recheck_review'
    before = compare(first, reference, field)
    after = compare(revised, reference, field)
    if before is None:
        return 'resolved_review_correct' if after else 'resolved_review_wrong'
    return {(True, True): 'stable_correct', (True, False): 'harmful_revision',
            (False, True): 'correction', (False, False): 'still_wrong'}[before, after]


def charged_operations(record, method, only_fields):
    costs, calls = record['costs'], record['model_calls']
    result = [costs['image']]
    if method in {'first_amount', 'ocr_rules', 'crop'}:
        result += [costs['ocr'], costs['layout']]
    if method in {'ocr_rules', 'crop'}:
        result.append(costs['evidence'])
    if method in {'first_amount', 'ocr_rules'}:
        result.append(costs[method])
    if method in {'small', 'crop', 'small_field', 'strong_field'}:
        result.append(calls['small'])
    if method == 'strong_page':
        result.append(calls['strong_page'])
    result += [calls[key] for key in (f'{method}:{field}' for field in only_fields) if key in calls]
    return result


def summarize(entries, cpu_weight):
    counts = Counter()
    field_counts = defaultdict(Counter)
    transitions, reference_statuses, review_reasons = Counter(), Counter(), Counter()
    latencies = []
    costs = Counter()
    peak = 0
    for rows, operations in entries:
        counts['documents'] += 1
        if all(row['reference']['status'] in KNOWN for row in rows):
            counts['fully_labelled_documents'] += 1
            counts['complete_correct_documents'] += int(all(row['correct'] is True for row in rows))
        for row in rows:
            field = field_counts[row['field']]
            counts['requested'] += 1
            field['requested'] += 1
            reference_statuses[row['reference']['status']] += 1
            if row['transition']:
                transitions[row['transition']] += 1
            prediction = row['prediction']
            if prediction['status'] == 'review':
                counts['review'] += 1
                field['review'] += 1
                review_reasons[prediction['reason'] or 'unspecified'] += 1
                continue
            counts['accepted'] += 1
            field['accepted'] += 1
            counts['accepted_absent'] += int(prediction['status'] == 'absent')
            outcome = {True: 'correct', False: 'wrong', None: 'unknown'}[row['correct']]
            counts[outcome] += 1
            field[outcome] += 1
        latencies.append(sum(operation['seconds'] for operation in operations))
        for operation in operations:
            costs[operation['device']] += operation['seconds']
            peak = max(peak, operation.get('peak_cuda_memory_bytes') or 0)
            counts['model_calls'] += int('input_tokens' in operation)
    known, accepted = counts['correct'] + counts['wrong'], counts['accepted']
    seconds = sum(value * (cpu_weight if device == 'cpu' else 1) for device, value in costs.items())
    return {'documents': counts['documents'], 'requested': counts['requested'], 'accepted': accepted,
            'review': counts['review'], 'accepted_absent': counts['accepted_absent'], 'accepted_correct': counts['correct'],
            'accepted_wrong': counts['wrong'], 'accepted_unknown': counts['unknown'],
            'coverage': ratio(accepted, counts['requested']), 'accepted_error_on_labelled': ratio(counts['wrong'], known),
            'accepted_error_bounds': [ratio(counts['wrong'], accepted),
                                      ratio(counts['wrong'] + counts['unknown'], accepted)],
            'fully_labelled_documents': counts['fully_labelled_documents'],
            'complete_correct_documents': counts['complete_correct_documents'],
            'complete_document_accuracy': ratio(counts['complete_correct_documents'], counts['fully_labelled_documents']),
            'by_field': {key: {count: values[count] for count in ('requested', 'accepted', 'correct', 'wrong',
                                                                'unknown', 'review')}
                         for key, values in sorted(field_counts.items())},
            'reference_statuses': dict(reference_statuses), 'review_reasons': dict(review_reasons),
            'transitions': dict(transitions), 'model_calls': counts['model_calls'],
            'seconds_by_device': dict(costs), 'weighted_seconds_per_document': ratio(seconds, counts['documents']),
            'mean_latency_seconds': mean(latencies), 'median_latency_seconds': median(latencies),
            'peak_cuda_memory_bytes': peak or None}


def bootstrap_delta(first, second, draws, seed):
    if first.keys() != second.keys():
        raise ValueError('Paired comparison requires the same documents in both methods.')
    if any({row['field'] for row in first[key]} != {row['field'] for row in second[key]} for key in first):
        raise ValueError('Paired comparison requires the same requested fields in both methods.')
    groups = defaultdict(list)
    for key in sorted(first):
        groups[first[key][0]['group']].append(tuple(
            (sum(row['correct'] is False for row in rows), sum(row['correct'] is not None for row in rows))
            for rows in (first[key], second[key])))
    pairs = [tuple(tuple(sum(pair[i][j] for pair in group) for j in range(2)) for i in range(2))
             for group in groups.values()]

    def delta(sample):
        totals = [[sum(pair[i][j] for pair in sample) for j in range(2)] for i in range(2)]
        if all(denominator for _, denominator in totals):
            return totals[0][0] / totals[0][1] - totals[1][0] / totals[1][1]
        return None

    randomizer = random.Random(seed)
    samples = [delta(randomizer.choices(pairs, k=len(pairs))) for _ in range(draws)] if len(pairs) > 1 else []
    valid = [value for value in samples if value is not None]
    interval = quantiles(valid, n=40, method='inclusive') if len(valid) > 1 else None
    return {'point': delta(pairs), 'interval_95': [interval[0], interval[-1]] if interval else None,
            'documents': len(first), 'document_groups': len(pairs),
            'valid_resamples': len(valid), 'requested_resamples': draws}


def evaluate(args):
    paths = [p.resolve() for p in (args.predictions, args.gold, args.out, args.audit) if p]
    if len(set(paths)) != len(paths):
        raise ValueError('Prediction, gold, report and audit files must use different paths.')
    gold = {}
    for row in read_jsonl(args.gold):
        if row['id'] in gold:
            raise ValueError(f"Duplicate gold ID: {row['id']}")
        gold[row['id']] = row['fields']
    by_source = defaultdict(lambda: defaultdict(dict))
    source_splits = {}
    ids = set()
    audit = []
    for record in read_jsonl(args.predictions):
        request = record['request']
        identifier, schema = request['id'], request['schema']
        source, split = request.get('source', 'local'), request.get('split', 'inference')
        if source_splits.setdefault(source, split) != split:
            raise ValueError(f'{source}: score one split per source in a single report.')
        if identifier in ids or identifier not in gold:
            raise ValueError(f'Duplicate prediction or missing gold record: {identifier}')
        ids.add(identifier)
        fields = {field.key: field for field in SCHEMAS[schema] if field.key in request['fields']}
        references = {}
        for key, field in fields.items():
            reference = gold[identifier].get(key, {'status': 'unannotated'})
            if reference['status'] not in REFERENCE_STATUSES:
                raise ValueError(f'{identifier}/{key}: invalid reference status {reference["status"]!r}')
            if reference['status'] == 'value' and normalize(reference.get('value', ''), field) is None:
                reference = {**reference, 'status': 'unannotated', 'reason': 'reference_bad_format'}
            references[key] = reference
        initial = record['predictions'].get('small', {})
        for method, predictions in record['predictions'].items():
            if method != 'first_amount' and predictions.keys() != fields.keys():
                raise ValueError(f'{identifier}/{method}: requested fields do not match output.')
            rows = []
            for key, prediction in predictions.items():
                field, reference = fields[key], references[key]
                correctness = compare(prediction, reference, field)
                outcome = None
                if key in initial and method in {'crop', 'strong_field', 'small_field'}:
                    outcome = transition(initial[key], prediction, reference, field)
                evidence = record['evidence'].get(key, {})
                hint = None
                if correctness is False and prediction['status'] == 'value' and initial.get(key) == prediction:
                    if evidence.get('initial_near_rival') and not evidence.get('initial_near_target'):
                        hint = 'printed_near_rival_label'
                    elif evidence and not evidence.get('initial_ocr_boxes'):
                        hint = 'no_matching_ocr_span'
                rows.append({'id': identifier, 'source': source, 'group': request.get('group', identifier),
                             'split': split, 'field': key, 'method': method,
                             'prediction': prediction, 'reference': reference, 'correct': correctness,
                             'transition': outcome, 'audit_hint': hint, 'evidence': evidence})
            if rows:
                audit.extend(rows)
                by_source[source][method][identifier] = (rows, charged_operations(record, method, predictions))
    if not ids or gold.keys() != ids:
        raise ValueError('Gold and prediction manifests must cover the same nonempty document set.')
    report = {'prediction_sha256': checksum(args.predictions), 'gold_sha256': checksum(args.gold),
              'cpu_weight': args.cpu_weight, 'sources': {}}
    for source, methods in sorted(by_source.items()):
        summaries = {method: summarize(documents.values(), args.cpu_weight) for method, documents in methods.items()}
        if 'small' in summaries:
            plain = summaries['small']['weighted_seconds_per_document']
            for result in summaries.values():
                result['cost_relative_to_small'] = ratio(result['weighted_seconds_per_document'], plain)
        report['sources'][source] = {'split': source_splits[source], 'methods': summaries}
        if args.compare and all(method in methods for method in args.compare):
            first, second = ({identifier: rows for identifier, (rows, _) in methods[method].items()}
                             for method in args.compare)
            report['sources'][source]['paired_error_difference'] = {
                'methods': args.compare, **bootstrap_delta(first, second, args.resamples, args.seed)}
    if args.compare and not any('paired_error_difference' in result for result in report['sources'].values()):
        raise ValueError('No source contains both methods requested for comparison.')
    write_json(args.out, report)
    if args.audit:
        with atomic_text(args.audit) as file:
            for row in audit:
                dump_record(file, row)
    for source, result in report['sources'].items():
        for method, values in result['methods'].items():
            print(f"{source} / {method}: {values['accepted']}/{values['requested']} accepted, "
                  f"{values['accepted_wrong']} wrong, {values['accepted_unknown']} unknown, "
                  f"{values['review']} review")
