from dataclasses import dataclass
from statistics import mean, median
import re

from .fields import DATE, IDENTIFIER, MONEY, Field, answer, normalize
from .ocr import Box, Word, union


@dataclass(frozen=True)
class Span:
    text: str
    box: Box
    confidence: float


@dataclass(frozen=True)
class Label:
    span: Span
    start: int
    end: int
    target: bool


class Row:
    def __init__(self, words):
        self.words = sorted(words, key=lambda word: word.box[0])
        self.text = ' '.join(word.text for word in self.words)
        self.box = union(word.box for word in self.words)
        self.height = median(word.box[3] - word.box[1] for word in self.words)
        self.offsets = []
        start = 0
        for word in self.words:
            self.offsets.append((start, start + len(word.text)))
            start += len(word.text) + 1

    def span(self, start, end):
        words = [word for word, (left, right) in zip(self.words, self.offsets)
                 if left < end and start < right]
        return Span(self.text[start:end].strip(), union(word.box for word in words),
                    mean(word.confidence for word in words))

    def labels(self, field):
        tokens = list(re.finditer(r'[^\W_]+|#', self.text))
        vocabulary = [token[0].casefold() for token in tokens]
        candidates = []
        for is_target, aliases in ((True, field.labels), (False, field.rivals)):
            for alias in aliases:
                parts = re.findall(r'[^\W_]+|#', alias.casefold())
                for index in range(len(tokens) - len(parts) + 1):
                    if vocabulary[index:index + len(parts)] == parts:
                        start, end = tokens[index].start(), tokens[index + len(parts) - 1].end()
                        candidates.append((start, end, is_target))
        labels = []
        for start, end, target in sorted(candidates, key=lambda item: (item[0], -item[1], item[2])):
            if not labels or start >= labels[-1].end:
                labels.append(Label(self.span(start, end), start, end, target))
        return labels


def rows_from_words(words):
    bands = []
    # Recover rows across OCR blocks, as printers often place labels and amounts far apart.
    for word in sorted(words, key=lambda w: (w.box[1] + w.box[3], w.box[0])):
        center = (word.box[1] + word.box[3]) / 2
        height = word.box[3] - word.box[1]
        if bands and abs(center - bands[-1][0]) <= 0.50 * max(height, bands[-1][1]):
            bands[-1][2].append(word)
        else:
            bands.append((center, height, [word]))
    return [Row(group) for _, _, group in bands]


def spans(row, field, start=0, end=None):
    end = len(row.text) if end is None else end
    region = row.text[start:end]
    pattern = {'money': MONEY, 'date': DATE, 'identifier': IDENTIFIER}.get(field.kind)
    if pattern:
        bounds = [match.span() for match in pattern.finditer(region)]
    else:
        # Treat large horizontal gaps as separate cells when reading a name.
        bounds = []
        previous = None
        for word, (left, right) in zip(row.words, row.offsets):
            if right <= start or left >= end:
                continue
            if previous and word.box[0] - previous.box[2] <= 2.3 * row.height:
                bounds[-1][1] = min(end, right) - start
            else:
                bounds.append([max(start, left) - start, min(end, right) - start])
            previous = word
    result = []
    for left, right in bounds:
        text = region[left:right]
        trimmed = text.strip(' \t:;=|')
        if trimmed and normalize(trimmed, field) is not None:
            offset = len(text) - len(text.lstrip(' \t:;=|'))
            result.append(row.span(start + left + offset, start + left + offset + len(trimmed)))
    return result


def pad(box: Box, size, amount):
    return (max(0, box[0] - amount), max(0, box[1] - amount),
            min(size[0], box[2] + amount), min(size[1], box[3] + amount))


def inspect(rows, field: Field, size, initial=None):
    labels = [row.labels(field) for row in rows]
    all_values = [span for row in rows for span in spans(row, field)] if field.kind != 'name' else []
    candidates = []
    target_boxes = []
    rival_spans = []
    for index, (row, row_labels) in enumerate(zip(rows, labels)):
        for position, label in enumerate(row_labels):
            end = row_labels[position + 1].start if position + 1 < len(row_labels) else len(row.text)
            nearby = spans(row, field, label.end, end)
            same_row = bool(nearby)
            if label.target:
                target_boxes.append((label.span.box, row.height))
            if not nearby and position == len(row_labels) - 1 and index + 1 < len(rows):
                below = rows[index + 1]
                if not labels[index + 1] and 0 <= below.box[1] - row.box[3] <= 1.65 * row.height:
                    nearby = [span for span in spans(below, field)
                              if span.box[0] >= label.span.box[0] - row.height]
            for rank, span in enumerate(nearby):
                if not label.target:
                    rival_spans.append(span)
                    continue
                # Prefer a strong label, then position and OCR quality. Scores are heuristic.
                length = len(label.span.text.split())
                horizontal = max(0, span.box[0] - label.span.box[2]) / size[0]
                score = (0.68 if same_row else 0.48) + min(length, 3) * 0.06
                score += 0.12 * min(label.span.confidence, span.confidence) - 0.10 * horizontal - 0.14 * rank
                region = union((label.span.box, span.box))
                candidates.append({'value': span.text, 'value_box': span.box, 'label': label.span.text,
                                   'label_box': label.span.box, 'region': pad(region, size, round(row.height * 0.9)),
                                   'confidence': span.confidence, 'score': round(score, 6), 'source': 'label'})
    candidates.sort(key=lambda item: -item['score'])
    crop = candidates[0]['region'] if candidates else None
    if crop is None and target_boxes:
        box, height = target_boxes[0]
        crop = pad((box[0], box[1], size[0], box[3]), size, round(height * 1.65))
    if not candidates and field.key == 'date' and not target_boxes and len(all_values) == 1 and not rival_spans:
        span = all_values[0]
        candidates.append({'value': span.text, 'value_box': span.box, 'label': None, 'label_box': None,
                           'region': None, 'confidence': span.confidence, 'score': 0.56, 'source': 'unique_date'})
    if not candidates and field.header:
        for row in rows[:5]:
            options = spans(row, field)
            if not options or re.search(r'\b(receipt|invoice|tel|tax|date|cashier)\b', row.text, re.I):
                continue
            span = options[0]
            candidates.append({'value': span.text, 'value_box': span.box, 'label': None, 'label_box': None,
                               'region': None, 'confidence': span.confidence, 'score': 0.56, 'source': 'header'})
            break
    best = candidates[0] if candidates else None
    alternate = next((item for item in candidates[1:]
                      if normalize(item['value'], field) != normalize(best['value'], field)), None)
    margin = round(best['score'] - alternate['score'], 6) if alternate else None
    value = initial.get('normalized') if initial else None
    matches = [span for span in all_values if value is not None and normalize(span.text, field) == value]
    if field.kind == 'name' and initial and initial['status'] == 'value':
        parts = [re.escape(part) for part in initial['value'].split()]
        pattern = re.compile(r'(?<!\w)' + r'\s+'.join(parts) + r'(?!\w)', re.I)
        matches = [row.span(*match.span()) for row in rows for match in pattern.finditer(row.text)]
    matches_target = any(normalize(item['value'], field) == value for item in candidates
                         if item['source'] == 'label') if value is not None else None
    matches_rival = any(normalize(span.text, field) == value for span in rival_spans) if value is not None else None
    distance = min((abs((span.box[1] + span.box[3]) - (box[1] + box[3])) / (2 * size[1])
                    for span in matches for box, _ in target_boxes), default=None)
    return {'page': 1, 'crop_box': crop, 'target_label_count': len(target_boxes),
            'rival_value_count': len(rival_spans), 'candidate_count': len(candidates), 'candidate_margin': margin,
            'initial_near_target': matches_target, 'initial_near_rival': matches_rival,
            'initial_ocr_boxes': [span.box for span in matches], 'initial_ocr_confidence':
            max((span.confidence for span in matches), default=None), 'initial_target_y_distance': distance,
            'candidates': candidates}


def choose(field: Field, evidence, threshold: float) -> dict:
    candidates = evidence['candidates']
    if not candidates:
        return answer(field, reason='target_value_not_located')
    best = candidates[0]
    if evidence['candidate_margin'] is not None and evidence['candidate_margin'] < 0.07:
        return {**answer(field, best['value']), 'status': 'review', 'reason': 'competing_target_values'}
    if best['score'] < threshold:
        return {**answer(field, best['value']), 'status': 'review', 'reason': 'low_rule_score'}
    return answer(field, best['value'])
