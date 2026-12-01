from dataclasses import dataclass
import csv
from io import BytesIO, StringIO
import re
import shutil
import subprocess
import sys

from PIL import Image

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Word:
    text: str
    box: Box
    confidence: float


def union(boxes) -> Box:
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def png(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


def read_tesseract(image: Image.Image) -> list[Word]:
    call = subprocess.run(['tesseract', 'stdin', 'stdout', '-l', 'eng', '--psm', '11', 'tsv'],
                          input=png(image), capture_output=True, timeout=120)
    if call.returncode:
        raise RuntimeError(call.stderr.decode(errors='replace').strip())
    words = []
    for row in csv.DictReader(StringIO(call.stdout.decode()), delimiter='\t'):
        if row['level'] != '5' or not row['text'].strip():
            continue
        x, y, w, h = (int(row[k]) for k in ('left', 'top', 'width', 'height'))
        words.append(Word(row['text'].strip(), (x, y, x + w, y + h), float(row['conf']) / 100))
    return words


def read_vision(image: Image.Image) -> list[Word]:
    try:
        import Vision
        from Foundation import NSData
    except ImportError as error:
        raise RuntimeError('Apple Vision requires the macOS dependencies in requirements.txt.') from error

    content = png(image)
    data = NSData.dataWithBytes_length_(content, len(content))
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(['en-US'])
    request.setUsesLanguageCorrection_(False)
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, {})
    ok, error = handler.performRequests_error_([request], None)
    if not ok:
        detail = str(error) if error else 'macOS did not return OCR results. Try outside the sandbox or use Tesseract.'
        raise RuntimeError(f'Apple Vision failed: {detail}')
    words = []
    for line in request.results():
        candidate = line.topCandidates_(1)[0]
        content = candidate.string()
        for match in re.finditer(r'\S+', content):
            # Foundation ranges use UTF-16 code units.
            start = len(content[:match.start()].encode('utf-16-le')) // 2
            length = len(match[0].encode('utf-16-le')) // 2
            observation, _ = candidate.boundingBoxForRange_error_((start, length), None)
            if observation is None:
                continue
            bounds = observation.boundingBox()
            x, y = bounds.origin
            w, h = bounds.size
            # Vision starts at bottom left. All downstream boxes start at top left.
            box = (round(x * image.width), round((1 - y - h) * image.height),
                   round((x + w) * image.width), round((1 - y) * image.height))
            words.append(Word(match[0], box, float(candidate.confidence())))
    return words


def resolve_backend(name: str) -> str:
    if name == 'auto':
        name = 'tesseract' if shutil.which('tesseract') else 'vision' if sys.platform == 'darwin' else 'tesseract'
    if name == 'tesseract' and not shutil.which('tesseract'):
        raise RuntimeError('Tesseract is missing. Install it with English language data or select --ocr vision on macOS.')
    if name == 'vision' and sys.platform != 'darwin':
        raise RuntimeError('Apple Vision is available only on macOS.')
    return name


def backend_version(name: str) -> str:
    if name == 'tesseract':
        return subprocess.run(['tesseract', '--version'], check=True, capture_output=True,
                              text=True, timeout=10).stdout.splitlines()[0]
    from platform import mac_ver
    return f'Apple Vision (macOS {mac_ver()[0]})'
