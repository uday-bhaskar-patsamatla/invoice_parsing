import argparse
from pathlib import Path
import subprocess
import sys

from .data import stage_sroie, stage_vrdu, validate_splits
from .demo import make_demo
from .evaluate import evaluate
from .fields import SCHEMAS
from .pipeline import run
from .vlm import SMALL, STRONG


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer.')
    return number


def unit_interval(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError('Expected a number between zero and one.')
    return number


def main():
    parser = argparse.ArgumentParser(prog='python -m docintel', description='Document field extraction baselines')
    commands = parser.add_subparsers(dest='command', required=True)
    for dataset, stage in (('sroie', stage_sroie), ('vrdu', stage_vrdu)):
        command = commands.add_parser(f'stage-{dataset}', help=f'Build blind requests from a local {dataset.upper()} release')
        command.set_defaults(function=stage)
        command.add_argument('--root', type=Path, required=True)
        command.add_argument('--out', type=Path, required=True)
        command.add_argument('--release', required=True, help='Release ID or pinned repository commit')
        command.add_argument('--part', choices=('train', 'valid', 'test'), default='train')
        command.add_argument('--limit', type=positive_integer)
        command.add_argument('--seed', type=int, default=2026)
        if dataset == 'vrdu':
            command.add_argument('--schema', choices=('vrdu_ad_buy', 'registration'), required=True)
            command.add_argument('--split-file', type=Path, required=True)
            command.add_argument('--invoice-ids', type=Path, help='Screened VRDU ad-buy filenames, one per line')
            command.add_argument('--eligible-ids', type=Path, help='Screened VRDU registration filenames, one per line')
            command.add_argument('--dpi', type=positive_integer, default=200)

    command = commands.add_parser('demo', help='Generate the 24-page label-swap smoke dataset')
    command.add_argument('--out', type=Path, required=True)
    command.set_defaults(function=make_demo)

    command = commands.add_parser('validate-splits', help='Check requested documents and groups across manifests')
    command.add_argument('requests', type=Path, nargs='+')
    command.set_defaults(function=validate_splits)

    command = commands.add_parser('run', help='Extract fields using OCR, a Qwen reader or paired actions')
    inputs = command.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--image', type=Path, help='A single image or one-page PDF')
    inputs.add_argument('--requests', type=Path, help='Blind JSONL request manifest')
    command.add_argument('--schema', choices=SCHEMAS, help='Field schema for --image')
    command.add_argument('--out', type=Path, help='Write one JSONL record per document', required=True)
    command.add_argument('--mode', choices=('ocr', 'vlm', 'strong', 'paired'), default='ocr')
    command.add_argument('--ocr', choices=('auto', 'tesseract', 'vision'), default='auto')
    command.add_argument('--ocr-threshold', type=unit_interval, default=0.55)
    command.add_argument('--dpi', type=positive_integer, default=200)
    command.add_argument('--device', choices=('cpu', 'cuda', 'mps'), default='cuda')
    command.add_argument('--small-model', default=SMALL)
    command.add_argument('--small-revision')
    command.add_argument('--strong-model', default=STRONG)
    command.add_argument('--strong-revision')
    command.add_argument('--max-new-tokens', type=positive_integer, default=256)
    command.add_argument('--max-image-pixels', type=positive_integer, help='Cap the processed image area for both vision readers')
    command.add_argument('--control', action='store_true', help='Include the small-reader single-field full-page control')
    command.add_argument('--checkpoint-dir', type=Path, help='Save each paired reader phase and resume an interrupted run')
    command.set_defaults(function=run)

    command = commands.add_parser('score', help='Join prediction logs with reference labels and report metrics')
    for option in ('predictions', 'gold', 'out', 'audit'):
        command.add_argument(f'--{option}', type=Path, required=option != 'audit')
    command.add_argument('--cpu-weight', type=unit_interval, default=0.05)
    command.add_argument('--compare', nargs=2, metavar=('METHOD_A', 'METHOD_B'))
    command.add_argument('--resamples', type=positive_integer, default=2000)
    command.add_argument('--seed', type=int, default=2026)
    command.set_defaults(function=evaluate)

    args = parser.parse_args()
    if args.command == 'run':
        if bool(args.image) != bool(args.schema):
            parser.error('--schema is required with --image and cannot be used with --requests.')
        if args.control and args.mode != 'paired':
            parser.error('--control requires --mode paired.')
        if args.checkpoint_dir and args.mode != 'paired':
            parser.error('--checkpoint-dir requires --mode paired.')
    try:
        args.function(args)
    except (KeyError, ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
