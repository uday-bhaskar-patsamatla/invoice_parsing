"""Collect a labelled 4-bit MLX 8B comparator using the saved financial 4B phase."""

import argparse
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from docintel.data import read_page, write_json
from docintel.fields import SCHEMAS
from docintel.pipeline import run
from docintel.vlm import PROMPT_VERSION, parse_response, prompt_for


class MlxReader:
    def __init__(self, model_path, revision, max_new_tokens, max_image_pixels):
        import mlx.core as mx
        from mlx_vlm import generate, load
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config

        started = perf_counter()
        self.config = load_config(str(model_path))
        quantization = self.config.get('quantization', {})
        if quantization.get('bits') != 4 or quantization.get('group_size') != 64:
            raise ValueError('Expected the local 4-bit, group-size-64 conversion of the pinned checkpoint.')
        self.model, self.processor = load(str(model_path))
        self.processor.image_processor.max_pixels = max_image_pixels
        self.generate, self.apply_chat_template = generate, apply_chat_template
        self.mx = mx
        self.max_new_tokens = max_new_tokens
        self.metadata = {'model': str(model_path), 'source_model': 'Qwen/Qwen3-VL-8B-Instruct',
                         'revision': revision, 'backend': 'mlx-4bit', 'device': 'mlx_metal',
                         'quantization': quantization, 'mlx': importlib.metadata.version('mlx'),
                         'mlx_vlm': importlib.metadata.version('mlx-vlm'), 'prompt_version': PROMPT_VERSION,
                         'max_image_pixels': max_image_pixels, 'max_new_tokens': max_new_tokens,
                         'load_seconds': perf_counter() - started}

    def read(self, image, fields, *, crop=False):
        started = perf_counter()
        prompt = prompt_for(fields, crop)
        prepared = self.apply_chat_template(self.processor, self.config, prompt, num_images=1)
        output = self.generate(self.model, self.processor, prepared, [image], max_tokens=self.max_new_tokens,
                               temperature=0.0, repetition_penalty=1.0, verbose=False)
        predictions, error = parse_response(output.text, fields, crop=crop)
        self.mx.synchronize()
        trace = {'raw': output.text, 'prompt': prompt, 'parse_error': error, 'input_tokens': output.prompt_tokens,
                 'output_tokens': output.generation_tokens, 'device': 'mlx_metal',
                 'seconds': perf_counter() - started, 'mlx_peak_memory_gb': output.peak_memory}
        return predictions, trace

    def close(self):
        del self.model
        self.mx.clear_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('.runs/benchmarks/financial'))
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--smoke-image', type=Path)
    args = parser.parse_args()
    directory = args.run / 'checkpoints'
    config = json.loads((directory / 'lock.json').read_text(encoding='utf-8'))
    revision = config['strong_revision']
    if revision != '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b':
        raise ValueError('The 4-bit study comparator is derived from the pinned 8B release.')
    settings = (args.model.resolve(), revision, config['max_new_tokens'], config['max_image_pixels'])
    if args.smoke_image:
        reader = MlxReader(*settings)
        values, trace = reader.read(read_page(args.smoke_image), [SCHEMAS['invoice'][0]])
        write_json(args.run / '8b-mlx-smoke.json', {'predictions': values, 'model_call': trace,
                   'metadata': reader.metadata})
        print(f"MLX smoke complete in {trace['seconds']:.2f} seconds", flush=True)
        reader.close()
        return
    if any(not (directory / 'small' / f'{index}.json').is_file() for index in range(len(config['requests']))):
        raise ValueError('Complete the locked 4B phase before applying the MLX comparator.')
    checkpoints = args.run / 'mlx-capped-checkpoints'
    checkpoints.mkdir(parents=True, exist_ok=True)
    alternative_lock = checkpoints / 'lock.json'
    if not alternative_lock.is_file():
        write_json(alternative_lock, config)
    small_phase = checkpoints / 'small'
    if not small_phase.exists():
        small_phase.symlink_to(Path('..') / 'checkpoints' / 'small', target_is_directory=True)
    if small_phase.resolve() != (directory / 'small').resolve():
        raise ValueError('The MLX run must use the locked 4B phase.')
    metadata = checkpoints / 'strong' / 'metadata.json'
    if metadata.is_file():
        saved = json.loads(metadata.read_text(encoding='utf-8'))
        if saved.get('backend') != 'mlx-4bit' or saved.get('model') != str(settings[0]):
            raise ValueError('The saved strong phase used a different model or backend.')
    options = {key: value for key, value in config.items() if key not in {'requests', 'implementation', 'ocr'}}
    options.update(mode='paired', ocr='tesseract', requests=args.run / 'requests.jsonl',
                   out=args.run / 'paired-mlx-4bit.jsonl', checkpoint_dir=checkpoints)

    def reader_for_locked_phase(model, *unused):
        if model != config['strong_model']:
            raise ValueError('A new 4B invocation would change the locked pilot.')
        return MlxReader(*settings)

    with patch('docintel.vlm.QwenReader', new=reader_for_locked_phase):
        run(SimpleNamespace(**options))


if __name__ == '__main__':
    main()
