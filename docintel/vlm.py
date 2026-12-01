import json
from pathlib import Path
import re
from time import perf_counter

from .fields import answer

PROMPT_VERSION = '1'
SMALL = 'Qwen/Qwen3-VL-4B-Instruct'
STRONG = 'Qwen/Qwen3-VL-8B-Instruct'
JSON_STRING = r'"(?:[^"\\\x00-\x1f]|\\.)*"'


def prompt_for(fields, crop):
    fields = {field.key: field.description for field in fields}
    scope = ('This image is a crop. Use null for fields you cannot verify in the crop.' if crop else
             'Use {"status":"absent"} only if the page establishes the field is absent.'
             ' Use null if you cannot read the field or cannot tell.')
    return ('Read the requested fields from the document image. Match each value to its own label and context. '
            'Copy the visible value as a JSON string. Do not infer a value from a different field. '
            f'{scope} Return only one JSON object with these keys and no explanation. '
            f'Field definitions: {json.dumps(fields)}')


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate key: {key}')
        result[key] = value
    return result


def parse_response(raw, fields, *, crop=False, token_spans=()):
    try:
        data = json.loads(raw, object_pairs_hook=unique_object)
        if not isinstance(data, dict) or data.keys() - {field.key for field in fields}:
            raise ValueError('Expected only the requested field keys.')
    except ValueError as error:
        return {field.key: answer(field, reason='invalid_json') for field in fields}, str(error)
    predictions = {}
    for field in fields:
        value = data.get(field.key)
        if field.key not in data:
            prediction = answer(field, reason='missing_key')
        elif isinstance(value, str) and value.strip():
            prediction = answer(field, value.strip())
        elif value == {'status': 'absent'}:
            prediction = (answer(field, reason='crop_cannot_confirm_absence') if crop else
                          answer(field, status='absent', reason='reader_reported_absent'))
        else:
            prediction = answer(field, reason='reader_uncertain' if value is None else 'invalid_field_value')
        if prediction['status'] == 'value':
            key = re.escape(json.dumps(field.key))
            match = re.search(rf'{key}\s*:\s*({JSON_STRING})', raw)
            token_probs = [p for start, end, p in token_spans if match and start < match.end(1) - 1
                           and end > match.start(1) + 1]
            prediction['min_token_probability'] = min(token_probs, default=None)
        predictions[field.key] = prediction
    return predictions, None


class QwenReader:
    def __init__(self, model_id, revision, device, max_new_tokens, max_image_pixels=None):
        try:
            import torch
            import transformers
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as error:
            raise RuntimeError('Install requirements-vlm.txt for Qwen inference.') from error
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Run on a CUDA machine, or explicitly select --device cpu.')
        if device == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('PyTorch MPS is unavailable on this machine.')
        if device == 'mps':
            torch.mps.set_per_process_memory_fraction(1.0)
        if not Path(model_id).is_dir() and not (revision and re.fullmatch(r'[0-9a-f]{40}', revision)):
            raise ValueError('Supply a local Qwen snapshot directory or a full checkpoint commit SHA.')
        dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else (
            torch.float32 if device == 'cpu' else torch.float16)
        options = {'revision': revision, 'local_files_only': True}
        load_start = perf_counter()
        try:
            self.processor = AutoProcessor.from_pretrained(model_id, **options)
            if max_image_pixels is not None:
                size = self.processor.image_processor.size
                if max_image_pixels < size['shortest_edge']:
                    raise ValueError('Image area limit is below the processor minimum.')
                size['longest_edge'] = max_image_pixels
            placement = {} if device == 'mps' else {'device_map': {'': device}}
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_id, **options, **placement, dtype=dtype, attn_implementation='sdpa').eval()
            if device == 'mps':
                # Direct safetensors placement can crash this PyTorch MPS backend during loading.
                self.model.to(device)
        except ImportError as error:
            raise RuntimeError(f'Install the complete requirements-vlm.txt dependencies: {error}') from error
        except OSError as error:
            raise RuntimeError(f'Unable to load the local checkpoint {model_id} ({revision or "local path"}): {error}') from error
        self.model.generation_config.do_sample = False
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None
        self.model.generation_config.repetition_penalty = 1.0
        self.torch = torch
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.metadata = {'model': model_id, 'revision': getattr(self.model.config, '_commit_hash', None) or revision,
                         'device': device, 'dtype': str(dtype), 'torch': torch.__version__,
                         'transformers': transformers.__version__, 'load_seconds': perf_counter() - load_start,
                         'prompt_version': PROMPT_VERSION, 'max_new_tokens': max_new_tokens,
                         'max_image_pixels': self.processor.image_processor.size['longest_edge'],
                         'hardware': torch.cuda.get_device_name() if device == 'cuda' else None}

    def read(self, image, fields, *, crop=False):
        torch = self.torch
        started = perf_counter()
        prompt = prompt_for(fields, crop)
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
        if self.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors='pt')
        inputs.pop('token_type_ids', None)
        inputs = inputs.to(self.model.device)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                            output_scores=True, return_dict_in_generate=True)
            tokens = generated.sequences[0, inputs.input_ids.shape[1]:]
            probabilities = torch.stack([score[0].float().softmax(-1)[token]
                                         for score, token in zip(generated.scores, tokens)]).tolist()
            token_ids = tokens.tolist()
        tokenizer = self.processor.tokenizer
        decode_options = {'skip_special_tokens': True, 'clean_up_tokenization_spaces': False}
        raw = tokenizer.decode(token_ids, **decode_options)
        token_spans = []
        previous = ''
        for index, probability in enumerate(probabilities, 1):
            current = tokenizer.decode(token_ids[:index], **decode_options)
            if not current.startswith(previous):
                token_spans = []
                break  # Some Unicode byte sequences have unstable decoded prefixes.
            if len(current) > len(previous):
                token_spans.append((len(previous), len(current), probability))
            previous = current
        fields, error = parse_response(raw, fields, crop=crop, token_spans=token_spans)
        if self.device == 'cuda':
            torch.cuda.synchronize()
        elif self.device == 'mps':
            torch.mps.synchronize()
        trace = {'raw': raw, 'prompt': prompt, 'parse_error': error, 'input_tokens': inputs.input_ids.shape[1],
                 'output_tokens': len(token_ids), 'device': self.device, 'seconds': perf_counter() - started,
                 'peak_cuda_memory_bytes': torch.cuda.max_memory_allocated() if self.device == 'cuda' else None}
        return fields, trace

    def close(self):
        del self.model
        if self.device == 'cuda':
            self.torch.cuda.empty_cache()
        elif self.device == 'mps':
            self.torch.mps.empty_cache()
