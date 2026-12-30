import ast
import hashlib
import json
import os
import stat
import string
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from datasets import Dataset
from PIL import Image, UnidentifiedImageError

from ais_bench.benchmark.openicl import BaseEvaluator
from ais_bench.benchmark.registry import LOAD_DATASET
from ais_bench.benchmark.utils.logging import AISLogger
from ais_bench.benchmark.datasets.utils.datasets import get_data_path, toliststr, get_content_str
from ais_bench.benchmark.datasets import dump_image, split_MMMU, build_choices, can_infer

from .base import BaseDataset

logger = AISLogger()
IMAGE_MAP_LEN = 64
ANSWER_STR_LEN = 7
# The official vision sample validation_Accounting_29 is a JPEG-compatible MPO.
# Keep all bytes and expose its primary JPEG to clients that infer MIME from the suffix.
IMAGE_SUFFIXES = {
    'JPEG': '.jpg', 'MPO': '.jpg', 'PNG': '.png', 'WEBP': '.webp', 'GIF': '.gif', 'BMP': '.bmp',
}


def _image_path(image, cache):
    # Ignore paths embedded in the dataset. Derive the cache key from the original bytes.
    data = image.get('bytes') if image else None
    if not data:
        raise ValueError('MMMU-Pro requires embedded image bytes')
    try:
        with Image.open(BytesIO(data)) as img:
            suffix = IMAGE_SUFFIXES.get(img.format)
            if suffix is None:
                raise ValueError(f'Unsupported MMMU-Pro image format: {img.format}')
    except UnidentifiedImageError as exc:
        raise ValueError('Unrecognized MMMU-Pro image format') from exc
    path = cache / (hashlib.sha256(data).hexdigest() + suffix)
    try:
        cached = path.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(cached.st_mode):
            raise ValueError(f'MMMU-Pro image cache entry is not a regular file: {path}')
        if cached.st_size == len(data):
            return str(path)

    # Publish missing or repaired images atomically for concurrent readers.
    tmp = NamedTemporaryFile(dir=cache, delete=False)
    try:
        with tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return str(path)


def _parquet_rows(shard):
    import pyarrow.parquet as pq

    with pq.ParquetFile(shard) as parquet:
        if parquet.metadata.num_rows == 0:
            raise ValueError(f'Empty MMMU-Pro test shard: {shard}')
        for batch in parquet.iter_batches(batch_size=32):
            yield from batch.to_pylist()


def _parquet_samples(directory, vision, image_cache_dir):
    """Adapt the official embedded-image records to the existing prompt builders."""
    shards = sorted(directory.glob('test-*.parquet'))
    count = len(shards)
    expected = [f'test-{i:05d}-of-{count:05d}.parquet' for i in range(count)]
    if not shards or [p.name for p in shards] != expected:
        raise ValueError(f'Incomplete MMMU-Pro test shards in {directory}')
    cache = Path(image_cache_dir).expanduser().absolute() if image_cache_dir else directory / 'images'
    cache.mkdir(parents=True, exist_ok=True)
    seen = set()
    for shard in shards:
        logger.info(f'Loading MMMU-Pro from {shard}')
        for row in _parquet_rows(shard):
            sample_id = row['id']
            if sample_id in seen:
                raise ValueError(f'Duplicate MMMU-Pro id: {sample_id}')
            seen.add(sample_id)
            options = ast.literal_eval(row['options'])
            if (not isinstance(options, list) or not 2 <= len(options) <= 12
                    or not all(isinstance(opt, str) for opt in options)):
                raise ValueError(f'Invalid MMMU-Pro options for {sample_id}')
            choices = dict(zip(string.ascii_uppercase, options))
            if row['answer'] not in choices:
                raise ValueError(f'Invalid MMMU-Pro answer for {sample_id}')
            line = dict(choices, question=row.get('question'), answer=row['answer'],
                        category=row['subject'], id=sample_id)
            if vision:
                images = [row['image']]
            else:
                images = [row.get(f'image_{i}') for i in range(1, 8)]
                while images and images[-1] is None:
                    images.pop()
                if not images:
                    raise ValueError(f'Missing MMMU-Pro images for {sample_id}')
            yield line, [_image_path(image, cache) for image in images]


def _resolve_tsv_images(data, vision):
    """Resolve each image reference once, independent of TSV row order."""
    image_map = {}
    for key, image in zip(data['index'], data['image']):
        if key in image_map and image_map[key] != image:
            raise ValueError(f'Conflicting MMMU-Pro TSV images for index {key}')
        image_map[key] = image

    resolved = {}
    for key, image in image_map.items():
        if key in resolved:
            continue
        chain = {key}
        while len(image) <= IMAGE_MAP_LEN:
            if image in chain:
                raise ValueError(f'Cyclic MMMU-Pro TSV image reference at index {image}')
            if image in resolved:
                image = resolved[image]
                break
            if image not in image_map:
                # The standard split also accepts short inline values.
                if vision:
                    raise ValueError(f'Missing MMMU-Pro TSV image index {image} referenced from {key}')
                break
            chain.add(image)
            image = image_map[image]
        for index in chain:
            resolved[index] = image
    return resolved


def _samples(path, vision=False, image_cache_dir=None):
    """Prefer the requested official split. Only fall back when its directory is absent."""
    path = Path(get_data_path(path))
    if path.is_dir():
        directory = path / ('vision' if vision else 'standard (10 options)')
        if directory.exists():
            yield from _parquet_samples(directory, vision, image_cache_dir)
            return
        path = path / ('MMMU_Pro_V.tsv' if vision else 'MMMU_Pro_10c.tsv')

    # Keep existing TSV deployments and explicit file paths usable.
    logger.info(f'Loading legacy MMMU-Pro TSV from {path}')
    image_root = path.parent / ('MMMU_Pro_vision_images' if vision else 'MMMU_Pro_options10_images')
    try:
        # Short image values reference an index. Preserve leading zeros on both sides.
        data = pd.read_csv(str(path), sep='\t', dtype={'index': str, 'image': str})
    except Exception as exc:
        if not vision and not path.exists():
            raise FileNotFoundError(path) from exc
        raise
    if 'image' in data:
        data = data[~pd.isna(data['image'])].copy()
        image_map = _resolve_tsv_images(data, vision)
        images = [toliststr(image_map[k]) for k in data['index']]
        data['image'] = [x[0] if len(x) == 1 else x for x in images]
    if 'image_path' in data:
        paths = [toliststr(x) for x in data['image_path']]
        data['image_path'] = [x[0] if len(x) == 1 else x for x in paths]
    for _, line in data.iterrows():
        yield line, dump_image(line, str(image_root))


@LOAD_DATASET.register_module()
class MMMUProOptions10Dataset(BaseDataset):

    @staticmethod
    def load(path, is_cot=False, image_cache_dir=None):
        dataset = []
        for line, tgt_path in _samples(path, image_cache_dir=image_cache_dir):
            options = build_choices(line)
            options_prompt = 'Options:\n'
            for key, item in options.items():
                options_prompt += f'{key}. {item}\n'
            
            hint = line['hint'] if ('hint' in line and not pd.isna(line['hint'])) else None
            # get text prompt 
            prompt = ''
            if hint is not None:
                prompt += f'Hint: {hint}\n'
            prompt += f'Question: {line["question"]}\n'
            if len(options):
                prompt += options_prompt
                if is_cot:
                    prompt += (
                        "Answer the following multiple-choice question. The last line of your response should be of "
                        "the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the options. "
                        "Think step by step before answering. "
                    )
                else:
                    prompt += "Answer directly with the option letter from the given choices. "
            # add image info
            msgs = []
            if isinstance(tgt_path, list):
                msgs.extend([dict(type='image_url', image_url=p) for p in tgt_path])
            else:
                msgs = [dict(type='image_url', image_url=tgt_path)]
            msgs.append(dict(type='text', text=prompt))
            # split image text in order
            msgs = split_MMMU(msgs)
            content = get_content_str(msgs)
            sample = dict(content=content, answer=json.dumps([options, line['answer'], line['category']]))
            if 'id' in line:
                sample['id'] = line['id']
            dataset.append(sample)
        return Dataset.from_list(dataset)


@LOAD_DATASET.register_module()
class MMMUProVisionDataset(BaseDataset):

    @staticmethod
    def load(path, is_cot=False, image_cache_dir=None):
        dataset = []
        for line, tgt_path in _samples(path, vision=True, image_cache_dir=image_cache_dir):
            question = 'Answer the following multiple-choice question in the image. '
            if is_cot:
                question += (
                    "The last line of your response should be of the following format: 'Answer: $LETTER' "
                    "(without quotes) where LETTER is one of the options. Think step by step before answering. "
                )
            else:
                question += "Answer directly with the option letter from the given choices. "
            # add image info
            msgs = []
            if isinstance(tgt_path, list):
                msgs.extend([dict(type='image_url', image_url=tgt_path[0])])
            else:
                msgs = [dict(type='image_url', image_url=tgt_path)]
            msgs.append(dict(type='text', text=question))
            # split image text in order
            msgs = split_MMMU(msgs)
            content = get_content_str(msgs)
            choices = build_choices(line)
            sample = dict(content=content, answer=json.dumps([choices, line['answer'], line['category']]))
            if 'id' in line:
                sample['id'] = line['id']
            dataset.append(sample)
        return Dataset.from_list(dataset)


class MMMUProEvaluator(BaseEvaluator):
    def score(self, predictions, references):
        overall_key = 'Overall'
        result, overall = {}, {overall_key:[]}
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different '
                'length'
            }
        details = []
        special_characters = ['<|im_end|>']
        for pred, refer in zip(predictions, references):
            detail = {'pred': pred, 'answer': refer, 'correct': False}
            for char in special_characters:
                if char in pred:
                    pred = pred.replace(char, '')
            choices, answer, category = json.loads(refer)
            infer_res = can_infer(pred, choices)
            
            score = 1 if infer_res == answer else 0
            if score == 1:
                detail['correct'] = True
            details.append(detail)
            overall[overall_key].append(score)
            result.setdefault(category, []).append(score)
        for key in result:
            result[key] = 100 * sum(result[key]) / len(result[key])
        overall[overall_key] = 100 * sum(overall[overall_key]) / len(overall[overall_key])
        sorted_items = sorted(result.items())
        result = dict(sorted_items)
        overall.update(result)
        overall['details'] = details
        return overall

def cot_postproc(response):
    lines = response.strip().split('\n')
    lines = [x.strip() for x in lines]
    cands = [x for x in lines if x.startswith('Answer:')]
    if len(cands) == 1:
        counter = defaultdict(lambda: 0)
        for ch in cands[0]:
            if ch in string.ascii_uppercase:
                counter[ch] += 1
        if len(counter) == 1:
            return list(counter.keys())[0]
        else:
            return cands[0][ANSWER_STR_LEN:]
    return response
    
class MMMUProCotEvaluator(BaseEvaluator):
    def score(self, predictions, references):
        overall_key = 'Overall'
        result, overall = {}, {overall_key:[]}
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different '
                'length'
            }
        details = []
        special_characters = ['<|im_end|>']
        for pred, refer in zip(predictions, references):
            detail = {'pred': pred, 'answer': refer, 'correct': False}
            for char in special_characters:
                if char in pred:
                    pred = pred.replace(char, '')
            pred = cot_postproc(pred)
            choices, answer, category = json.loads(refer)
            infer_res = can_infer(pred, choices)
            
            score = 1 if infer_res == answer else 0
            if score == 1:
                detail['correct'] = True
            details.append(detail)
            overall[overall_key].append(score)
            result.setdefault(category, []).append(score)
        for key in result:
            result[key] = 100 * sum(result[key]) / len(result[key])
        overall[overall_key] = 100 * sum(overall[overall_key]) / len(overall[overall_key])
        sorted_items = sorted(result.items())
        result = dict(sorted_items)
        overall.update(result)
        overall['details'] = details
        return overall