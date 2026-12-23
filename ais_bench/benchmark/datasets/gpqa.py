import csv
import os
import random
import re

from datasets import Dataset

from ais_bench.benchmark.openicl import BaseEvaluator
from ais_bench.benchmark.registry import LOAD_DATASET, TEXT_POSTPROCESSORS
from ais_bench.benchmark.datasets.utils.datasets import get_data_path

from .base import BaseDataset


@LOAD_DATASET.register_module()
class GPQADataset(BaseDataset):

    @staticmethod
    def load(path: str, name: str, **kwargs):
        path = get_data_path(path, local_mode=True)
        cnt = 0
        data = []
        with open(os.path.join(path, name), 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter=',')
            for row in reader:
                if row[7] == 'Question':
                    continue
                cnt = cnt + 1
                question = row[7]
                # 第一个是正确选项
                options = [row[8], row[9], row[10], row[11]]
                shuffle_patterns = ['ABCD', 'BCDA', 'CDAB', 'DABC']  # 更新选项顺序
                c = shuffle_patterns[cnt % 4]
                line = {'question': question}
                ground_truth = options[0]
                for i in range(4):
                    line['ABCD'[i]] = options[ord(c[i]) - ord('A')]
                for i in range(4):
                    if line['ABCD'[i]] == ground_truth:
                        line['answer'] = 'ABCD'[i]
                        break
                data.append(line)
        dataset = Dataset.from_list(data)
        return dataset


class GPQAEvaluator(BaseEvaluator):

    def score(self, predictions, references):
        if len(predictions) != len(references):
            return {'error': 'preds and refrs have different length'}
        correct = 0
        count = 0
        details = []
        for i, j in zip(predictions, references):
            detail = {'pred': i, 'answer': j, 'correct': False}
            count += 1
            if i == j:
                correct += 1
                detail['correct'] = True
            details.append(detail)
        result = {'accuracy': 100 * correct / count, 'details': details}
        return result


@LOAD_DATASET.register_module()
class GPQASimpleEvalDataset(BaseDataset):
    """GPQA dataset compatible with simple-eval."""

    @staticmethod
    def load(path: str, name: str):
        path = get_data_path(path, local_mode=True)
        n_repeats = 4
        data = []
        with open(os.path.join(path, name), 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter=',')
            for row in reader:
                if row[7] == 'Question':
                    continue
                question = row[7]
                # 第一个是正确选项
                options = [row[8], row[9], row[10], row[11]]
                line = {'question': question}
                line['answer'] = 'A'
                line['options'] = options
                data.append(line)

        data_list = data * n_repeats
        rng = random.Random(0)
        data_list = [
            data | {
                'permutation': rng.sample(range(4), 4)
            } for data in data_list
        ]
        for entry in data_list:
            options = entry['options']
            correct_options = [options[i] for i in entry['permutation']]
            for i in range(4):
                entry['ABCD'[i]] = correct_options[i]
            correct_index = entry['permutation'].index(0)
            correct_answer = 'ABCD'[correct_index]
            entry['options'] = correct_options
            entry['answer'] = correct_answer

        dataset = Dataset.from_list(data_list)
        return dataset


@TEXT_POSTPROCESSORS.register_module()
def GPQA_Simple_Eval_postprocess(text: str) -> str | None:
    """Extract the last GPQA choice from a CoT reply.

    Prefer the last explicit ``Answer: X`` / ``Answer: $X$`` marker. When the
    model never emits that marker but states the pick on its own line before the
    explanation (e.g. ``**D**``, ``# B``, ``C``), fall back to that standalone
    option letter. A line qualifies only if, after peeling common markdown /
    punctuation wrappers, it reduces to exactly one letter in A-D, so inline
    scattered letters in prose and multi-select or conflicting picks are not
    guessed.
    """
    # 1) Prefer the last explicit "Answer: X" / "Answer: $X$" marker.
    answer_matches = re.findall(r'(?i)answer\s*:\s*\$?([A-D])\$?', text)
    if answer_matches:
        return answer_matches[-1].upper()
    # 2) Fallback: a single option letter occupying its own line, allowing
    #    common markdown wrappers (**D**, # B, (C), "D.). A line qualifies only
    #    if, after peeling wrappers, it reduces to exactly one letter in A-D.
    #    Collect every such line; if the picks disagree the reply is ambiguous
    #    (multi-select / conflicting) and we do not guess.
    picks: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        core = re.sub(r'^[#*\-+>\s("\'`]+|[\s."\')`]+$', '', stripped).strip('*')
        if len(core) == 1 and core.upper() in 'ABCD':
            picks.append(core.upper())
    if picks and len(set(picks)) == 1:
        return picks[-1]
    return None
