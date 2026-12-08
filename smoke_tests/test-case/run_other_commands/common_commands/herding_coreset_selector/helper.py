#!/usr/bin/env python3
"""Prepare tiny local HF model + dataset slices and verify herding smoke outputs."""

import argparse
import csv
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM


def build_tiny_model(model_dir: Path) -> None:
    """Create a tiny self-contained local Hugging Face CausalLM for CPU smoke runs."""
    model_dir.mkdir(parents=True, exist_ok=True)
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "<pad>": 3, "\n": 4, "\t": 5}
    for code in range(32, 127):
        ch = chr(code)
        if ch not in vocab:
            vocab[ch] = len(vocab)

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
    )
    hf_tokenizer.save_pretrained(model_dir)

    torch.manual_seed(42)
    config = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=16384,
        bos_token_id=vocab["<bos>"],
        eos_token_id=vocab["<eos>"],
        pad_token_id=vocab["<pad>"],
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(config)
    # Suppress EOS so max_new_tokens=2 always produces 2 steps for hidden_states[1].
    model.generation_config.suppress_tokens = [vocab["<eos>"]]
    model.generation_config.do_sample = False
    model.eval()
    model.save_pretrained(model_dir)


def prepare_gpqa(repo_root: Path, target_dir: Path, num_samples: int) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    src = repo_root / "ais_bench" / "datasets" / "gpqa" / "gpqa_diamond.csv"
    dst = target_dir / "gpqa_diamond.csv"
    if src.is_file():
        with src.open("r", encoding="utf-8", newline="") as fin:
            rows = list(csv.reader(fin))
        header, body = rows[0], rows[1 : 1 + num_samples]
    else:
        header = [f"col{i}" for i in range(7)] + [
            "Question",
            "Correct Answer",
            "Incorrect Answer 1",
            "Incorrect Answer 2",
            "Incorrect Answer 3",
        ]
        body = [
            [""] * 7
            + [
                f"Sample GPQA physics question {i}: compute energy level {i + 1}?",
                f"correct_option_{i}",
                f"wrong_option_a_{i}",
                f"wrong_option_b_{i}",
                f"wrong_option_c_{i}",
            ]
            for i in range(num_samples)
        ]
    assert len(body) >= 2, f"GPQA slice too small: {len(body)}"
    with dst.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(header)
        writer.writerows(body)


def prepare_aime2025(repo_root: Path, target_dir: Path, num_samples: int) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    src = repo_root / "ais_bench" / "datasets" / "aime2025" / "aime2025.jsonl"
    dst = target_dir / "aime2025.jsonl"
    if src.is_file():
        with src.open("r", encoding="utf-8") as fin:
            lines = [line.strip() for line in fin if line.strip()][:num_samples]
    else:
        lines = [
            json.dumps(
                {
                    "question": f"Find the positive integer x such that x + {i + 1} = {2 * i + 5}.",
                    "answer": str(i + 4),
                }
            )
            for i in range(num_samples)
        ]
    assert len(lines) >= 2, f"AIME2025 slice too small: {len(lines)}"
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _check_indices(origin_idx: list, coreset_idx: list, total: int, ratio: float) -> None:
    expected_size = max(1, round(total * ratio))
    assert origin_idx == list(range(total)), f"Unexpected origin indices: {origin_idx}"
    assert len(coreset_idx) == expected_size, (
        f"Expected {expected_size} indices, got {len(coreset_idx)}"
    )
    assert len(set(coreset_idx)) == len(coreset_idx), (
        f"Duplicate indices in coreset: {coreset_idx}"
    )
    assert all(isinstance(i, int) and 0 <= i < total for i in coreset_idx), (
        f"Out-of-range indices: {coreset_idx}"
    )


def verify(work_dir: Path, model_name: str, ratio: float) -> None:
    from ais_bench.benchmark.datasets import Aime2025Dataset, GPQADataset

    # 1) Verify GPQA origin/coreset outputs and AISBench reload compatibility
    gpqa_src = work_dir / "inputs" / "gpqa" / "gpqa_diamond.csv"
    with gpqa_src.open("r", encoding="utf-8", newline="") as f:
        src_rows = list(csv.reader(f))
    src_header, src_body = src_rows[0], src_rows[1:]

    gpqa_base = work_dir / "output_run1" / "gpqa" / "herding" / model_name
    gpqa_origin_idx = json.loads(
        (gpqa_base / "origin" / "indices.json").read_text(encoding="utf-8")
    )
    gpqa_coreset_idx = json.loads(
        (gpqa_base / "coreset" / "indices.json").read_text(encoding="utf-8")
    )
    _check_indices(gpqa_origin_idx, gpqa_coreset_idx, len(src_body), ratio)

    with (gpqa_base / "origin" / "gpqa_diamond.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        origin_rows = list(csv.reader(f))
    assert origin_rows == src_rows, "GPQA origin CSV does not match input CSV"

    with (gpqa_base / "coreset" / "gpqa_diamond.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        coreset_rows = list(csv.reader(f))
    assert coreset_rows[0] == src_header, "GPQA coreset header mismatch"
    assert coreset_rows[1:] == [src_body[i] for i in gpqa_coreset_idx], (
        "GPQA coreset rows do not match indices.json"
    )

    reloaded_gpqa = GPQADataset.load(
        path=str(gpqa_base / "coreset"), name="gpqa_diamond.csv"
    )
    assert len(reloaded_gpqa) == len(gpqa_coreset_idx), (
        f"AISBench GPQADataset reload count mismatch: {len(reloaded_gpqa)} != {len(gpqa_coreset_idx)}"
    )

    gpqa_log = (work_dir / "gpqa.log").read_text(encoding="utf-8", errors="replace")
    assert "output:" in gpqa_log and "coreset" in gpqa_log, (
        "Missing expected output path line in GPQA stdout"
    )

    # 2) Verify AIME2025 origin/coreset outputs, determinism, and AISBench reload compatibility
    aime_src = work_dir / "inputs" / "aime2025" / "aime2025.jsonl"
    src_items = [
        json.loads(line)
        for line in aime_src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    aime_base_1 = work_dir / "output_run1" / "aime2025" / "herding" / model_name
    aime_base_2 = work_dir / "output_run2" / "aime2025" / "herding" / model_name
    aime_origin_idx = json.loads(
        (aime_base_1 / "origin" / "indices.json").read_text(encoding="utf-8")
    )
    aime_coreset_idx_1 = json.loads(
        (aime_base_1 / "coreset" / "indices.json").read_text(encoding="utf-8")
    )
    aime_coreset_idx_2 = json.loads(
        (aime_base_2 / "coreset" / "indices.json").read_text(encoding="utf-8")
    )
    _check_indices(aime_origin_idx, aime_coreset_idx_1, len(src_items), ratio)
    assert aime_coreset_idx_1 == aime_coreset_idx_2, (
        f"Non-deterministic coreset selection: {aime_coreset_idx_1} vs {aime_coreset_idx_2}"
    )

    origin_items = [
        json.loads(line)
        for line in (aime_base_1 / "origin" / "aime2025.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert origin_items == src_items, "AIME2025 origin JSONL does not match input JSONL"

    coreset_jsonl = aime_base_1 / "coreset" / "aime2025.jsonl"
    coreset_items = [
        json.loads(line)
        for line in coreset_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert coreset_items == [src_items[i] for i in aime_coreset_idx_1], (
        "AIME2025 coreset items do not match indices.json"
    )

    reloaded_aime = Aime2025Dataset.load(path=str(coreset_jsonl))
    assert len(reloaded_aime) == len(aime_coreset_idx_1), (
        f"AISBench Aime2025Dataset reload count mismatch: {len(reloaded_aime)} != {len(aime_coreset_idx_1)}"
    )

    aime_log = (work_dir / "aime2025_run1.log").read_text(
        encoding="utf-8", errors="replace"
    )
    assert "output:" in aime_log and "coreset" in aime_log, (
        "Missing expected output path line in AIME2025 stdout"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--repo-root", type=Path, required=True)
    p_prep.add_argument("--work-dir", type=Path, required=True)
    p_prep.add_argument("--num-samples", type=int, default=6)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--work-dir", type=Path, required=True)
    p_ver.add_argument("--model-name", required=True)
    p_ver.add_argument("--coreset-ratio", type=float, required=True)

    args = parser.parse_args()
    if args.cmd == "prepare":
        build_tiny_model(args.work_dir / "models" / "tiny_qwen2_model")
        prepare_gpqa(args.repo_root, args.work_dir / "inputs" / "gpqa", args.num_samples)
        prepare_aime2025(
            args.repo_root, args.work_dir / "inputs" / "aime2025", args.num_samples
        )
    else:
        verify(args.work_dir, args.model_name, args.coreset_ratio)


if __name__ == "__main__":
    main()
