"""Experiment suite runner for Prompt2JSON-LoRA.

Supports running individual experiments or the full controlled matrix, skipping already-completed
experiments when --resume is passed. Writes outputs/summary_results.json after every run.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_gen import SYSTEM_INSTRUCTION
from src.engine import load_jsonl, run_prompting_baseline, train_one_experiment


def collect_summaries(out_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(out_dir.glob("*/result.json")):
        with p.open("r", encoding="utf-8") as f:
            rows.append(json.load(f))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment_config.yaml"))
    parser.add_argument("--only", nargs="*", default=None, help="Run only named experiments")
    parser.add_argument("--resume", action="store_true", help="Skip experiments with existing result.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proj = cfg["project"]
    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    data_dir = ROOT / cfg["data"]["output_dir"]
    out_dir = ROOT / ecfg["outputs_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    train_records = load_jsonl(data_dir / "train.jsonl")
    val_records = load_jsonl(data_dir / "val.jsonl")
    test_id_records = load_jsonl(data_dir / "test_id.jsonl")
    test_ood_records = load_jsonl(data_dir / "test_ood.jsonl")

    epochs = args.epochs if args.epochs is not None else int(tcfg["epochs"])
    shared = dict(
        base_model_name=proj["model_name"],
        train_records=train_records,
        val_records=val_records,
        test_id_records=test_id_records,
        test_ood_records=test_ood_records,
        system_instruction=SYSTEM_INSTRUCTION,
        output_dir=out_dir,
        seed=int(proj["seed"]),
        epochs=epochs,
        micro_batch_size=int(tcfg["micro_batch_size"]),
        grad_accum_steps=int(tcfg["grad_accum_steps"]),
        warmup_ratio=float(tcfg["warmup_ratio"]),
        weight_decay=float(tcfg["weight_decay"]),
        max_grad_norm=float(tcfg["max_grad_norm"]),
        max_seq_len=int(proj["max_seq_len"]),
        max_new_tokens=int(proj["max_new_tokens"]),
        num_threads=int(tcfg["num_threads"]),
        eval_gen_batch_size=args.eval_batch_size,
    )

    pt_cfg = tcfg["prompt_tuning"]
    lp_cfg = tcfg["lora_primary"]
    hy_cfg = tcfg["prompt_plus_lora"]
    ab_cfg = tcfg["ablations"]

    experiments: list[tuple[str, Any]] = [
        (
            "01_zero_shot",
            lambda: run_prompting_baseline(
                "01_zero_shot", proj["model_name"], train_records, test_id_records, test_ood_records,
                SYSTEM_INSTRUCTION, out_dir, few_shot_k=0, seed=int(proj["seed"]),
                max_new_tokens=int(proj["max_new_tokens"]), num_threads=int(tcfg["num_threads"]),
                eval_gen_batch_size=args.eval_batch_size,
            ),
        ),
        (
            "02_few_shot_3",
            lambda: run_prompting_baseline(
                "02_few_shot_3", proj["model_name"], train_records, test_id_records, test_ood_records,
                SYSTEM_INSTRUCTION, out_dir, few_shot_k=int(ecfg["few_shot_k"]), seed=int(proj["seed"]),
                max_new_tokens=int(proj["max_new_tokens"]), num_threads=int(tcfg["num_threads"]),
                eval_gen_batch_size=args.eval_batch_size,
            ),
        ),
        (
            "03_prompt_tuning",
            lambda: train_one_experiment(
                "03_prompt_tuning", "prompt_tuning",
                learning_rate=float(pt_cfg["learning_rate"]),
                num_virtual_tokens=int(pt_cfg["num_virtual_tokens"]),
                init_text=pt_cfg["init_text"],
                **shared,
            ),
        ),
        (
            "04_lora_r8_all",
            lambda: train_one_experiment(
                "04_lora_r8_all", "lora",
                learning_rate=float(lp_cfg["learning_rate"]),
                lora_r=int(lp_cfg["r"]),
                lora_alpha=int(lp_cfg["lora_alpha"]),
                lora_dropout=float(lp_cfg["lora_dropout"]),
                target_modules=list(lp_cfg["target_modules"]),
                **shared,
            ),
        ),
        (
            "05_prompt_plus_lora",
            lambda: train_one_experiment(
                "05_prompt_plus_lora", "prompt_plus_lora",
                learning_rate=float(hy_cfg["lora_lr"]),
                prompt_lr=float(hy_cfg["prompt_lr"]),
                lora_r=int(hy_cfg["r"]),
                lora_alpha=int(hy_cfg["lora_alpha"]),
                lora_dropout=float(hy_cfg["lora_dropout"]),
                target_modules=list(hy_cfg["target_modules"]),
                num_virtual_tokens=int(hy_cfg["num_virtual_tokens"]),
                init_text=pt_cfg["init_text"],
                **shared,
            ),
        ),
        (
            "06_lora_r4_all",
            lambda: train_one_experiment(
                "06_lora_r4_all", "lora",
                learning_rate=float(lp_cfg["learning_rate"]),
                lora_r=4,
                lora_alpha=8,
                lora_dropout=float(lp_cfg["lora_dropout"]),
                target_modules=list(lp_cfg["target_modules"]),
                **shared,
            ),
        ),
        (
            "07_lora_r16_all",
            lambda: train_one_experiment(
                "07_lora_r16_all", "lora",
                learning_rate=float(lp_cfg["learning_rate"]),
                lora_r=16,
                lora_alpha=32,
                lora_dropout=float(lp_cfg["lora_dropout"]),
                target_modules=list(lp_cfg["target_modules"]),
                **shared,
            ),
        ),
        (
            "08_lora_r8_attn_qv",
            lambda: train_one_experiment(
                "08_lora_r8_attn_qv", "lora",
                learning_rate=float(lp_cfg["learning_rate"]),
                lora_r=8,
                lora_alpha=16,
                lora_dropout=float(lp_cfg["lora_dropout"]),
                target_modules=list(ab_cfg["target_sets"]["attn_qv"]),
                **shared,
            ),
        ),
        (
            "09_lora_r8_attn_qkvo",
            lambda: train_one_experiment(
                "09_lora_r8_attn_qkvo", "lora",
                learning_rate=float(lp_cfg["learning_rate"]),
                lora_r=8,
                lora_alpha=16,
                lora_dropout=float(lp_cfg["lora_dropout"]),
                target_modules=list(ab_cfg["target_sets"]["attn_qkvo"]),
                **shared,
            ),
        ),
        (
            "10_lora_r8_unmasked",
            lambda: train_one_experiment(
                "10_lora_r8_unmasked", "lora",
                learning_rate=float(lp_cfg["learning_rate"]),
                lora_r=8,
                lora_alpha=16,
                lora_dropout=float(lp_cfg["lora_dropout"]),
                target_modules=list(lp_cfg["target_modules"]),
                completion_only=False,
                **shared,
            ),
        ),
    ]

    for name, fn in experiments:
        if args.only is not None and name not in args.only:
            continue
        res_file = out_dir / name / "result.json"
        if args.resume and res_file.exists():
            print(f"[SKIP] {name} (already complete)")
            continue
        fn()
        gc.collect()

    summary = collect_summaries(out_dir)
    with (out_dir / "summary_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary for {len(summary)} experiments -> {out_dir / 'summary_results.json'}")


if __name__ == "__main__":
    main()

