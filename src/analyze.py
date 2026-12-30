"""Statistical analysis, error taxonomy, and qualitative comparison for Prompt2JSON-LoRA."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import bootstrap_ci, mcnemar_test, paired_f1_bootstrap


def load_preds(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "experiment_config.yaml").read_text(encoding="utf-8"))
    out_dir = ROOT / cfg["evaluation"]["outputs_dir"]
    n_boot = int(cfg["evaluation"]["bootstrap_resamples"])
    seed = int(cfg["project"]["seed"])

    summary_path = out_dir / "summary_results.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    by_name = {r["exp_name"]: r for r in summary}

    # 1. Per-experiment Bootstrap 95% CIs on Exact Match & Schema Compliance (ID & OOD)
    ci_report: dict[str, Any] = {}
    preds_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for exp_name in sorted(by_name.keys()):
        ci_report[exp_name] = {}
        preds_cache[exp_name] = {}
        for split in ("test_id", "test_ood"):
            p = out_dir / exp_name / f"preds_{split}.jsonl"
            if not p.exists():
                continue
            rows = load_preds(p)
            preds_cache[exp_name][split] = rows
            em_vec = [r["metrics"]["exact_match"] for r in rows]
            sc_vec = [r["metrics"]["schema_compliant"] for r in rows]
            jv_vec = [r["metrics"]["json_valid"] for r in rows]
            ci_report[exp_name][split] = {
                "exact_match": dict(zip(["mean", "lo", "hi"], bootstrap_ci(em_vec, n_resamples=n_boot, seed=seed))),
                "schema_compliant": dict(zip(["mean", "lo", "hi"], bootstrap_ci(sc_vec, n_resamples=n_boot, seed=seed))),
                "json_valid": dict(zip(["mean", "lo", "hi"], bootstrap_ci(jv_vec, n_resamples=n_boot, seed=seed))),
            }

    # 2. Paired McNemar's tests & Paired F1 Bootstrap CIs (key comparisons)
    pairs = [
        ("01_zero_shot", "04_lora_r8_all"),
        ("02_few_shot_3", "04_lora_r8_all"),
        ("03_prompt_tuning", "04_lora_r8_all"),
        ("04_lora_r8_all", "05_prompt_plus_lora"),
        ("03_prompt_tuning", "05_prompt_plus_lora"),
        ("06_lora_r4_all", "04_lora_r8_all"),
        ("04_lora_r8_all", "07_lora_r16_all"),
        ("08_lora_r8_attn_qv", "04_lora_r8_all"),
        ("09_lora_r8_attn_qkvo", "04_lora_r8_all"),
        ("10_lora_r8_unmasked", "04_lora_r8_all"),
        ("01_zero_shot", "03_prompt_tuning"),
    ]
    pairwise: list[dict[str, Any]] = []
    for a, b in pairs:
        if a not in preds_cache or b not in preds_cache:
            continue
        entry: dict[str, Any] = {"a": a, "b": b}
        for split in ("test_id", "test_ood"):
            ra = preds_cache[a].get(split)
            rb = preds_cache[b].get(split)
            if not ra or not rb:
                continue
            em_a = [x["metrics"]["exact_match"] for x in ra]
            em_b = [x["metrics"]["exact_match"] for x in rb]
            mc = mcnemar_test(em_a, em_b)
            f1_b = paired_f1_bootstrap([x["metrics"] for x in ra], [x["metrics"] for x in rb], n_resamples=n_boot, seed=seed)
            entry[split] = {
                "delta_em_pp": round(100.0 * (sum(em_b) - sum(em_a)) / len(em_a), 2),
                "mcnemar": mc,
                "paired_f1": f1_b,
            }
        pairwise.append(entry)

    # 3. Generalization gap (ID -> OOD)
    gen_gaps: dict[str, Any] = {}
    for exp_name, r in by_name.items():
        id_em = r["test_id"]["exact_match_pct"]
        ood_em = r["test_ood"]["exact_match_pct"]
        id_f1 = r["test_id"]["field_f1_pct"]
        ood_f1 = r["test_ood"]["field_f1_pct"]
        gen_gaps[exp_name] = {
            "em_gap_pp": round(ood_em - id_em, 2),
            "f1_gap_pp": round(ood_f1 - id_f1, 2),
            "id_em": id_em,
            "ood_em": ood_em,
            "id_f1": id_f1,
            "ood_f1": ood_f1,
        }

    # 4. Qualitative error samples from primary LoRA (test_ood) & cross-method examples
    qual_cases: list[dict[str, Any]] = []
    if "04_lora_r8_all" in preds_cache and "test_ood" in preds_cache["04_lora_r8_all"]:
        ood_lora = preds_cache["04_lora_r8_all"]["test_ood"]
        ood_pt = preds_cache.get("03_prompt_tuning", {}).get("test_ood", [])
        ood_zs = preds_cache.get("01_zero_shot", {}).get("test_ood", [])
        ood_hy = preds_cache.get("05_prompt_plus_lora", {}).get("test_ood", [])

        # Pick 1 success where LoRA beats Prompt Tuning & Zero-Shot, and up to 3 failures of LoRA
        success_picked = False
        err_types_seen: set[str] = set()
        for i, row in enumerate(ood_lora):
            pt_ok = ood_pt[i]["metrics"]["exact_match"] if i < len(ood_pt) else -1
            zs_ok = ood_zs[i]["metrics"]["exact_match"] if i < len(ood_zs) else -1
            if not success_picked and row["metrics"]["exact_match"] == 1 and pt_ok == 0 and zs_ok == 0:
                qual_cases.append(
                    {
                        "category": "LoRA Success (vs. PT & ZS Failure)",
                        "id": row["id"],
                        "domain": row["domain"],
                        "prompt": row["user_prompt"],
                        "gold": row["target_json"],
                        "zero_shot": ood_zs[i]["raw_prediction"][:220] if i < len(ood_zs) else "",
                        "prompt_tuning": ood_pt[i]["raw_prediction"][:220] if i < len(ood_pt) else "",
                        "lora": row["raw_prediction"][:280],
                        "hybrid": ood_hy[i]["raw_prediction"][:280] if i < len(ood_hy) else "",
                        "lora_error": row["metrics"]["error_type"],
                    }
                )
                success_picked = True
            elif row["metrics"]["exact_match"] == 0 and row["metrics"]["error_type"] not in err_types_seen and len(qual_cases) < 5:
                err_types_seen.add(row["metrics"]["error_type"])
                qual_cases.append(
                    {
                        "category": f"LoRA Error: {row['metrics']['error_type']}",
                        "id": row["id"],
                        "domain": row["domain"],
                        "prompt": row["user_prompt"],
                        "gold": row["target_json"],
                        "zero_shot": ood_zs[i]["raw_prediction"][:220] if i < len(ood_zs) else "",
                        "prompt_tuning": ood_pt[i]["raw_prediction"][:220] if i < len(ood_pt) else "",
                        "lora": row["raw_prediction"][:280],
                        "hybrid": ood_hy[i]["raw_prediction"][:280] if i < len(ood_hy) else "",
                        "lora_error": row["metrics"]["error_type"],
                    }
                )

    stats_out = {
        "bootstrap_resamples": n_boot,
        "confidence_intervals": ci_report,
        "pairwise_tests": pairwise,
        "generalization_gaps": gen_gaps,
        "qualitative_cases": qual_cases,
    }
    with (out_dir / "statistical_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2)

    print(f"Saved statistical analysis -> {out_dir / 'statistical_analysis.json'}")
    for p in pairwise:
        tid = p.get("test_id", {})
        tood = p.get("test_ood", {})
        if tid and tood:
            print(
                f"  {p['b']} vs {p['a']}: "
                f"ID ΔEM={tid['delta_em_pp']:+.2f}pp (p={tid['mcnemar']['p_value']:.4g}) | "
                f"OOD ΔEM={tood['delta_em_pp']:+.2f}pp (p={tood['mcnemar']['p_value']:.4g})"
            )


if __name__ == "__main__":
    main()

