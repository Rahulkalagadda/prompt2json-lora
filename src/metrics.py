"""Strict JSON parsing, schema validation, field-level metrics, and statistical tests."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

import numpy as np
from scipy.stats import binomtest

from src.data_gen import SCHEMA, validate_against_schema


def extract_first_json_object(text: str) -> tuple[dict[str, Any] | None, bool, bool]:
    """Extract JSON from model output.

    Returns:
        (parsed_obj_or_None, raw_valid_bool, extracted_valid_bool)
    """
    stripped = text.strip()
    if not stripped:
        return None, False, False

    raw_valid = False
    try:
        raw_obj = json.loads(stripped)
        if isinstance(raw_obj, dict):
            return raw_obj, True, True
    except json.JSONDecodeError:
        pass

    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    candidate_text = fence_match.group(1) if fence_match else stripped

    # Scan for the first balanced {...} JSON object
    start = candidate_text.find("{")
    if start == -1:
        return None, raw_valid, False

    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(candidate_text)):
        ch = candidate_text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = candidate_text[start : idx + 1]
                    try:
                        obj = json.loads(snippet)
                        if isinstance(obj, dict):
                            return obj, raw_valid, True
                    except json.JSONDecodeError:
                        return None, raw_valid, False
    return None, raw_valid, False


def _normalize_value(v: Any) -> Any:
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, list):
        norm_items = [_normalize_value(x) for x in v]
        return sorted(norm_items, key=lambda x: (type(x).__name__, json.dumps(x, sort_keys=True, ensure_ascii=False)))
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    return v


def _flatten_fields(obj: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if k == "params" and isinstance(v, dict):
            for pk, pv in v.items():
                out[f"params.{pk}"] = _normalize_value(pv)
        else:
            out[k] = _normalize_value(v)
    return out


def _canonical_strict(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def score_prediction(pred_text: str, target_obj: dict[str, Any]) -> dict[str, Any]:
    """Score a single model generation against its gold JSON object."""
    pred_obj, raw_valid, ext_valid = extract_first_json_object(pred_text)
    gold_flat = _flatten_fields(target_obj)

    if not ext_valid or pred_obj is None:
        return {
            "raw_json_valid": int(raw_valid),
            "json_valid": 0,
            "schema_compliant": 0,
            "exact_match_strict": 0,
            "exact_match": 0,
            "domain_correct": 0,
            "action_correct": 0,
            "priority_correct": 0,
            "tp": 0,
            "pred_fields": 0,
            "gold_fields": len(gold_flat),
            "error_type": "INVALID_JSON",
            "schema_error": "invalid_json",
            "parsed_obj": None,
        }

    schema_ok, schema_err = validate_against_schema(pred_obj, SCHEMA)
    pred_flat = _flatten_fields(pred_obj)

    tp = sum(1 for k, gv in gold_flat.items() if k in pred_flat and pred_flat[k] == gv)
    em_strict = int(_canonical_strict(pred_obj) == _canonical_strict(target_obj))
    em_norm = int(schema_ok and pred_flat == gold_flat)

    dom_ok = int(_normalize_value(pred_obj.get("domain")) == _normalize_value(target_obj["domain"]))
    act_ok = int(_normalize_value(pred_obj.get("action")) == _normalize_value(target_obj["action"]))
    pri_ok = int(_normalize_value(pred_obj.get("priority")) == _normalize_value(target_obj["priority"]))

    if em_norm:
        err = "CORRECT"
    elif not schema_ok:
        if schema_err.startswith(("wrong_top_keys", "wrong_param_keys", "params_not_dict")):
            err = "WRONG_SCHEMA_KEYS"
        elif schema_err.startswith("invalid_domain"):
            err = "WRONG_DOMAIN"
        elif schema_err.startswith("invalid_action"):
            err = "WRONG_ACTION"
        else:
            err = "TYPE_OR_ENUM_ERROR"
    elif not dom_ok:
        err = "WRONG_DOMAIN"
    elif not act_ok:
        err = "WRONG_ACTION"
    else:
        err = "VALUE_MISMATCH"

    return {
        "raw_json_valid": int(raw_valid),
        "json_valid": 1,
        "schema_compliant": int(schema_ok),
        "exact_match_strict": em_strict,
        "exact_match": em_norm,
        "domain_correct": dom_ok,
        "action_correct": act_ok,
        "priority_correct": pri_ok,
        "tp": tp,
        "pred_fields": len(pred_flat),
        "gold_fields": len(gold_flat),
        "error_type": err,
        "schema_error": schema_err,
        "parsed_obj": pred_obj,
    }


def aggregate_scores(scored: list[dict[str, Any]], domains: list[str] | None = None) -> dict[str, Any]:
    """Aggregate per-example score dicts into summary metrics."""
    n = len(scored)
    if n == 0:
        return {}
    tp = sum(s["tp"] for s in scored)
    pf = sum(s["pred_fields"] for s in scored)
    gf = sum(s["gold_fields"] for s in scored)
    prec = tp / pf if pf > 0 else 0.0
    rec = tp / gf if gf > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    res: dict[str, Any] = {
        "n": n,
        "raw_json_valid_pct": round(100.0 * sum(s["raw_json_valid"] for s in scored) / n, 2),
        "json_valid_pct": round(100.0 * sum(s["json_valid"] for s in scored) / n, 2),
        "schema_compliant_pct": round(100.0 * sum(s["schema_compliant"] for s in scored) / n, 2),
        "exact_match_strict_pct": round(100.0 * sum(s["exact_match_strict"] for s in scored) / n, 2),
        "exact_match_pct": round(100.0 * sum(s["exact_match"] for s in scored) / n, 2),
        "domain_acc_pct": round(100.0 * sum(s["domain_correct"] for s in scored) / n, 2),
        "action_acc_pct": round(100.0 * sum(s["action_correct"] for s in scored) / n, 2),
        "priority_acc_pct": round(100.0 * sum(s["priority_correct"] for s in scored) / n, 2),
        "field_precision_pct": round(100.0 * prec, 2),
        "field_recall_pct": round(100.0 * rec, 2),
        "field_f1_pct": round(100.0 * f1, 2),
        "error_taxonomy": dict(sorted(Counter(s["error_type"] for s in scored).items())),
    }

    if domains is not None:
        per_dom: dict[str, dict[str, float]] = {}
        for dom in sorted(set(domains)):
            sub = [s for s, d in zip(scored, domains) if d == dom]
            m = len(sub)
            stp = sum(x["tp"] for x in sub)
            spf = sum(x["pred_fields"] for x in sub)
            sgf = sum(x["gold_fields"] for x in sub)
            sp = stp / spf if spf else 0.0
            sr = stp / sgf if sgf else 0.0
            sf1 = 2 * sp * sr / (sp + sr) if (sp + sr) else 0.0
            per_dom[dom] = {
                "n": m,
                "exact_match_pct": round(100.0 * sum(x["exact_match"] for x in sub) / m, 2),
                "schema_compliant_pct": round(100.0 * sum(x["schema_compliant"] for x in sub) / m, 2),
                "field_f1_pct": round(100.0 * sf1, 2),
            }
        res["per_domain"] = per_dom
    return res


def bootstrap_ci(binary_or_scores: list[int | float], n_resamples: int = 10000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """Return (mean_pct, lo_pct, hi_pct) via nonparametric percentile bootstrap."""
    arr = np.asarray(binary_or_scores, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1) * 100.0
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return round(float(arr.mean() * 100.0), 2), round(lo, 2), round(hi, 2)


def mcnemar_test(a_correct: list[int], b_correct: list[int]) -> dict[str, Any]:
    """Exact binomial McNemar's test comparing two paired binary correctness vectors."""
    assert len(a_correct) == len(b_correct)
    b_only = sum(1 for a, b in zip(a_correct, b_correct) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(a_correct, b_correct) if a == 1 and b == 0)
    n_disc = a_only + b_only
    if n_disc == 0:
        return {"a_only": a_only, "b_only": b_only, "n_discordant": 0, "p_value": 1.0, "stat_chi2_cc": 0.0}
    p_exact = float(binomtest(b_only, n_disc, 0.5).pvalue)
    chi2_cc = ((abs(b_only - a_only) - 1.0) ** 2) / n_disc if abs(b_only - a_only) >= 1 else 0.0
    return {
        "a_only": a_only,
        "b_only": b_only,
        "n_discordant": n_disc,
        "p_value": p_exact,
        "stat_chi2_cc": round(chi2_cc, 4),
    }


def paired_f1_bootstrap(scored_a: list[dict[str, Any]], scored_b: list[dict[str, Any]], n_resamples: int = 10000, seed: int = 42) -> dict[str, float]:
    """Paired bootstrap CI for F1(B) - F1(A) in percentage points."""
    assert len(scored_a) == len(scored_b)
    n = len(scored_a)
    rng = np.random.default_rng(seed)
    tp_a = np.array([s["tp"] for s in scored_a], dtype=float)
    pf_a = np.array([s["pred_fields"] for s in scored_a], dtype=float)
    gf_a = np.array([s["gold_fields"] for s in scored_a], dtype=float)
    tp_b = np.array([s["tp"] for s in scored_b], dtype=float)
    pf_b = np.array([s["pred_fields"] for s in scored_b], dtype=float)
    gf_b = np.array([s["gold_fields"] for s in scored_b], dtype=float)

    diffs = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        fa = (2 * tp_a[idx].sum()) / max(pf_a[idx].sum() + gf_a[idx].sum(), 1e-9)
        fb = (2 * tp_b[idx].sum()) / max(pf_b[idx].sum() + gf_b[idx].sum(), 1e-9)
        diffs[i] = (fb - fa) * 100.0
    obs = ((2 * tp_b.sum()) / max(pf_b.sum() + gf_b.sum(), 1e-9) - (2 * tp_a.sum()) / max(pf_a.sum() + gf_a.sum(), 1e-9)) * 100.0
    return {
        "delta_f1_pp": round(float(obs), 2),
        "ci_lo_pp": round(float(np.percentile(diffs, 2.5)), 2),
        "ci_hi_pp": round(float(np.percentile(diffs, 97.5)), 2),
    }


def format_prompt_for_model(user_prompt: str, system_instruction: str, few_shot_examples: list[dict[str, Any]] | None = None) -> str:
    """Format an extraction prompt cleanly for a causal LM."""
    parts = [f"### Instruction:\n{system_instruction}\n"]
    if few_shot_examples:
        for ex in few_shot_examples:
            parts.append(f"### Input:\n{ex['user_prompt']}\n### JSON:\n{ex['target_json']}\n")
    parts.append(f"### Input:\n{user_prompt}\n### JSON:\n")
    return "\n".join(parts)

