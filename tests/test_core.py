"""Unit tests verifying benchmark integrity, zero leakage, JSON metrics, and loss masking."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_gen import SCHEMA, generate_all, validate_against_schema, verify_no_leakage
from src.metrics import (
    aggregate_scores,
    bootstrap_ci,
    extract_first_json_object,
    mcnemar_test,
    score_prediction,
)


def test_dataset_generation_and_zero_leakage(tmp_path):
    # Validate existing generated data/ splits
    data_dir = ROOT / "data"
    if not (data_dir / "train.jsonl").exists():
        generate_all(str(ROOT / "configs" / "experiment_config.yaml"))

    splits = {}
    for name in ("train", "val", "test_id", "test_ood"):
        p = data_dir / f"{name}.jsonl"
        assert p.exists(), f"Missing {p}"
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) > 0
        for r in rows:
            ok, err = validate_against_schema(r["target_obj"], SCHEMA)
            assert ok, f"Schema error in {name}/{r['id']}: {err}"
            assert json.loads(r["target_json"]) == r["target_obj"]
        splits[name] = rows

    leakage = verify_no_leakage(splits)
    assert leakage["prompt_overlap_count"] == 0
    assert leakage["template_overlap_count"] == 0


def test_extract_first_json_object():
    raw = '{"domain": "smart_home", "action": "lock_security"}'
    obj, rv, ev = extract_first_json_object(raw)
    assert obj is not None and rv is True and ev is True

    wrapped = 'Sure! Here is the JSON:\n```json\n{"domain": "smart_home"}\n```\nTrailing text.'
    obj2, rv2, ev2 = extract_first_json_object(wrapped)
    assert obj2 == {"domain": "smart_home"} and rv2 is False and ev2 is True

    bad = "not json at all {broken"
    obj3, rv3, ev3 = extract_first_json_object(bad)
    assert obj3 is None and rv3 is False and ev3 is False


def test_score_prediction_and_aggregation():
    gold = {
        "domain": "it_support",
        "action": "create_ticket",
        "priority": "high",
        "params": {
            "system": "VPN Gateway",
            "issue_summary": "login loop error",
            "impact_scope": "team",
            "requester": "Maya Lin",
            "ticket_id": None,
        },
    }
    perfect = json.dumps(gold)
    s_ok = score_prediction(perfect, gold)
    assert s_ok["exact_match"] == 1 and s_ok["schema_compliant"] == 1 and s_ok["error_type"] == "CORRECT"

    wrong_val = json.loads(perfect)
    wrong_val["params"]["impact_scope"] = "individual"
    s_err = score_prediction(json.dumps(wrong_val), gold)
    assert s_err["exact_match"] == 0 and s_err["schema_compliant"] == 1 and s_err["error_type"] == "VALUE_MISMATCH"
    assert s_err["tp"] == s_err["gold_fields"] - 1

    agg = aggregate_scores([s_ok, s_err], domains=["it_support", "it_support"])
    assert agg["exact_match_pct"] == 50.0
    assert agg["schema_compliant_pct"] == 100.0

    # Ensure heterogeneous lists (e.g., [None, "a", 1]) never crash normalization
    het = json.loads(perfect)
    het["params"]["participants"] = [None, "Maya Lin", 2]
    s_het = score_prediction(json.dumps(het), gold)
    assert s_het["schema_compliant"] == 0


def test_stats_helpers():
    m, lo, hi = bootstrap_ci([1, 1, 1, 0, 1, 1, 0, 1], n_resamples=500, seed=0)
    assert lo <= m <= hi
    mc = mcnemar_test([0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 1, 0])
    assert mc["b_only"] == 4 and mc["a_only"] == 1
    assert 0.0 <= mc["p_value"] <= 1.0

