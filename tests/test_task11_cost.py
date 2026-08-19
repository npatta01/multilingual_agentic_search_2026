from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path


def test_task11_cost_manifest_uses_all_native_and_mt_conditions() -> None:
    path = Path("reports/manifests/task11-cost-projection.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    conditions = manifest["conditions"]
    assert conditions["native_language_variants"] == 20
    assert conditions["mt_language_variants"] == 20
    assert conditions["oracle_conditions"] == 1
    assert conditions["conditions_per_qid"] == 41
    assert conditions["development_rerank_pairs_total"] == 984000
    assert conditions["holdout_rerank_pairs_for_one_selected_system"] == 164000

    totals = manifest["planned_paid_jobs_total_usd"]
    jobs = manifest["jobs"]
    for index, key in enumerate(("lower", "central", "upper")):
        assert sum(job["cost_usd_range"][index] for job in jobs) == totals[key]
    assert totals == {
        "lower": 37.420758913120075,
        "central": 46.858448641400095,
        "upper": 58.65556080175012,
        "note": totals["note"],
    }


def test_task11_probe_and_budget_claims_match_retained_evidence() -> None:
    cost = json.loads(
        Path("reports/manifests/task11-cost-projection.json").read_text(
            encoding="utf-8"
        )
    )
    gate = cost["gate_decision"]
    assert gate["safe_next_stage_margin_usd"] == 1.7276774
    assert (
        Decimal(str(gate["remaining_cap_conservative_usd"]))
        - Decimal(str(gate["safe_next_stage_cap_usd"]))
        == Decimal(str(gate["safe_next_stage_margin_usd"]))
    )

    audit = json.loads(
        Path("reports/manifests/task11-probe-audit.json").read_text(encoding="utf-8")
    )
    assert audit["launch_image"]["reference"].startswith("runpod/pytorch:")
    assert audit["launch_image"]["oci_digest"] == "unavailable"
    assert audit["launch_image"]["post_teardown_registry_digest"].startswith(
        "sha256:"
    )
    assert audit["runtime_versions"]["transformers"] == "4.51.3"
    assert audit["raw_result"]["emitted_container_digest"].startswith(
        "sha256:sha256:"
    )
    assert audit["sanitized_result"]["container_digest"].startswith("sha256:")
    assert "sha256:sha256:" not in audit["sanitized_result"]["container_digest"]
    assert audit["command_evidence"]["successful_execute"]["retained"] is True
    assert audit["command_evidence"]["teardown"]["retained"] is True

    result = json.loads(
        Path("reports/retrieval-pilot-results.json").read_text(encoding="utf-8")
    )
    assert result["resources"]["paid_probe_attempt_count"] == 2
    assert result["resources"]["later_evaluation_job_count"] == 0
    assert result["qid_partition"]["holdout_opened"] is False
