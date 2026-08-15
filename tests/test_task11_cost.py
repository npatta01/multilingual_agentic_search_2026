from __future__ import annotations

import json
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
