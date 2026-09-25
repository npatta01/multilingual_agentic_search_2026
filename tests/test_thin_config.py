from __future__ import annotations

from pathlib import Path

import pytest

from mast_retrieval.thin_config import DEFAULT_THIN_CONFIG_PATH, load_thin_config


def test_default_yaml_supplies_model_and_research_limits() -> None:
    config = load_thin_config(DEFAULT_THIN_CONFIG_PATH)

    assert config.model.id == "openai/gpt-5.6-luna-20260709"
    assert config.model.reader_max_tokens == 65536
    assert config.limits.max_total_searches == 100
    assert config.limits.max_research_waves == 10
    assert config.limits.max_workers_per_wave == 3
    assert config.limits.max_searches_per_assignment == 3
    assert config.limits.max_total_reads == 160
    assert config.context.lead_quotes_per_report == 8
    assert config.context.max_lead_note_chars == 16384
    assert config.retrieval.max_read_documents == 3
    assert config.runtime.max_cost_usd == 6.0
    assert config.runtime.startup_deadline_seconds == 300
    assert config.runtime.request_deadline_seconds == 420


def test_yaml_rejects_unknown_settings(tmp_path: Path) -> None:
    source = DEFAULT_THIN_CONFIG_PATH.read_text(encoding="utf-8")
    path = tmp_path / "invalid.yaml"
    path.write_text(source + "\nunknown_setting: true\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_thin_config(path)
