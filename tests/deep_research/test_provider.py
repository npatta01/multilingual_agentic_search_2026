from mast_retrieval.deep_research.config import ModelRole, RuntimeConfig
from mast_retrieval.deep_research.provider import build_openrouter_model


def test_model_keeps_provider_request_free_of_parallel_tool_parameter() -> None:
    role = ModelRole(
        provider="openrouter",
        model="openai/gpt-6-luna",
        reasoning="high",
    )
    runtime = RuntimeConfig(
        retrieval_base_url="https://retrieval.example",
        search_path="/search",
        document_path="/documents/{document_id}",
        openrouter_base_url="https://openrouter.example/v1",
        retrieval_timeout_seconds=30,
        provider_timeout_seconds=180,
    )

    model = build_openrouter_model(role, runtime, api_key="test-key")

    assert "parallel_tool_calls" not in model.model_kwargs
