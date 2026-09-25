#!/usr/bin/env python3
"""RunPod queue handler for retrieval-only passage lookup."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mast_retrieval.serverless_retrieval import RetrievalWorker, build_worker_from_env

_WORKER: RetrievalWorker | None = None


def _worker() -> RetrievalWorker:
    global _WORKER
    if _WORKER is None:
        _WORKER = build_worker_from_env()
    return _WORKER


def handler(job: Mapping[str, Any]) -> dict[str, object]:
    """Handle ``{"input": {"query": "..."}}`` without agentic calls."""

    payload = job.get("input")
    if not isinstance(payload, Mapping):
        raise ValueError("job input must be an object")
    query = payload.get("query")
    top_k = payload.get("top_k")
    if top_k is None:
        return _worker().search(query)  # type: ignore[arg-type]
    if type(top_k) is not int:
        raise ValueError("top_k must be an integer")
    return _worker().search(query, top_k=top_k)  # type: ignore[arg-type]


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
