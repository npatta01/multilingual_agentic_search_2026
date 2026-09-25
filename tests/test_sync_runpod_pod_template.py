from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import httpx
import pytest

_helper = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1] / "scripts" / "sync_runpod_pod_template.py"
    ),
    run_name="sync_runpod_pod_template_test",
)
RunpodAPI = _helper["RunpodAPI"]
sync_template = _helper["sync_template"]
IMAGE = f"ghcr.io/mast/retrieval@sha256:{'a' * 64}"
SECRETS = ("api-key-private", "hf-token-private", "sops-secret-private", "auth-ref")


def _api(
    monkeypatch: pytest.MonkeyPatch,
    *,
    existing: bool = False,
    mismatch: bool = False,
    source_without_auth: bool = False,
) -> tuple[RunpodAPI, list[httpx.Request], dict[str, Any], list[list[str]]]:
    source = {
        "id": "serverless-template-1",
        "isServerless": True,
        "category": "NVIDIA",
        "imageName": IMAGE,
        "env": {"HF_HOME": "/runpod-volume/hf", "HF_TOKEN": SECRETS[1]},
        "ports": ["8000/http"],
        "containerDiskInGb": 50,
        "dockerEntrypoint": ["/opt/entrypoint"],
        "dockerStartCmd": ["python", "-m", "mast_retrieval"],
    }
    if not source_without_auth:
        source["containerRegistryAuthId"] = SECRETS[3]
    endpoint = {
        "id": "endpoint-1",
        "templateId": source["id"],
        "computeType": "GPU",
        "env": {
            "HF_TOKEN": SECRETS[2],
            "HF_HUB_OFFLINE": "1",
            "MODEL_NAME": "retriever-model",
            "MODEL_NAMES": "retriever,embedder",
        },
    }
    target: dict[str, Any] | None = (
        {
            "id": "pod-template-1",
            "category": "NVIDIA",
            "containerRegistryAuthId": "stale-auth",
        }
        if existing
        else None
    )
    state: dict[str, Any] = {"source": source, "endpoint": endpoint, "target": target}
    commands: list[list[str]] = []
    requests: list[httpx.Request] = []

    def runpodctl(args: list[str], **_kwargs: Any) -> Any:
        commands.append(args[1:])
        template_id = args[-1]
        resource = source if template_id == source["id"] else state["target"]
        if mismatch and template_id == "pod-template-1" and resource is not None:
            resource = {
                **resource,
                "env": {**resource.get("env", {}), "HF_TOKEN": "wrong"},
            }
        return type(
            "Completed", (), {"returncode": 0, "stdout": json.dumps(resource)}
        )()

    monkeypatch.setattr(_helper["subprocess"], "run", runpodctl)

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.headers["user-agent"] != "runpodctl/2.12.0":
            return httpx.Response(400)
        if request.url.path == "/v1/endpoints/endpoint-1":
            return httpx.Response(200, json=endpoint)
        if request.url.path == "/v1/templates" and request.method == "POST":
            state["target"] = {**json.loads(request.content), "id": "pod-template-1"}
            return httpx.Response(200, json=state["target"])
        if (
            request.url.path == "/v1/templates/pod-template-1"
            and request.method == "PATCH"
        ):
            state["target"].update(json.loads(request.content))
            return httpx.Response(200, json=state["target"])
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    return RunpodAPI(SECRETS[0], client), requests, state, commands


def test_apply_copies_effective_settings_and_never_prints_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api, requests, state, commands = _api(monkeypatch)
    state["source"]["env"] = [
        {"key": "HF_HOME", "value": "/runpod-volume/hf"},
        {"key": "HF_TOKEN", "value": SECRETS[1]},
    ]
    state["source"]["ports"] = "8000/http"

    summary = sync_template(api, "endpoint-1", name="mast-retrieval-pod", apply=True)

    target = state["target"]
    assert target["imageName"] == IMAGE
    assert target["env"] == {
        "HF_HOME": "/runpod-volume/hf",
        "HF_TOKEN": SECRETS[2],
        "HF_HUB_OFFLINE": "1",
        "MODEL_NAME": "retriever-model",
        "MODEL_NAMES": "retriever,embedder",
    }
    assert target["containerRegistryAuthId"] == SECRETS[3]
    assert target["ports"] == ["8000/http"]
    assert target["containerDiskInGb"] == 50
    assert target["dockerEntrypoint"] == ["/opt/entrypoint"]
    assert target["dockerStartCmd"] == ["python", "-m", "mast_retrieval"]
    assert target["volumeMountPath"] == "/runpod-volume"
    assert target["isServerless"] is False and target["isPublic"] is False
    assert summary["matches"] is True and summary["verified"] is True
    shown = json.dumps(summary)
    assert IMAGE in shown and "endpoint-1" in shown and "pod-template-1" in shown
    assert all(secret not in shown for secret in SECRETS)
    assert commands == [
        ["template", "get", "serverless-template-1"],
        ["template", "get", "pod-template-1"],
    ]
    assert [request.method for request in requests] == ["GET", "POST"]


def test_default_is_read_only_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    api, requests, state, _commands = _api(monkeypatch)

    summary = sync_template(api, "endpoint-1", name="preview")

    assert summary["preview"] is True and summary["verified"] is False
    assert state["target"] is None
    assert [request.method for request in requests] == ["GET"]


def test_pod_template_with_omitted_false_flags_passes_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api, _requests, state, _commands = _api(monkeypatch, existing=True)
    state["target"].update(
        {
            "imageName": IMAGE,
            "env": {
                "HF_HOME": "/runpod-volume/hf",
                "HF_TOKEN": SECRETS[2],
                "HF_HUB_OFFLINE": "1",
                "MODEL_NAME": "retriever-model",
                "MODEL_NAMES": "retriever,embedder",
            },
            "containerRegistryAuthId": SECRETS[3],
            "ports": ["8000/http"],
            "containerDiskInGb": 50,
            "dockerEntrypoint": ["/opt/entrypoint"],
            "dockerStartCmd": ["python", "-m", "mast_retrieval"],
            "volumeMountPath": "/runpod-volume",
        }
    )

    summary = sync_template(
        api,
        "endpoint-1",
        name="preview-pod",
        pod_template_id="pod-template-1",
    )

    assert "isServerless" not in state["target"]
    assert "isPublic" not in state["target"]
    assert summary["verified"] is True and summary["matches"] is True


def test_source_template_must_explicitly_be_serverless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api, requests, state, _commands = _api(monkeypatch)
    state["source"].pop("isServerless")

    with pytest.raises(ValueError, match="source template is not marked as Serverless"):
        sync_template(api, "endpoint-1", name="invalid", apply=True)

    assert [request.method for request in requests] == ["GET"]


def test_existing_pod_update_omits_create_only_fields_and_refuses_auth_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api, requests, state, _commands = _api(
        monkeypatch, existing=True, source_without_auth=True
    )

    with pytest.raises(ValueError, match="cannot clear registry authentication"):
        sync_template(
            api,
            "endpoint-1",
            name="updated-pod",
            pod_template_id="pod-template-1",
            apply=True,
        )

    assert [request.method for request in requests] == ["GET"]
    assert state["target"]["containerRegistryAuthId"] == "stale-auth"


def test_existing_pod_update_preserves_type_and_updates_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api, requests, state, _commands = _api(monkeypatch, existing=True)

    summary = sync_template(
        api,
        "endpoint-1",
        name="updated-pod",
        pod_template_id="pod-template-1",
        apply=True,
    )

    patch = next(request for request in requests if request.method == "PATCH")
    payload = json.loads(patch.content)
    assert "category" not in payload and "isServerless" not in payload
    assert payload["containerRegistryAuthId"] == SECRETS[3]
    assert state["target"]["containerRegistryAuthId"] == SECRETS[3]
    assert summary["matches"] is True


def test_mismatch_refuses_success_without_leaking_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api, _requests, _state, _commands = _api(monkeypatch, mismatch=True)

    with pytest.raises(RuntimeError, match="parity verification failed: env") as exc:
        sync_template(api, "endpoint-1", name="mismatch", apply=True)
    assert all(secret not in str(exc.value) for secret in SECRETS)


@pytest.mark.parametrize(
    ("owner", "field", "value", "message"),
    [
        ("source", "imageName", "ghcr.io/mast/retrieval:latest", "pinned"),
        ("source", "dockerArgs", "python app.py", "startup override"),
        ("endpoint", "dockerStartCmd", ["python", "app.py"], "startup override"),
    ],
)
def test_rejects_unpinned_image_and_unhandled_startup_overrides(
    monkeypatch: pytest.MonkeyPatch,
    owner: str,
    field: str,
    value: object,
    message: str,
) -> None:
    api, _requests, state, _commands = _api(monkeypatch)
    state[owner][field] = value

    with pytest.raises(ValueError, match=message):
        sync_template(api, "endpoint-1", name="invalid", apply=True)
