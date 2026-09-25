#!/usr/bin/env python3
"""Mirror a Serverless endpoint's container settings to a private Pod template."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

import httpx

API_BASE = "https://rest.runpod.io/v1"
USER_AGENT = "runpodctl/2.12.0"
PINNED_IMAGE = re.compile(r"@sha256:[0-9a-fA-F]{64}$")
UNSUPPORTED_STARTUP = (
    "command",
    "containerCommand",
    "dockerArgs",
    "entrypoint",
    "startupCommand",
)
PARITY_FIELDS = (
    "imageName",
    "env",
    "containerRegistryAuthId",
    "ports",
    "containerDiskInGb",
    "dockerEntrypoint",
    "dockerStartCmd",
    "volumeMountPath",
    "category",
    "isServerless",
)


class RunpodAPI:
    """Read endpoint config via REST, templates via runpodctl, and write via REST."""

    def __init__(self, api_key: str, client: httpx.Client) -> None:
        client.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "User-Agent": USER_AGENT,
                "Content-Type": "application/json",
            }
        )
        self.client = client

    @staticmethod
    def _read(*args: str) -> Mapping[str, Any]:
        try:
            result = subprocess.run(
                ["runpodctl", *args],
                capture_output=True,
                check=False,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise RuntimeError("RunPod read command failed") from None
        if result.returncode:
            raise RuntimeError("RunPod read command failed")
        try:
            value = json.loads(result.stdout)
        except json.JSONDecodeError:
            raise RuntimeError("RunPod read command returned invalid JSON") from None
        if isinstance(value, Mapping):
            for key in ("endpoint", "template"):
                if isinstance(value.get(key), Mapping):
                    value = value[key]
                    break
        if not isinstance(value, Mapping):
            raise RuntimeError("RunPod read command returned an invalid resource")
        return value

    def template(self, template_id: str) -> Mapping[str, Any]:
        return self._read("template", "get", template_id)

    def _rest(
        self, method: str, path: str, payload: Mapping[str, Any] | None = None
    ) -> Mapping[str, Any]:
        try:
            response = self.client.request(method, f"{API_BASE}{path}", json=payload)
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"RunPod API request failed: {type(exc).__name__}"
            ) from None
        if not response.is_success:
            raise RuntimeError(
                f"RunPod API request failed: HTTP {response.status_code}"
            )
        if response.status_code == 204:
            return {}
        try:
            value = response.json()
        except ValueError:
            raise RuntimeError("RunPod API returned invalid JSON") from None
        if not isinstance(value, Mapping):
            raise RuntimeError("RunPod API returned an invalid resource")
        return value

    def endpoint(self, endpoint_id: str) -> Mapping[str, Any]:
        return self._rest("GET", f"/endpoints/{quote(endpoint_id, safe='')}")

    def write_template(
        self, template_id: str | None, payload: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        method = "PATCH" if template_id else "POST"
        path = (
            f"/templates/{quote(template_id, safe='')}" if template_id else "/templates"
        )
        return self._rest(method, path, payload)


def _env(value: object) -> dict[str, str]:
    if isinstance(value, Mapping):
        if any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()
        ):
            raise ValueError("RunPod returned an invalid environment")
        return dict(value)
    if isinstance(value, list):
        result: dict[str, str] = {}
        for pair in value:
            if isinstance(pair, str) and "=" in pair:
                key, item = pair.split("=", 1)
            elif isinstance(pair, Mapping):
                key = pair.get("key", pair.get("name"))
                item = pair.get("value")
            else:
                raise ValueError("RunPod returned an invalid environment")
            if not isinstance(key, str) or not isinstance(item, str):
                raise ValueError("RunPod returned an invalid environment")
            result[key] = item
        return result
    raise ValueError("RunPod returned an invalid environment")


def build_pod_template(
    endpoint: Mapping[str, Any], source: Mapping[str, Any], name: str
) -> dict[str, Any]:
    for field in (*UNSUPPORTED_STARTUP, "dockerEntrypoint", "dockerStartCmd"):
        if endpoint.get(field) not in (None, "", []):
            raise ValueError("endpoint has an unsupported startup override")
    for field in UNSUPPORTED_STARTUP:
        if source.get(field) not in (None, "", []):
            raise ValueError("source template has an unsupported startup override")

    image = source.get("imageName")
    if not isinstance(image, str) or not PINNED_IMAGE.search(image):
        raise ValueError("source image must be pinned by sha256 digest")
    env = {**_env(source.get("env", {})), **_env(endpoint.get("env", {}))}
    ports = source.get("ports")
    if isinstance(ports, str):
        ports = [part.strip() for part in ports.split(",") if part.strip()]
    if not isinstance(ports, list) or any(not isinstance(p, str) for p in ports):
        raise ValueError("source template has invalid ports")
    disk = source.get("containerDiskInGb")
    if not isinstance(disk, int) or isinstance(disk, bool):
        raise ValueError("source template has invalid container disk size")
    entrypoint = source.get("dockerEntrypoint", [])
    start_cmd = source.get("dockerStartCmd", [])
    if any(
        not isinstance(value, list) or any(not isinstance(item, str) for item in value)
        for value in (entrypoint, start_cmd)
    ):
        raise ValueError("source template has invalid Docker startup fields")
    category = source.get("category") or (
        "CPU" if endpoint.get("computeType") == "CPU" else "NVIDIA"
    )

    payload: dict[str, Any] = {
        "name": name,
        "imageName": image,
        "env": env,
        "ports": list(ports),
        "containerDiskInGb": disk,
        "dockerEntrypoint": list(entrypoint),
        "dockerStartCmd": list(start_cmd),
        "volumeMountPath": "/runpod-volume",
        "category": category,
        "isServerless": False,
        "isPublic": False,
    }
    registry_auth = source.get("containerRegistryAuthId")
    if registry_auth is not None:
        if not isinstance(registry_auth, str):
            raise ValueError("source template has invalid registry authentication")
        payload["containerRegistryAuthId"] = registry_auth
    return payload


def _checks(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for field in PARITY_FIELDS:
        left, right = expected.get(field), actual.get(field)
        if field == "isServerless":
            right = actual.get(field, False)
        if field in {"ports", "dockerEntrypoint", "dockerStartCmd"}:
            left, right = list(left or []), list(right or [])
        if field == "containerRegistryAuthId":
            left, right = left or None, right or None
        checks[field] = left == right
    checks["isPublic"] = actual.get("isPublic", False) is False
    return checks


def _summary(
    endpoint_id: str,
    source_id: object,
    target_id: object,
    image: str,
    preview: bool,
    checks: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    output: dict[str, Any] = {
        "endpoint_id": endpoint_id,
        "source_template_id": source_id,
        "pod_template_id": target_id,
        "image_name": image,
        "preview": preview,
        "verified": checks is not None,
        "matches": all(checks.values()) if checks is not None else False,
    }
    return output


def sync_template(
    api: RunpodAPI,
    endpoint_id: str,
    *,
    name: str,
    pod_template_id: str | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    endpoint = api.endpoint(endpoint_id)
    source_id = endpoint.get("templateId")
    if not isinstance(source_id, str) or not source_id:
        raise ValueError("endpoint does not identify its template")
    source = api.template(source_id)
    if source.get("isServerless") is not True:
        raise ValueError("source template is not marked as Serverless")
    desired = build_pod_template(endpoint, source, name)

    if pod_template_id:
        target = api.template(pod_template_id)
        if target.get("isServerless", False) is not False:
            raise ValueError("target template is not a Pod template")
        if target.get("category", desired["category"]) != desired["category"]:
            raise ValueError("target Pod template category cannot be updated")
        if not desired.get("containerRegistryAuthId") and target.get(
            "containerRegistryAuthId"
        ):
            raise ValueError(
                "cannot clear registry authentication on an existing template"
            )
        if not apply:
            return _summary(
                endpoint_id,
                source_id,
                pod_template_id,
                desired["imageName"],
                True,
                _checks(desired, target),
            )
    elif not apply:
        return _summary(endpoint_id, source_id, None, desired["imageName"], True)

    update = {
        key: value
        for key, value in desired.items()
        if key not in {"category", "isServerless"}
    }
    if "containerRegistryAuthId" in desired:
        update["containerRegistryAuthId"] = desired["containerRegistryAuthId"]
    if pod_template_id:
        api.write_template(pod_template_id, update)
        target_id = pod_template_id
    else:
        created = api.write_template(None, desired)
        target_id = created.get("id")
        if not isinstance(target_id, str) or not target_id:
            raise RuntimeError("RunPod did not return the created template ID")
    actual = api.template(target_id)
    checks = _checks(desired, actual)
    if not all(checks.values()):
        failed = ", ".join(key for key, matched in checks.items() if not matched)
        raise RuntimeError(f"Pod template parity verification failed: {failed}")
    return _summary(
        endpoint_id, source_id, target_id, desired["imageName"], False, checks
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint_id")
    parser.add_argument("--pod-template-id")
    parser.add_argument("--name")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    key = os.environ.get("RUNPOD_API_KEY", "")
    if not key:
        parser.error("RUNPOD_API_KEY is required")
    try:
        with httpx.Client(timeout=30) as client:
            result = sync_template(
                RunpodAPI(key, client),
                args.endpoint_id,
                name=args.name or f"mast-retrieval-pod-{args.endpoint_id}",
                pod_template_id=args.pod_template_id,
                apply=args.apply,
            )
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
