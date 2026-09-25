# Serverless image refresh — 2026-09-25

## Result

Built and pushed the current serving source at commit `8b57cf4fa301a19ce61d4a8250da62ca1649ec99` as:

`gcr.io/np-public-training/mast-retrieval-serverless@sha256:651d254d7f4738515fe162dffaa4b92b71e4731a692da945fec17508563b8980`

The build exposed a packaging omission: Hatch requires `configs/thin-controller.yaml`, but the serving Dockerfile did not copy it. A one-line COPY fixed the actual build. No serving algorithm, model, retrieval depth, or CUDA runtime was changed. The container reports Python 3.12, Torch 2.8.0+cu128, Transformers 5.15.1, and PyArrow 21.0.0. Source revision label matches the commit. Fifty serving tests passed before the packaging fix; the container contract checks passed afterward, and seven config/container checks passed after updating the controller image pin. A network-disabled container smoke imported the serving app and BM25, loaded both configs, and checked 128 dense plus 32 lexical candidates.

Canonical endpoint `0qwhxnc618yehd` now uses private template `ib6ydag428` and the new immutable image. Pod template `u0pspei2v1` was synchronized and its parity verified by API readback. The host controller configuration points to the same digest, so future traces record the actual deployment image.

## Placement

The canonical endpoint permits A40, RTX A6000, RTX 6000 Ada, L40S, A100 PCIe/SXM4 80GB, H100 PCIe/SXM, and H200. It keeps one worker maximum. Minimum CUDA remains 12.8; older-driver compatibility has not been validated.

Verified attached cache regions are CA-MTL-3 (`3x6eequvgw`), US-TX-3 (`g7kfdww5gz`), and the added US-IL-1 (`ibie4u6a4e`). Historical canary manifests bind the Illinois volume to corpus release `426dda40585d07488bb7369fa03686f53f72179be681209009c3272974f73c1d` and both pinned Qwen revisions; no duplicate download was needed.

A40 was separately advertised in CA-MTL-1, but creating a cache volume there returned HTTP 500. A subsequent account inventory found no volume with the requested name. No Pod was created for that attempt; the exact cause of the API failure is unknown. Pod stock is not proof of Serverless capacity.

## Live validation

The bounded four-case batch selected previously consumed de-58, ru-10, hi-354, and hi-1182. It used a $2 model cap, a 20-minute batch deadline, one worker, and the existing 300-second startup deadline. No worker became ready during the first case's startup check. The supervisor stopped before retrieval and before any provider call, recording $0 model cost; the remaining cases were not dispatched. This does not validate live inference on the new image.

Final independent readback confirmed the canonical endpoint at min=0/max=1 with all worker counters zero, and no running Pods in the account. After the separately approved retirement below, all three legacy target endpoints also have zero workers.

## Image cleanup

Deleted six GCR versions after checking endpoint, user-template, Pod, and transitive image-manifest references:

- `diagnostic-20260925-2`
- `diagnostic-20260925-1`
- `fullread-d1c554c`
- `git-6655a21`
- `git-a64503a`
- `git-9707bed`

The user subsequently approved retiring the exact legacy H200 endpoint `8wjizblesr35or` and EU trial endpoints `dna8elgxndzu6n` / `3sa4mbdd7lafjz`. All three now have min=0/max=0 and reference the new template. Saved templates `ph254jptn4` and `5d2gexjc4t` were updated to the new image. Independent readback confirmed zero workers on all three and the canonical endpoint, and no running Pods.

After checking every current endpoint template, user template, Pod image reference, and the recorded manifest dependency graph, deleted the final old versions `thin-read-bounds-20260921` (`e99196…`) and `ghcr-0816368` (`c6dded…`). GCR now contains only `git-8b57cf4` at the new digest. Eight old GCR versions were deleted in total. The canonical endpoint remains min=0/max=1. No paid workload was launched for this cleanup. Legacy GHCR images are outside this GCR cleanup.

The earlier broad shutdown attempt was rejected by automatic approval review and made no changes; the completed retirement used the three explicitly approved IDs.

Ignored audit evidence: `traces/image-refresh-20260925/` and `traces/image-refresh-four-20260925/`. No raw questions, documents, model payloads, or credentials are committed.
