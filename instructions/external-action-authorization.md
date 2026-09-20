# External-action authorization

Use this policy for externally visible or paid actions such as registry pushes,
RunPod deployments, and paid canaries.

## Preserve the approved scope

- Treat an explicit user authorization as approval for the complete workflow
  they described, including normal non-expansive implementation and read-only
  verification steps.
- Before the first material action, identify the approved artifact or payload,
  destination, existing resource or endpoint, paid-run quantity or cost cap,
  and requested verification outcome.
- Do not repeatedly ask for conversational authorization while those boundaries
  remain unchanged. If a tool requires a runtime permission, request that
  permission for the exact command or action and continue after it is granted.
- Authentication expiry or a recoverable command failure does not invalidate
  the user's authorization. Resolve it within the same scope and continue.

## Ask again only when scope materially changes

Obtain new authorization before changing any of these boundaries:

- artifact contents, identity, revision, digest, or tag;
- registry, repository, account, endpoint, region, or other destination;
- public/private visibility or access policy;
- number of paid runs, cost cap, hardware class, or expected spend;
- destructive effects, teardown, deletion, replacement, or rollback not
  included in the original request; or
- another risk that materially changes the operation the user approved.

Authorization is task-scoped. It does not transfer to unrelated artifacts,
future experiments, additional paid runs, or broader publication.

## Concrete scope example

Approval to push the exact `git-9707bed` image to
`ghcr.io/npatta01/mast-retrieval-serverless`, deploy it to the existing RunPod
endpoint, and run one paid cold-start canary covers those actions and their
read-only verification. It does not authorize a different image, another
registry or endpoint, a second paid canary, a visibility change, or deletion of
the endpoint.
