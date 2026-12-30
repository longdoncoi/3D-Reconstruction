# ADR 0069 — One A2A task contract

Accepted on 2026-12-30. Supersedes [ADR 0005](0005-a2a-protocol-adapter-package.md).

## Decision

Keep the adapter boundary. Import request models from `a2a_models`, payload
builders from `a2a_payloads`, the HTTP router from `a2a_router` and outbound
transport from `a2a_client` within `ai_assistant.adapters`. Remove the `a2a`
re-export module and the always-true availability probe. The configured
registry and trust policy decide whether a remote specialist is eligible.

An earlier client sent its context outside the message. Accepting that
request on the new endpoint would create a task in the wrong conversation.
Require the message schema and reject misplaced identifiers before admission.

| Former call | Supported call |
| --- | --- |
| `POST /a2a/tasks/send` with `context_id` | `POST /message:send` with `message.contextId` |
| JSON-RPC `tasks/send` or `SendMessage` | `message/send` on `POST /a2a` with the same message schema |
| `GET /a2a/tasks` and `GET /a2a/tasks/{id}` | `GET /tasks` and `GET /tasks/{id}` |
| List filter `context_id` | `contextId` on HTTP and JSON-RPC `tasks/list` |
| `POST /a2a/tasks/{id}:cancel` or `:resume` | `POST /tasks/{id}:cancel` or `:resume` |
| `GET /a2a/tasks/{id}/events` | `POST /tasks/{id}:subscribe` for status and `GET /tasks/{id}` for final artifacts |

Keep JSON-RPC `tasks/get`, `tasks/list`, `tasks/cancel` and `tasks/resume`.
Keep tenant checks, idempotency, subscriber limits, deadlines, redaction and
the approval resume extension. Status polling needs only the owned task
snapshot. The internal event audit requires a store with a native `since`
cursor. Raw audit records stay out of the public stream.

## Cutover

Upgrade all peers in one maintenance window. Drain active requests, save
pending task IDs, tenant ownership and conversation IDs, and back up stores
and configuration before changing binaries. Test an authenticated submission,
a cross-tenant denial, a pending resume and result retrieval. Keep admission
closed and restore the entire snapshot if verification fails. Never downgrade
over new writes. Reconcile any changes first.
