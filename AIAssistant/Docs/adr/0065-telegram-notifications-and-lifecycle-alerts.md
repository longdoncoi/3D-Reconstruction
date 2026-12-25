# ADR 0065: Telegram notifications and lifecycle alerts

Date: 2026-12-25

## Status

Accepted.

## Context

Agent runs changed state across the service lock, parked runs, approvals,
resumed graphs and desktop UI actions, but operators had no outbound signal for
progress or failures. A notification integration must not weaken the existing
boundaries: the agent layer cannot import infrastructure adapters directly,
credentials cannot enter tracked files or logs, and a notification failure
cannot fail an agent run.

## Decision

- **Domain contract first.** `domain/notifications.py` owns the typed
  `AgentNotification`, `AgentAlert`, status and severity vocabularies, and the
  exact Vietnamese text renderers. The formatters have no I/O and no Telegram
  knowledge. The notification port is declared beside the other ports and
  injected through `RunDeps`. Notifications and alerts carry an optional
  `stream_text`, bounded by the formatter to the latest 1 200 characters
  (prefixed with `…` when truncated): notifications merge live streamed text
  into `📝 Summary:` (switching to the final summary on `COMPLETED`), while
  alerts render it in a `📡 Streaming:` section.
- **One lifecycle notifier.** `agents/notifications.py::LifecycleNotifier`
  translates state transitions into notifications and classifies exceptions
  into alert type, severity, component, retry count and suggested actions.
  Run output, errors and summaries are bounded and derived without leaking
  secrets. Port exceptions are contained at this boundary. `stream_delta()`
  accumulates model tokens per run (reset on `STARTED`), forwards each delta
  through `NotificationPort.stream()`, and attaches the running preview to
  both notifications and alerts. Progress milestones are explicit: `STARTED`
  0%, `RUNNING` 25%, 50% before the graph and 75% before completion,
  `WAITING`/`PAUSED` 50%, `COMPLETED` 100% and `CANCELLED` 0%.
- **Bounded Telegram adapter.** `adapters/telegram.py::TelegramClient` sends
  `sendMessage` and `editMessageText` requests to `https://api.telegram.org`,
  requires `ok == True`, disables redirects so the bot token cannot be
  forwarded to another host, caps response reads, enforces a 1–30 second
  timeout and redacts the token from every delivery error. An unconfigured
  client makes no network request. The client tracks one message per task id:
  the first non-terminal update sends a message, later status/stream updates
  edit that `message_id` in place, and terminal updates or alerts release the
  tracker. Every edit re-renders the current fields (status, progress, elapsed
  duration, timestamp, output, summary, streaming text); edits opt into
  accepting Telegram's benign `message is not modified` response, stream edits
  are throttled to one per three seconds (staying under Telegram's ~20 edits/minute
  flood limit), and a stale in-flight edit cannot overwrite
  a newer tracker. HTTP 429 responses are honoured rather than merely logged:
  the client reads `parameters.retry_after` (body JSON, then the `Retry-After`
  header, else a bounded default; capped at 30 seconds), records a shared
  monotonic cooldown for outbound requests, retries a rate-limited
  notification/reply once after the delay, and lets stream edits return while
  coalescing deltas for the next allowed edit instead of blocking the run.
- **Configuration is environment-only.** `TelegramSettings` reads
  `AI_TELEGRAM_ENABLED`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` and
  `AI_TELEGRAM_TIMEOUT`. Real credentials live only in the git-ignored
  `AIAssistant/.env`; `.env.example` carries placeholders. The composition
  root constructs and injects the notifier only when enabled and configured.
- **Lifecycle coverage.** `AgentService`, the graph runner, `ApprovalService`
  and `UIActionService` emit `STARTED`/`RUNNING`, `WAITING`, `COMPLETED`,
  `CANCELLED` and failure alerts at each terminal or parked path. A rejected
  approval cancels, a cancelled parked run reports `CANCELLED`, and a failed
  desktop UI action emits an alert with the `Desktop UI` component instead of
  a false completion.
- **Best effort by design.** No notification or alert delivery error may abort
  a run, cancel a task or mask the original agent exception. Delivery returns
  a boolean for diagnostics and logs are redacted.

## Consequences

- Operators can enable Telegram notifications by setting the documented
  environment variables locally or in deployment secrets; no tracked file
  needs to contain a token or chat id.
- The formatter, classifier, adapter gate and lifecycle emission paths each
  carry decision mutants. Thirty-five new mutants raise `MIN_MUTANTS` from 363
  to **398** and add the new decision files to `PINNED_DECISION_FILES`. The
  single-message live-edit follow-up adds thirty-five more (in-place
  `editMessageText` state machine, field refresh, stream accumulation and
  containment, benign not-modified handling and the 0/25/50/75/100
  milestones), raising the floor from 447 to **482**. The Telegram 429
  follow-up adds twenty-three more (bounded `retry_after` parsing, shared
  cooldown/deferral and one retry), raising the floor from 482 to **505**.
- Token streaming reaches both Telegram notifications and alerts even when no
  HTTP `event_sink` is attached; the agent graph forwards every non-empty
  delta to the lifecycle notifier, and the Telegram client edits the tracked
  message only when the throttle allows while still accumulating every delta.
- Telegram is one `NotificationPort` implementation; other transports can be
  added behind the same port without changing agent code.
