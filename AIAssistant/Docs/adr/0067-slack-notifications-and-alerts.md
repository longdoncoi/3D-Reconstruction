# ADR 0067: Slack notifications and lifecycle alerts

Date: 2026-12-26

## Status

Accepted.

## Context

ADR 0065 added outbound lifecycle notifications and alerts through the
Telegram Bot API behind `NotificationPort` and `LifecycleNotifier`, and
ADR 0066 added two-way Telegram chat. Operators also need the same
notifications and incident alerts delivered to a Slack channel, configured
strictly through environment variables in the git-ignored `AIAssistant/.env`,
without dropping Telegram when both transports are active.

## Decision

- **Reuse the domain contract.** `domain/notifications.py` remains the single
  source of truth for `AgentNotification`, `AgentAlert`, status/severity
  vocabularies and the Vietnamese message templates.
- **Environment-only configuration.** `SlackSettings` in `settings.py` reads
  `AI_SLACK_ENABLED`, `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`,
  `SLACK_SIGNING_SECRET`, `SLACK_CHANNEL_ID` and `AI_SLACK_TIMEOUT` (clamped
  to 1–30s). `configured` gates outbound delivery on `enabled`, `bot_token`
  and `channel_id`; `socket_mode_configured` and `signing_configured` track
  the optional Socket Mode app token and webhook signing secret. Real
  credentials live only in the git-ignored `AIAssistant/.env`; `.env.example`
  carries placeholders only.
- **Standard-library Slack adapter.** `adapters/slack.py::SlackClient` uses
  `urllib` only with redirects disabled (so the bearer token is never
  forwarded), bounded timeouts, a 64 KiB response cap, strict `ok is True`
  verification and redaction of `bot_token`, `app_token` and `signing_secret`
  from every failure log. It sends `chat.postMessage` and updates the run's
  single tracked `ts` in place via `chat.update` (with `mrkdwn: false` and
  `&`/`<`/`>` escaping to prevent mention injection from untrusted text).
  Stream edits are throttled to one every three seconds, stale in-flight edits
  cannot overwrite a newer tracker, terminal updates and alerts release the
  tracker, and HTTP 429 `Retry-After` responses enforce a shared monotonic
  cooldown (one retry for non-stream calls; immediate deferral with delta
  coalescing for stream edits). The module also provides pure
  `split_slack_message` and constant-time `verify_slack_signature` helpers.
- **Multi-channel fan-out.** `agents/notifications.py::CompositeNotifier`
  fans out `notify`, `alert` and `stream` across every configured
  `NotificationPort` without short-circuiting and contains per-port
  exceptions so a failure on one transport never blocks another. The
  composition root returns the single active client when only one transport is
  configured, or `CompositeNotifier((telegram, slack))` when both are
  configured.

## Consequences

- Operators receive identical Vietnamese lifecycle notifications and alerts in
  Slack and Telegram simultaneously when both are configured.
- No third-party Slack SDK dependency is added, keeping the lockfiles and
  supply-chain surface unchanged.
- `src/ai_assistant/adapters/slack.py` joins `PINNED_DECISION_FILES` in
  `scripts/mutation_check.py`, and decision mutants pin the Slack adapter and
  `CompositeNotifier` fan-out.
