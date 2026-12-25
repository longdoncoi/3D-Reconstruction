# ADR 0068: Slack two-way chat via Socket Mode

Date: 2026-12-26

## Status

Accepted.

## Context

ADR 0067 added outbound Slack lifecycle notifications and alerts using
`SLACK_BOT_TOKEN` and `SLACK_CHANNEL_ID`, and the local `.env` already carries
`SLACK_APP_TOKEN`. Operators could receive notifications in `#all-aiagent`, but
messages sent back in that channel received no reply, unlike Telegram two-way
chat (ADR 0066).

## Decision

- **Pure inbound contract.** `domain/slack.py` owns `SlackMessage`,
  `SLACK_MAX_MESSAGE_LENGTH`, `split_slack_message` and
  `parse_slack_envelope`. Only non-empty human `message` and `app_mention`
  events from the configured `channel_id` are accepted; events with `bot_id`,
  `subtype` or the bot's own `user` id are ignored to prevent self-reply
  loops. Leading `<@USERID>` mentions are stripped on `app_mention` events.
- **Separate handler port.** `ports.py::SlackMessageHandler` decouples the
  transport from the agent layer. `agents/slack_chat.py::SlackChatHandler`
  runs accepted text through `AgentService.execute` on the stable bounded
  `slack:{channel_id}` session under `DEFAULT_MEMORY_OWNER` with
  `client_host="slack"`, returning `latest_final_answer` or `EMPTY_REPLY`.
- **Standard-library Socket Mode adapter.**
  `adapters/slack_socket.py::StdlibWebSocket` implements a minimal TLS
  RFC 6455 client using Python's standard library only (verified TLS, validated
  `Sec-WebSocket-Accept`, masked client frames, bounded headers and frames,
  automatic ping/pong). `open_socket_mode_url` calls `apps.connections.open`
  with redirects disabled, a 64 KiB cap, strict `ok is True` and `wss://`
  checks, and token redaction.
- **Owned background worker.** `SlackSocketWorker` runs one daemon thread,
  refuses duplicate start or start after close, acknowledges every
  `envelope_id` immediately before invoking the agent, reconnects cleanly on
  `disconnect` frames or errors, deduplicates retried `event_id`s in a bounded
  window, contains handler/reply exceptions (exception type logged only) and
  drains on shutdown by closing the active socket and joining with a bound.
- **Composition and lifespan.** `bootstrap/server.py` constructs
  `slack_socket_worker` when `SlackSettings.socket_mode_configured` and the
  Slack client are active, tracks it in rollback resources, and
  `bootstrap/lifecycle.py` starts and drains both Telegram and Slack workers
  alongside the existing runtime owners.

## Consequences

- Sending a message in the configured Slack channel produces an Agent reply
  without exposing a public HTTP webhook URL and without adding third-party
  dependencies.
- The Slack app must have Socket Mode enabled and subscribe to bot events
  (`message.channels` for public channels, `message.groups` for private
  channels, and/or `app_mention`).
