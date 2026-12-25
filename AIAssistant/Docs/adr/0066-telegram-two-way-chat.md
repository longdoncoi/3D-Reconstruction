# ADR 0066: Telegram two-way chat

Date: 2026-12-25

## Status

Accepted.

## Context

ADR 0065 added outbound lifecycle notifications and alerts through the Telegram
Bot API, but operators could not ask the agent a question from Telegram and
receive an answer. The inbound flow must reuse the same environment-only
credentials (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`), keep the adapter and
agent layers independent, never leak the bot token into logs, and contain every
network, handler or reply failure so a bad update cannot stop the server.

## Decision

- **Pure inbound contract.** `domain/telegram.py` owns `TelegramMessage` and
  `split_telegram_message`. Replies are split at 4096 characters, preferring a
  newline boundary and then a space boundary before a hard cut while preserving
  every character in order. The splitter has no I/O.
- **Separate handler port.** `ports.py::TelegramMessageHandler` is the
  application-facing boundary. `agents/telegram_chat.py::TelegramChatHandler`
  routes one authorized message through `AgentService.execute` with the
  request's task text, a stable bounded `telegram:{chat_id}` session id, the
  default local memory owner and `client_host="telegram"`, then returns the
  run's latest `final_answer` or a fixed empty-answer marker. The adapter
  never imports the agent layer.
- **Bounded `getUpdates` poller.** `adapters/telegram.py::TelegramUpdatePoller`
  long-polls `getUpdates` with a 2-second server timeout and a 3-second request
  timeout, disables redirects so the token cannot be forwarded, caps the
  response read at 512 KiB, verifies `ok is True`, and redacts the token from
  request/parse failures. The poller advances the monotonic update offset for
  every well-formed update — including ignored chats and non-text updates —
  accepts only text messages from the configured numeric `chat_id`, strips
  surrounding whitespace and ignores empty messages.
- **Owned polling worker.** `TelegramPollingWorker` runs one daemon thread,
  refuses a second start or a start after close, dispatches accepted messages
  to the handler, contains poll/handler/reply exceptions (logging only the
  exception type, never message details), sends a fixed Vietnamese error reply
  when the handler fails and ignores blank replies. `close()` signals stop,
  joins with a bounded timeout and reports whether the thread drained.
- **Outbound replies share the client.** `TelegramClient.send_message` sends
  each chunk via the existing `sendMessage` boundary and returns `all(...)`, so
  a rejected chunk stops delivery. Sending an empty reply is a no-op.
- **Composition and lifespan.** The composition root builds the polling worker
  only when Telegram is enabled and configured, injects the same notifier
  client for replies and the same `AgentService` for runs, tracks the worker in
  the transactional rollback resources, and the lifespan starts it after startup
  jobs and drains it before shared checkpoint/memory stores close. If the
  worker does not drain, those stores remain open for process teardown and the
  shutdown warning says so.

## Consequences

- The same `.env` configuration powers outbound notifications and two-way
  Telegram chat; `.env.example` keeps placeholders only and tracked files hold
  no credentials.
- Forty-nine decision mutants pin reply splitting, offset/chat/filter/boundary
  decisions, token redaction, worker lifecycle/containment, handler wiring,
  composition rollback and lifespan ordering, raising `MIN_MUTANTS` from 398
  to **447**; the ADR 0065 single-message/streaming follow-up then raises the
  floor from 447 to **482**, and the Telegram 429 follow-up raises it from 482
  to **505**. `domain/telegram.py` and
  `agents/telegram_chat.py` join `PINNED_DECISION_FILES`.
- Polling is a long-lived background worker; a handler run is synchronous on
  that worker, so one Telegram chat is answered in order and a slow agent run
  delays only later Telegram updates, not the HTTP server.
