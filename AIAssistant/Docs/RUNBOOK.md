# RUNBOOK — AIAssistant vận hành production

Tài liệu này dành cho profile **server/nhiều người dùng**. Desktop single-user
vẫn tuân theo các mặc định fail-closed (token bắt buộc, sandbox isolation mặc
định bật); Qt composition root tự cấp token và deployment thủ công phải khai
báo rõ các ngoại lệ (ADR 0048/0051).

## 1. Checklist bật profile production

Đặt trong `.env` (hoặc secret store) rồi restart server:

| Biến | Giá trị production | Vì sao |
|------|--------------------|--------|
| `AI_ADMIN_TOKEN` | Secret ngẫu nhiên, lấy từ secret store | Bắt buộc cho admin và `/metrics` |
| `AI_AGENT_TOKEN` | Secret khác admin token | Bắt buộc cho chat, agent và `/v1/models` |
| `AI_A2A_TOKEN` hoặc `AI_A2A_TENANTS` | Credential inbound | Không có tenant A2A ẩn danh |
| `AI_A2A_OUTBOUND_TOKEN` | Credential peer cấp cho instance này | Chỉ dùng token gửi riêng cho discovery và dispatch. Thiếu token gửi thì từ chối gọi peer. |
| `AI_A2A_ALLOW_INSECURE_HTTP` | `0`/không đặt | Bearer outbound chỉ đi qua HTTPS; `1` chỉ là ngoại lệ development có chủ ý |
| `AI_MCP_TOKEN` | Secret riêng cho MCP | Thiếu token thì `/mcp` không được mount |
| `AGENT_SANDBOX_RUNTIME` | `docker` + `AGENT_SANDBOX_IMAGE=<image đã duyệt>` | OS boundary cho tool execution |
| `AGENT_SANDBOX_REQUIRE_ISOLATION` | `1` (mặc định) | Từ chối chạy nếu container runtime không bật (fail closed) |
| `AGENT_CHECKPOINT_BACKEND` | `sqlite` hoặc `postgres` (+ `AGENT_CHECKPOINT_URL`) | Durable resume sau restart |
| `AGENT_CHECKPOINT_REQUIRED` | `1` | Từ chối rơi về memory im lặng |
| `AGENT_MAX_CONCURRENT_RUNS` | `2`–`8` tuỳ RAM/GPU | Trần burst nhiều session cho **mọi** entry point chạy graph (execute, approve, desktop-ack), hết slot trả 503 |
| `AGENT_RATE_LIMIT_PER_MINUTE` | `60`–`300` tuỳ client | Chặn vòng lặp client lỗi, trả 429 + `Retry-After` |
| `AGENT_OBSERVABILITY` | `1` (+ `AGENT_OTLP_ENDPOINT` nếu có collector) | Bật counter/histogram cho cảnh báo bên dưới |

Kiểm tra sau khi bật:

```powershell
python AIAssistant/scripts/verify_models.py --require-all   # pin model, exit 0
python AIAssistant/scripts/generate_sbom.py --output sbom.json
```

Log khởi động **không được** có `Checkpoint backend unavailable` hay
`Using MemorySaver`; có nghĩa là cổng chưa ăn.

## 1.1 Dữ liệu lưu cục bộ (threat model hiện tại)

Trước khi khởi động trên hồ sơ cũ, thực hiện [quy trình chuyển đổi
đồng loạt](../../Docs/UPGRADE.md) khi đã dừng ghi. Khóa mặc định Windows
cần có lớp bảo vệ DPAPI. Kiểm tra từng ID yêu cầu, phiên và chủ sở hữu
của hàng đợi. Không còn tự di chuyển cơ sở dữ liệu khi nạp dịch vụ.

Trong thư mục dữ liệu AIAssistant, `Cache/tasks.sqlite` (message/result/metadata/event log) và
`pending_agent_actions.json` (đối số tool, bước suy luận, ngữ cảnh chờ duyệt)
được mã hoá **at-rest theo field** bằng AES-256-GCM (ADR 0027): envelope
`enc:v1:<base64(nonce||ciphertext)>`. Từ ADR 0037, associated data mang **id
của dòng** (`task.v2:<id>:<field>`, `event.v2:<id>:data`) nên một giá trị bị
chép sang dòng khác **không mở được**; và mỗi dòng mang thêm một **identity
bundle đã seal** (`owner`, `classification`, `status`, `context_id`, `origin`)
để các cột quyết định *ai được đọc dòng này* không còn là plaintext có thể
sửa ngoài nền tảng — store đối chiếu và **từ chối dòng** nếu lệch.

Một state đã seal bằng định dạng cũ (chỉ ràng buộc theo tên cột) được store
**từ chối mở**. Người vận hành kiểm tra bản sao nguồn trước khi chuyển đổi ngoại tuyến.

```powershell
python AIAssistant/scripts/migrate_state_row_binding.py --verify   # xem trạng thái
python AIAssistant/scripts/migrate_state_row_binding.py             # re-bind một lần
```

Cột chỉ mô tả (`id`, `status`, `owner`, `context_id`, `classification`,
`origin`, timestamp) vẫn plaintext để SQL filter/retention/tenant còn chạy
trên chỉ mục thật — nhưng chúng **không còn là nguồn sự thật**: identity
bundle đã seal mới là, và store kiểm tra mỗi lần đọc.

`Cache/` cũng đã được niêm phong (ADR 0028) — **cùng một key**: `chunks.pkl`
(nội dung tài liệu + ảnh base64), `bm25.pkl` và `faiss_index.bin` được seal
bằng AES-256-GCM, nên **bản sao volume dữ liệu không mang theo corpus tài
liệu ở dạng đọc được**. Tên file giữ nguyên để không đổi đường dẫn, nhưng
**nội dung không còn là pickle** — đừng mở bằng công cụ khác. Cache không
xác thực được (sai key, bị sửa, hoặc cache của version cũ) sẽ bị **dựng
lại**; cache là artifact dẫn xuất nên cái giá chỉ là thời gian.

**Key** lấy theo thứ tự, và mọi nhánh đều **fail closed** (server không khởi
động được nếu key hỏng — đó là chủ ý, vì một key sinh lại sẽ làm mọi state cũ
không đọc được):

| Nguồn | Dùng khi | Ghi chú |
|-------|----------|---------|
| `AI_STORAGE_KEY` | production có secret store | `base64:<url-safe>` / `hex:<digits>` / base64 trần; phải giải ra đúng 32 byte |
| `AI_STORAGE_KEY_FILE` | production mount secret file | File thiếu/không đọc được → **abort lúc khởi động**, không sinh key thay thế |
| tự sinh một lần | desktop single-user | `%LOCALAPPDATA%\3d-reconstruction\ai_assistant.key` dùng user-scope **DPAPI** trên Windows; POSIX dùng `$XDG_CONFIG_HOME/3d-reconstruction/ai_assistant.key` với mode 0600 — đều **ngoài** `APP_DATA_DIR` nên backup volume không tự mang theo key |

Vì vậy, trước khi coi deployment là production:

- **backup key cùng quy trình backup volume** — mất key là mất state, và
  chính sách đó là *fail closed* chứ không phải *cache miss*;
- đặt `APP_DATA_DIR` trên volume được mã hoá toàn đĩa (BitLocker/LUKS) và chỉ
  cấp quyền cho account chạy service — mã hoá field-level **không** thay thế
  mã hoá ở tầng volume, nó chỉ phủ các field nêu trên;
- không mount chung volume dữ liệu giữa nhiều tenant hoặc giữa host/container
  không cùng trust boundary;
- mã hoá backup của volume; coi bản backup là dữ liệu RESTRICTED;
- không đưa `tasks.sqlite`/`pending_agent_actions.json` vào log, ticket hay artifact
  CI.

Cơ chế này chống được sao chép volume, đọc backup và account khác trên cùng
máy; **không** chống được attacker đã chạy được code dưới user đó (trên Windows
họ có thể gọi DPAPI dưới cùng account). Windows desktop đã dùng DPAPI để giữ
khóa local (ADR 0061); tích hợp xoay khoá tự động qua KMS vẫn chưa có. Quy
trình re-key offline có ở mục 1.2:
[`Docs/adr/0027-at-rest-encryption-local-state.md`](adr/0027-at-rest-encryption-local-state.md).

### 1.2 Xoay khoá at-rest (ADR 0030)

Khoá hiện tại **xoay được** — trước đây đổi khoá là mất toàn bộ state.
`scripts/rekey_storage.py` làm ba việc, theo đúng thứ tự:

```powershell
# 1. Kiểm tra khoá đang cầm có phải khoá state được seal không (read-only).
python AIAssistant/scripts/rekey_storage.py --verify

# 2. Xem trước sẽ xoay bao nhiêu dòng (không ghi gì).
python AIAssistant/scripts/rekey_storage.py --old-key <khoá-cũ> --new-key <khoá-mới> --dry-run

# 3. Xoay. Task store được mã hoá lại trong MỘT transaction; payload pending
#    được ghi lại nguyên tử; cache RAG bị XOÁ (nó là artifact dẫn xuất, dựng
#    lại được).
python AIAssistant/scripts/rekey_storage.py --old-key <khoá-cũ> --new-key <khoá-mới>
```

Sau đó **cài khoá mới** vào `AI_STORAGE_KEY` (hoặc `AI_STORAGE_KEY_FILE`) rồi
khởi động lại. Cho tới lúc đó app **fail closed** bằng `StorageKeyError` — đó
là chủ ý: khoá cũ không mở được state nữa, và im lặng chấp nhận state không
đọc được là tệ hơn dừng hẳn.

Quy tắc vận hành:

- **Luôn chạy `--verify` trước.** Nếu khoá không mở được state, đừng xoay —
  bạn đang cầm nhầm khoá.
- **Sao lưu volume trước khi xoay.** Công cụ báo trước số dòng sẽ bị
  mã hoá lại; nếu có sự cố, trả lại bản sao lưu.
- **Xoay là hành động của người vận hành**, không tự động: đổi khoá mà
  quên cài khoá mới là mất state.
- Cache RAG bị xoá có chủ ý — lần khởi động kế tiếp sẽ dựng lại, tốn thời
  gian chứ không mất dữ liệu.

## 2. SLO tối thiểu (khởi điểm, chỉnh theo tải thật)

Các ngưỡng dưới đây là *đề xuất khởi điểm* cho deployment nội bộ; số đo thật
phải lấy từ metrics của chính bạn. Không có con số nào ở đây được đo sẵn.

| SLO | Nguồn đo | Gợi ý |
|-----|----------|-------|
| Availability (`/readyz`) | probe của orchestrator | ≥ 99% theo tuần |
| p95 độ trễ node plan/reason/tool/reflect | `p95_latency_by_node()` (SCORECARD #2) | Theo baseline máy chạy; cảnh báo khi tăng > 30% so với tuần trước |
| Tỉ lệ 5xx | `agent_http_requests_total{status=~"5.."}` / tổng | < 1% giờ cao điểm |
| Tỉ lệ throttle | `rate(agent_http_throttled_total[5m])` | < 5% request; cao hơn là quá tải hoặc client lỗi |
| Recovery cancel-to-stop | p95 `agent_recovery_seconds` (SCORECARD #4) | < 2s |
| Nguyên vẹn artifact | log `ModelIntegrityError` | 0 lần |

## 3. Cảnh báo (Prometheus) & Stack Observability (OTel + Loki + Tempo + Grafana)

Khởi chạy đầy đủ pipeline **Metrics → Prometheus**, **Logs → Loki**, **Traces & TraceQL → Tempo**
và dashboard **PromQL + LogQL + TraceQL** trong Grafana qua overlay Compose:

```powershell
cd AIAssistant
# Desktop-local (Qt/Python server chạy trên host -> localhost:4318)
docker compose -f compose.observability.yaml up -d

# Full-container (chạy cả ai-assistant trong Docker)
docker compose -f compose.yaml -f compose.observability.yaml -f compose.observability.app.yaml up -d
```

- **Grafana:** `http://127.0.0.1:3000` (dashboard *AI Assistant — Production Observability (PromQL + LogQL + TraceQL)*,
  datasource `Prometheus`, `Loki`, `Tempo` đã provisioning sẵn với liên kết chéo
  `trace_id` ↔ logs ↔ metrics ↔ service map; đặt `GRAFANA_ADMIN_PASSWORD` trong `.env` cho môi
  trường dùng chung).
- **Prometheus:** `http://127.0.0.1:9090` (scrape `otel-collector:8889`, `tempo:3200`, `loki:3100`; bật remote-write receiver cho Tempo `metrics_generator`; rules ở
  `observability/prometheus/alerts.yml`).
- **Loki:** `http://127.0.0.1:3100` (nhận OTLP native tại `/otlp/v1/logs`,
  `allow_structured_metadata: true`, LogQL rules ở `observability/loki/rules/fake/ai-assistant-logs.yml`).
- **Tempo:** `http://127.0.0.1:3200` (nhận OTLP gRPC từ Collector ở `tempo:4317`, hỗ trợ TraceQL search/metrics và `metrics_generator`).
- **OTel Collector:** `http://127.0.0.1:4318` (HTTP) / `:4317` (gRPC), health check `:13133`.

Nếu muốn Prometheus scrape **trực tiếp** endpoint `/metrics` của ứng dụng (song song
hoặc thay cho OTLP push): `/metrics` dùng admin guard — cấu hình `bearer_token_file`
/ `credentials_file` trỏ tới secret chứa `AI_ADMIN_TOKEN`; không đưa token trực tiếp
vào file cấu hình được commit hoặc command line (xem job mẫu `ai-assistant-direct`
trong `observability/prometheus/prometheus.yml`).

```promql
# Client bị chặn liên tục — xem peer nào, đừng nới limit ngay
sum by (surface) (rate(agent_http_throttled_total[5m])) > 0.5

# Hết slot run (503 do budget): điều tra tải, không phải lỗi hệ thống
sum(rate(agent_http_requests_total{status="503"}[5m])) > 0.1

# Trade-off: tỉ lệ lỗi tổng
sum(rate(agent_http_requests_total{status=~"5.."}[5m]))
/
sum(rate(agent_http_requests_total[5m])) > 0.01
```

Log-based (chưa có counter riêng, xác nhận trước khi trông cậy):

- `ModelIntegrityError` / `does not match the pinned SHA-256` → dừng rollout,
  chạy mục 4.5; **không** tắt verify.
- `Sandbox isolation is required by policy` → runtime docker chết; xem mục 4.4.
- `Checkpoint backend unavailable` khi `AGENT_CHECKPOINT_REQUIRED=1` → startup
  đã fail (đúng thiết kế); khi =0 là đang chạy memory, không durable.

### Cảnh báo Slack và chỉ số khi tác vụ lỗi

Overlay `compose.observability.app.yaml` đặt `ALERT_PROMETHEUS_URL=http://prometheus:9090`.
Khi chạy trên host, dùng `http://127.0.0.1:9090` nếu Prometheus chạy cục bộ.
Đặt `OTEL_SERVICE_NAME=ai-assistant` và `OTEL_RESOURCE_ATTRIBUTES=deployment.environment=local`
khớp với môi trường cần theo dõi. Bỏ URL để tắt truy vấn khi tác vụ lỗi.
Mỗi thông báo dùng dữ liệu 5 phút theo dịch vụ và môi trường. Khi đã cấu hình
Prometheus, bảng tác vụ giữ tất cả dòng phù hợp với loại lỗi, kể cả khi
truy vấn hết hạn. Tác vụ vẫn gửi đến các kênh đã cấu hình.

Để bật cảnh báo thật cho stack local, cấu hình hai biến Slack của relay như
bên dưới rồi chạy từ `AIAssistant/`. Giữ cả hai tệp Compose trong các lần
cập nhật. Chạy lại Alertmanager chỉ với tệp cơ sở sẽ trở về `default-null`.

```powershell
docker compose -f compose.observability.yaml -f compose.observability.slack.yaml up -d --build
docker compose -f compose.observability.yaml -f compose.observability.slack.yaml exec alertmanager amtool --alertmanager.url=http://localhost:9093 config routes show
docker compose -f compose.observability.yaml -f compose.observability.slack.yaml exec alert-relay python -c "import sqlite3; print(sqlite3.connect('/app/data/alerts.sqlite').execute('select count(*) from pending').fetchone())"
```

Kiểm tra receiver `slack-alerts` và số tin chờ. Nếu số tin chờ tăng liên tục,
kiểm tra log relay, quyền của bot, kết nối Slack và dung lượng volume.
Không dùng overlay local cùng overlay production.

Bảng Slack của relay giữ đủ 43 dòng kèm ngưỡng và thời gian duy trì.
⚪ N/A nghĩa là thiếu dữ liệu, lỗi truy vấn hoặc ngoài phạm vi môi trường.
Khi có dữ liệu, bảng ưu tiên giá trị của sự cố khi phát sinh và lấy các
chỉ số khác lúc gửi. Mỗi quy tắc lấy giá trị bất lợi nhất trong phạm vi dịch vụ
và môi trường, kèm số liệu hạ tầng chung. Cột `For` là thời gian quy tắc
yêu cầu duy trì. ❌ là vi phạm ngưỡng, ✅ là đạt. Một chỉ số có thể có ❌
trước khi đủ thời gian hoặc lưu lượng để Prometheus kích hoạt cảnh báo.
Khi thay đổi quy tắc, cập nhật `adapters/alert_snapshot.py` và ngưỡng tác vụ
trong `domain/notifications.py`. Nếu Prometheus lỗi, relay vẫn gửi sự cố.
Tốc độ HTTP 503 chỉ được suy ra là 0 khi có dữ liệu về tốc độ HTTP cùng
dịch vụ và môi trường. Phân vị và tỷ lệ cần mẫu thực. Hai quy tắc SLO
yêu cầu ít nhất 100 lượt trong cửa sổ tương ứng. Các chỉ số hạ tầng máy
chủ và container cần nguồn dữ liệu như node-exporter và cAdvisor.

Overlay production chạy `alert-relay` độc lập bằng cùng image với ứng dụng.
Build lại image khi nâng cấp. Giữ `ALERT_WEBHOOK_URL_FILE` cho đích vận hành cũ.
Giữ `SLACK_BOT_TOKEN` và `SLACK_CHANNEL_ID` của tác vụ trong `.env`. Đặt
`SLACK_ALERT_CHANNEL_ID=C0D072V7TEJ` cho cảnh báo và thông báo phục hồi.
Bot hiện có cần quyền gửi tin vào kênh này. Compose lấy `SLACK_BOT_TOKEN`
từ môi trường hoặc `.env` và cấp cho relay dưới dạng secret `alert_slack_token`.
Relay không nhận toàn bộ `.env` và không chuyển sang kênh tác vụ khi thiếu đích.

Khi khởi động lần đầu, `alert-token-init` tạo token nội bộ ngẫu nhiên trong
volume `alert_auth`. Alertmanager và relay chỉ đọc volume này sau khi khởi tạo
thành công. Các lần khởi động tiếp theo dùng lại token. Không cần tạo tệp
token thủ công. Giữ volume khi thay container.

Alertmanager gửi song song đến đích cũ và `/alerts` trong mạng Docker.
Relay chỉ gửi đến kênh `SLACK_ALERT_CHANNEL_ID`. Kiểm tra đích cũ có chuyển tiếp cùng
kênh hay không trước khi bật. Trạng thái trong volume `alert_state` giúp tránh
gửi lại sau khi khởi động lại. Giữ volume khi thay container. Relay phản hồi
thành công sau khi ghi hàng đợi SQLite. Khi Slack từ chối bảng, relay gửi
dạng văn bản. Tin chưa gửi được sẽ được thử lại sau 15 giây hoặc khi có
đợt mới. Relay giữ thứ tự phát sinh và phục hồi theo sự cố. Chỉ chạy một
relay cho mỗi volume. Nếu mất kết nối sau khi Slack nhận nhưng trước khi
xóa bản ghi, tin có thể lặp. Chu kỳ nhắc là 4 giờ.

Kiểm tra bằng `python -m unittest tests.unit.test_promql_alerts` từ
`AIAssistant/` với `PYTHONPATH=src`. Bộ kiểm thử dùng Slack giả lập.
Khi chuyển đổi, kiểm tra cả hai đích nhận trạng thái phát sinh và phục hồi.
Nếu cần quay lại, khôi phục cấu hình Alertmanager chỉ có `ops-webhook` trước
khi dừng relay. Không xóa đích cũ trong giai đoạn chuyển đổi.

### 3.1 Gửi trace production đến Langfuse và LangSmith

Mặc định hai đích đều tắt. Overlay `compose.observability.dual.yaml` dùng
[Langfuse Cloud EU v4](https://langfuse.com/integrations/native/opentelemetry)
và [LangSmith EU](https://docs.langchain.com/langsmith/trace-with-opentelemetry).
Xác nhận vùng dữ liệu trước khi bật. Nếu dùng vùng khác, đổi hai URL HTTPS trong
`observability/otel-collector/dual.yaml` và cập nhật kiểm thử endpoint tương ứng.
Collector tự nối `/v1/traces`.

1. Tạo project Langfuse và đăng ký agent LangSmith cho môi trường `production`.
   Sao chép hai mẫu `observability/otel-collector/*.example.yaml` ra ngoài repo,
   thay mọi `replace-me` bằng thông tin của từng dịch vụ. Langfuse dùng Bearer
   secret key và project ID. LangSmith dùng API key và agent ID, không thêm
   `Langsmith-Project` cùng hai header agent. Giới hạn quyền đọc cho Collector và score-relay nếu bật.
2. Đặt `LANGFUSE_HEADERS_FILE` và `LANGSMITH_HEADERS_FILE` thành đường dẫn tuyệt
   đối tới hai file. Collector và score-relay tùy chọn nhận file qua Compose secrets. Không đặt
   khóa vào `.env` vì container ứng dụng đọc file này. Giữ SDK trực tiếp tắt
   cả khi rollback. Cấu hình sẵn token ứng dụng, `GRAFANA_ADMIN_PASSWORD` và
   `ALERT_WEBHOOK_URL_FILE`, `SLACK_BOT_TOKEN` và `SLACK_ALERT_CHANNEL_ID`
   của stack production.
3. Từ `AIAssistant/` trên PowerShell, kiểm tra cấu hình rồi khởi động.

```powershell
$base = @('-f','compose.yaml','-f','compose.observability.yaml',
          '-f','compose.observability.app.yaml','-f','compose.observability.production.yaml')
$dual = $base + @('-f','compose.observability.dual.yaml')
docker compose @dual config --quiet
if ($LASTEXITCODE -eq 0) { docker compose @dual up -d }
```

Collector giữ pipeline Tempo riêng. Nhánh ngoài nhận toàn bộ span đã cho phép
của `ai-assistant` trong production, độc lập với tail sampling của Tempo.
Trace ID, quan hệ cha–con trong agent, thời gian, trạng thái và loại thao tác
được giữ lại. `agent.session` là gốc thay cho HTTP. Tên tool động được chuẩn hóa.
Mặc định Input/Output trống. Khi được phép gửi nội dung lên cả hai dịch vụ,
đặt `AGENT_CLOUD_TRACE_CONTENT=1` trong `.env`, tạo lại Collector và khởi động lại
AI Server. Giữ `AGENT_TRACE_PAYLOADS=0` và SDK LangSmith trực tiếp tắt.
Với desktop Windows, dùng `docker compose -f compose.yaml -f compose.observability.yaml -f compose.observability.dual.yaml up -d --no-deps otel-collector`
rồi nạp lại server từ desktop. Đặt về `0` và lặp lại để tắt. Thay đổi chỉ áp dụng cho trace mới.
`agent.session` chứa câu hỏi và câu trả lời cuối, `agent.route` nhận yêu cầu và `agent.build_plan` ghi kế hoạch nhiều bước.
Các bước khác chỉ gửi trường được phép. Không xuất lịch sử, tham số công cụ,
metadata phiên, exception, log hoặc metric. Bộ lọc che các mẫu khóa, email và IPv4
đã biết, không bảo đảm nhận diện mọi bí mật trong văn bản. Dữ liệu dài có thể bị cắt.
Span có link bị loại. Không dùng trace làm sổ thanh toán.

**Đọc trace qua Collector.** Ứng dụng gửi OTLP tới Collector. Trace vào
Tempo và nhánh `traces/agent` xuất sang Langfuse cùng LangSmith. Prometheus
thu metrics và Loki nhận logs qua hai pipeline độc lập. Giữ khóa cloud
ngoài ứng dụng. Không bật thêm SDK xuất trực tiếp.

- `agent.session` có tags `production`, `agent`. `topic` phân loại theo tool
  đã yêu cầu, ưu tiên `application_action`, `rag_search`, `web_search`,
  sau đó `tools` và `conversation`. `memory_recalled` cho biết có dữ liệu
  được nhớ lại, không chứng minh agent đã làm theo dữ liệu đó.
- `plan_completion` là điểm tiến độ từ 0 đến 1, bằng số bước liên tiếp
  được duyệt trong kế hoạch hiện hành chia cho tổng bước. Bỏ trống khi
  không có kế hoạch. Overlay dual ghi điểm trong metadata OTLP. Để
  ghi cả Scores và Feedback, bật overlay scores bên dưới.
- `tool_call_count` đếm yêu cầu trong lịch sử phiên, `tool_result_count`
  đếm kết quả. Trả lời trực tiếp trong kế hoạch dùng thao tác nội bộ
  `answer_direct`. Span `agent.execute` điều phối các span `agent.tool` con.
  Span `agent.await_ack` xử lý phản hồi của Qt. Trạng thái `pending_ui_action` hoặc
  `pending_approval` nghĩa là đang chờ xác nhận. Khi có phản hồi và tiếp tục
  graph, `agent.resume` nối với span đã lưu và chứa kết quả xác nhận đã lọc.
  Khi bật nội dung, đối chiếu `current_step_index`
  và `plan_step_index` từ 0. Kết quả chỉ gồm trạng thái, số mục và mã trả về.
- Tên prompt gồm `plan` để phân loại khi cần, `answers` để tổng hợp theo
  nhóm và `response` để trả lời dạng stream. Không gửi system prompt hay bộ nhớ. Tên không tự tạo phiên bản
  trong Prompt Management. TTFT đo đến token hiển thị đầu tiên, trước khi gộp
  delta. Chỉ streaming thực mới có TTFT. Langfuse nhận thời điểm ISO UTC,
  LangSmith nhận `ttft_ms` trong metadata.
- Backend báo `llama_cpp` hoặc `openai_compatible`. Đặt `AGENT_TRACE_MODEL`
  nếu cần tên model công khai khác. Bảng `AGENT_MODEL_PRICES_USD` trong
  `.env` ánh xạ đúng tên tới giá USD trên một triệu token đầu vào và đầu ra.
  Ví dụ giả định `AGENT_MODEL_PRICES_USD='{"example-model":[1,2]}'`
  cho 100 token vào và 50 token ra là 0,0002 USD. Thiếu giá hoặc chỉ có
  token ước tính thì ứng dụng bỏ qua cost. Langfuse nhận `cost_details`,
  LangSmith nhận `cost_usd` trong metadata và token cho bảng giá riêng.
  Giá hai chiều chưa tính chiết khấu cache hay bậc giá. Khởi động lại AI
  Server sau khi đổi.

**Điểm tiến độ qua Collector.** Để tạo [Langfuse Scores](https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-sdk)
và [LangSmith Feedback](https://docs.langchain.com/langsmith/smith-api/feedback/create-feedback),
thêm overlay sau `dual`. Chỉ dùng với hai đích EU ở trên. Kiểm tra quyền
ghi score, feedback và môi trường trong file header LangSmith. `local`
vẫn gửi dữ liệu lên cloud. Không đổi nhãn OTel để thay thế việc chọn
đúng project. Xem [giá và hạn mức](https://www.langchain.com/pricing).

```powershell
# Desktop. Nếu chạy cả stack production, giữ biến $dual đã lập ở trên.
$dual = @('-f','compose.yaml','-f','compose.observability.yaml','-f','compose.observability.dual.yaml')
$scored = $dual + @('-f','compose.observability.scores.yaml')
docker compose @scored config --quiet
if ($LASTEXITCODE -eq 0) { docker compose @scored up -d --build --no-deps score-relay }
if ($LASTEXITCODE -eq 0) { docker compose @scored up -d --no-deps otel-collector }
```

Collector lọc riêng các span phiên và tiếp tục có điểm, chỉ giữ thuộc tính
số `agent.ai.plan_completion`. Relay nhận từng span qua OTLP JSON trên mạng
riêng, không mở cổng host. Hai hàng đợi độc lập thử lại trong 300 giây khi
API tạm lỗi hoặc chưa thấy run. ID điểm cố định theo trace và span để chống
ghi trùng. Mỗi lần dừng chờ xác nhận và mỗi lần tiếp tục có điểm riêng.
Đây là điểm tiến độ, không thay thế đánh giá đúng sai. Theo dõi
`otlphttp/langfuse_scores` và `otlphttp/langsmith_scores` trên Collector.
Khi đổi khóa, tạo lại cả score-relay lẫn Collector. Để tắt ghi điểm,
chạy `docker compose @dual up -d --no-deps otel-collector` trước rồi
`docker compose @scored stop score-relay`. Không xóa dịch vụ khác của project.

**Kiểm tra trước khi mở traffic.** Trên Docker Desktop với môi trường Python
của ứng dụng (gồm PyYAML và OTLP HTTP exporter), đặt `$env:PYTHONPATH="src"`
rồi chạy `python scripts/smoke_dual_export.py` để thử Collector
với hai máy chủ giả trên loopback và khóa mẫu. Sau khi triển khai, chạy một phiên
agent với dữ liệu giả, đối chiếu trace ID bên Tempo và hai dashboard, kiểm tra
cây span và kiểm tra Input/Output theo chế độ đã chọn. Đối chiếu 16 ký tự hex cuối của run ID LangSmith (bỏ dấu gạch nối) với observation ID Langfuse. Theo dõi từng exporter bằng
`sum by (exporter) (increase(otelcol_exporter_sent_spans[5m]))` và
`sum by (exporter) (increase(otelcol_exporter_send_failed_spans[5m]))`.
Nếu gặp 401/403, kiểm tra vùng, khóa và quyền. Với 400/409, kiểm tra agent ID
và trạng thái đăng ký. Mỗi đích có hàng đợi RAM 256 batch và thử lại lỗi tạm
thời tối đa 90 giây. Có thể mất span khi đầy hàng đợi, hết hạn hoặc restart.

**Xoay khóa** bằng cách thay file rồi chạy
`docker compose @dual up -d --no-deps --force-recreate otel-collector`.
Xác minh cả hai đích trước khi thu hồi khóa cũ. Để tắt cả hai, chạy
`docker compose @base up -d --no-deps --force-recreate otel-collector ai-assistant`.

## 4. Quy trình

### 4.1 Chỉnh quota (rate limit / run budget)

1. Xác định nguồn: 429 (rate limit) hay 503 (hết slot).
2. Nới bằng env rồi restart: `AGENT_RATE_LIMIT_PER_MINUTE`,
   `AGENT_MAX_CONCURRENT_RUNS`. Không cần deploy code.
3. Rate limiter là **per-process**: chạy nhiều replica thì giới hạn thật nằm ở
   ingress/reverse proxy — đặt ở đó trước, env chỉ là lớp trong cùng.
4. Probe `/livez`, `/readyz` được miễn 429; nếu chúng đỏ thì không phải limiter.

### 4.2 Checkpoint: durability, backup, retention, restore

- Backend: `sqlite` mặc định ghi tại `AIAssistant/Cache/checkpoints.sqlite`
  (`AGENT_CHECKPOINT_PATH`); `postgres`/`redis` qua `AGENT_CHECKPOINT_URL`.
- Retention: `cleanup_old_checkpoints(max_days=30, max_size_mb=50)` chạy trong
  lifespan lúc startup; file sqlite phình > 50MB sẽ được VACUUM. Giữ nguyên
  hành vi này trừ khi có lý do đo được.
- Tuổi của thread được suy ra từ checkpoint UUIDv6 mới nhất. Age pass chỉ xóa
  toàn bộ thread đã bất hoạt quá hạn; thread còn hoạt động giữ nguyên chuỗi,
  còn id legacy/custom không chứng minh được tuổi thì được giữ fail-closed.
  Size cap vẫn là giới hạn khẩn cấp độc lập và có thể loại thread cũ nhất.
- Backup sqlite: dừng server (hoặc `sqlite3 checkpoints.sqlite ".backup <đích>"`)
  rồi copy file — copy nóng có thể ra bản hỏng.
- Backup postgres: `pg_dump` theo lịch của bạn; restore là quy trình của DBA.
- Restore sqlite: thay file khi server dừng, start lại với
  `AGENT_CHECKPOINT_REQUIRED=1`, chạy lại một phiên đã hủy trước đó để xác
  nhận resume.

### 4.3 Cổng checkpoint từ chối khởi động

`RuntimeError: AGENT_CHECKPOINT_REQUIRED=1 refuses the in-memory checkpointer`
→ đặt `AGENT_CHECKPOINT_BACKEND=sqlite|postgres|redis`. Backend cấu hình hỏng
(`RuntimeError: … failed to initialize`) → xem nguyên nhân chuỗi `from` trong
log (đường dẫn/DSN/package thiếu). Cả hai trường hợp là fail closed có chủ
đích: sửa cấu hình, không hạ cổng trừ khi chấp nhận mất durability.

### 4.4 Sandbox isolation

- Cổng `AGENT_SANDBOX_REQUIRE_ISOLATION` **mặc định là `1`**: một deployment
  không cấu hình gì vẫn chạy tool trong container. Local runtime (không
  container) là đường *không có OS boundary* — allow-list chỉ lọc lệnh, còn
  `cmake -P`/`ctest`/`pytest` vốn dĩ thực thi code — nên nó phải là một quyết
  định được viết ra, không phải một mặc định.
- Trên host, bật `AGENT_SANDBOX_RUNTIME=docker` + image đã duyệt trước khi bật
  `AGENT_SANDBOX_REQUIRE_ISOLATION=1`. Trong `compose.yaml`, runtime
  `container` chạy lệnh ngay trong service container hiện tại và chỉ được
  chấp nhận khi quan sát được marker Docker/Kubernetes; Docker socket của
  host không được mount.
- Desktop một người dùng (loopback) không có Docker: khai báo rõ
  `AGENT_SANDBOX_REQUIRE_ISOLATION=0` trong `AIAssistant/.env` (file này được
  `load_local_dotenv(PACKAGE_ROOT)` nạp khi compose) hoặc trong environment
  của tiến trình Qt.
- Docker argv đã cố định `--network none`, `--cap-drop ALL`,
  `--security-opt no-new-privileges`; thêm cờ nới quyền là thay đổi bảo mật —
  cần review riêng.
- Khi lệnh bị từ chối vì policy: sửa lệnh/allow-list hoặc image; **không**
  hạ `AGENT_SANDBOX_REQUIRE_ISOLATION` để "chạy tạm".

### 4.5 Luân chuyển pin model (ADR 0023)

1. Chọn commit mới trên Hugging Face; lấy SHA-256 nội dung từ tree API
   (`?expand=true`, trường `lfs.oid`) hoặc hash file đã tải:
   `Get-FileHash -Algorithm SHA256 <file>`. Không dùng `x-linked-etag`.
2. Cập nhật **cùng lúc** `AIAssistant/config/models.toml` và hằng số tương ứng
   trong `src/ai_assistant/config/model_registry.py`.
3. `python AIAssistant/scripts/verify_models.py --require-all` → exit 0.
4. Chạy eval có so sánh: tải artifact `model-in-loop-report` của CI gần nhất,
   rồi `python AIAssistant/evals/run_model_in_loop_eval.py --model-path <gguf>
   --baseline <report.json>` — tụt quá `--baseline-tolerance` (mặc định 5%)
   thì dừng, điều tra trước khi rollout.

### 4.6 Chuỗi cung ứng định kỳ (mỗi release)

```powershell
cd AIAssistant
uv pip compile requirements.txt --python-version 3.11 --universal --generate-hashes -o requirements.lock
uv pip compile requirements-test.txt --python-version 3.11 --universal --generate-hashes -o requirements-test.lock
uv pip compile requirements-eval.txt --python-version 3.11 --universal --generate-hashes -o requirements-eval.lock
python scripts/dependency_audit.py
python scripts/generate_sbom.py --output sbom.json
git diff requirements.lock requirements-test.lock requirements-eval.lock   # review version nhảy có chủ đích
```

CI job `test` cài `requirements-test.lock` bằng `pip install --require-hashes`
— hash lệch thì job đỏ ngay ở bước install, trước cả khi test chạy. Nếu pip
báo `THESE PACKAGES DO NOT MATCH THE HASHES`, dừng lại: hoặc wheel bị
republish (điều tra trước khi cập nhật hash), hoặc lock sinh từ index khác.
Sửa range trong `requirements*.txt` mà quên regenerate lock thì
`test_lockfile_sync` (trong suite CI) đỏ kèm tên requirement — không có
đường "cài bộ cũ trong im lặng". Hash ở đây chứng minh *danh tính artifact*,
không phải provenance: nếu audit cần provenance thì phải bật
attestation (GitHub artifact attestations hoặc cosign/SLSA) — repo này chưa
bật, ghi nhận thay vì giả vờ có.
SBOM (171 distribution kèm hash + 6 artifact model) cũng được CI ghi thành
artifact `aiassistant-sbom` mỗi lần chạy `agent-evals.yml`; diff SBOM giữa
hai release là cách kiểm tra dependency trôi.

`dependency_audit.py` là entry point dùng chung cho local và GitHub Actions;
nó quét cả 5 lock và dùng đúng danh sách ngoại lệ có lý do trong source. Để
bắt CVE mới trước khi push, cài cả hai hook một lần tại repository root:

```powershell
pip install --require-hashes -r AIAssistant/requirements-test.lock
pre-commit install --hook-type pre-commit --hook-type pre-push
pre-commit run --hook-stage pre-push ai-assistant-dependency-audit
```

Audit cần mạng để đọc vulnerability database. Không dùng `SKIP` cho hook này;
nếu advisory mới làm hook đỏ, nâng dependency hoặc ghi nhận ngoại lệ theo mã
cụ thể, điều kiện khai thác và kiểm soát bù trong `dependency_audit.py`.

### 4.7 Eval & regression

- CI (`agent-evals.yml`) chạy tool eval (16 case, gồm adversarial),
  agentic eval (12 nhóm, 27 scenario/136 case; A2A built-in luôn chạy,
  gồm gateway policy; case LangSmith tuỳ chọn báo *not run*), RAG framework eval
  (4 case song ngữ; RAGAS precision/recall + DeepEval retrieval-F1, không gọi
  judge/API ngoài) và model-in-loop
  (ADR 0053 mở rộng từ 24 lên 32 case planner cân bằng vi/en × bốn kind cộng
  thêm 16 case freshness production độc lập; gate coverage 0.9 / accuracy
  tổng 0.9 / accuracy từng slice 0.75 / freshness accuracy 0.9, model pin theo
  revision). Mốc cũ của fallback 3B là 6/7 kind đúng, coverage 7/7; ADR 0048
  biến mốc đó thành gate đỏ và ADR 0050 ngăn aggregate che một slice yếu.
- Lần đo đóng gate 2026-11-03 trên artifact đúng SHA cho ma trận 24 case đạt
  23/24 (95,83%), model coverage 24/24; cả sáu slice đều đạt sàn, slice thấp
  nhất `vi:direct` đạt 3/4. Kết quả đo cục bộ ngày 2026-11-11 trên model
  7B có sẵn (`Qwen2.5-7B-Instruct-Q4_K_M.gguf`, chưa phải model 3B pin của CI):
  freshness 16/16 (100%), web_search planner 8/8 (100%), planner tổng 25/32
  (78%), model coverage 29/32 (91%).
- Muốn so theo thời gian: tải artifact `model-in-loop-report`, dùng `--baseline`
  như mục 4.5 bước 4. Eval đỏ nghĩa là hành vi đổi — điều tra, không cập nhật
  kỳ vọng cho tới khi hiểu nguyên nhân.
