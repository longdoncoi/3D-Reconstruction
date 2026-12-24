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
| `AI_A2A_OUTBOUND_TOKEN` | Credential peer cấp cho instance này | Discovery/dispatch A2A có bearer; có thể dùng chung `AI_A2A_TOKEN` chỉ trong single-tenant |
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

`tasks.sqlite` (message/result/metadata/event log) và
`pending_agent_actions.json` (đối số tool, bước suy luận, ngữ cảnh chờ duyệt)
được mã hoá **at-rest theo field** bằng AES-256-GCM (ADR 0027): envelope
`enc:v1:<base64(nonce||ciphertext)>`. Từ ADR 0037, associated data mang **id
của dòng** (`task.v2:<id>:<field>`, `event.v2:<id>:data`) nên một giá trị bị
chép sang dòng khác **không mở được**; và mỗi dòng mang thêm một **identity
bundle đã seal** (`owner`, `classification`, `status`, `context_id`, `origin`)
để các cột quyết định *ai được đọc dòng này* không còn là plaintext có thể
sửa ngoài nền tảng — store đối chiếu và **từ chối dòng** nếu lệch.

Một state đã seal bằng định dạng cũ (chỉ ràng buộc theo tên cột) được store
**từ chối mở**; người vận hành chạy một lần:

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

## 3. Cảnh báo (Prometheus) & Stack Observability (OTel + Loki + Jaeger + Grafana)

Khởi chạy đầy đủ pipeline **Metrics → Prometheus**, **Logs → Loki**, **Traces → Jaeger**
và dashboard **PromQL + LogQL + Traces** trong Grafana qua overlay Compose:

```powershell
cd AIAssistant
# Desktop-local (Qt/Python server chạy trên host -> localhost:4318)
docker compose -f compose.observability.yaml up -d

# Full-container (chạy cả ai-assistant trong Docker)
docker compose -f compose.yaml -f compose.observability.yaml -f compose.observability.app.yaml up -d
```

- **Grafana:** `http://127.0.0.1:3000` (dashboard *AI Assistant — Observability*,
  datasource `Prometheus`, `Loki`, `Jaeger` đã provisioning sẵn với liên kết chéo
  `trace_id` ↔ logs ↔ metrics; đặt `GRAFANA_ADMIN_PASSWORD` trong `.env` cho môi
  trường dùng chung).
- **Prometheus:** `http://127.0.0.1:9090` (scrape `otel-collector:8889`, rules ở
  `observability/prometheus/alerts.yml`).
- **Loki:** `http://127.0.0.1:3100` (nhận OTLP native tại `/otlp/v1/logs`,
  `allow_structured_metadata: true`).
- **Jaeger:** `http://127.0.0.1:16686` (nhận OTLP gRPC từ Collector ở `jaeger:4317`).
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
