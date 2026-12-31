# Kiến trúc `src/` — định nghĩa và trạng thái "10/10"

> Tài liệu này là **hợp đồng đo được** cho kiến trúc phía C++ (`src/`, `tests/`).
> Nó không tuyên bố một điểm số: mỗi tiêu chí dưới đây đều gắn với một
> lệnh kiểm chứng và một ngưỡng, ai cũng chạy lại được.
>
> Lịch sử: phía Python (`AIAssistant/`) có thang điểm 10/10 riêng
> (`AIAssistant/Docs/adr/0021`, `0022`). Phía C++ **không** có thang điểm
> mang tính đánh giá — chỉ có bộ gate. Tài liệu này chuyển "10/10" thành
> một danh sách tiêu chí có thể chứng minh hoặc bác bỏ.

## 1. Bốn gate (đã có sẵn, bắt buộc xanh)

| # | Gate | Lệnh | Chứng minh điều gì |
|---|------|------|-------------------|
| 1 | Ranh giới kiến trúc | `cmake -DSOURCE_DIR=<repo> -P tests/CheckArchitectureBoundaries.cmake` | 16 nhóm luật: plugin↔service, service↔app, confinement của singleton, khớp heavy/light PCH, `src/utils` không heavy SDK, teardown có biên (không `waitForFinished()` trần), event filter phải gỡ được, không dò cửa sổ shell, blocking I/O không qua pool không sở hữu, include path của plugin không chứa `src/core`, **mỗi lời gọi inference phải đi qua exception guard**, plugin không ghi vào `ServiceRegistry`, `IAIService` không phơi loader đồng bộ, **bề mặt công khai không include header nội bộ**, **`src/core` không phụ thuộc ngược lên services/app/modules** |
| 2 | Bộ test | `ctest --test-dir build -C Release --output-on-failure` | Hành vi quan sát được của toàn bộ hợp đồng đã test (51 CTest entry: 44 executable + 7 CMake-script test) |
| 3 | Coverage gate | `python tests/coverage_gate.py` | Mọi TU đo được có floor riêng; không TU nào "thoát" khỏi phép đo; **floor không được hạ** dưới baseline đã commit; floor là **giá trị nhỏ hơn** trong hai môi trường tham chiếu (local VS 17.12/Qt 6.9.3 và CI VS 18/Qt 6.5.3) vì PDB gán số dòng thực thi khác nhau cho cùng một file nguồn |
| 4 | Mutation check | `python tests/mutation_check.py` | Mọi quyết định bảo vệ (guard) đã được *ghim*: đảo quyết định → test phải đỏ (129 mutant) |

**Tiền kiểm của gate 4 (đóng 2026-10-22).** Gate 4 từng **chết âm thầm**: một mutant trỏ vào `src/core/ServiceRegistry.h` sau khi file đã chuyển sang `src/include/`, nên script abort bằng `FileNotFoundError` *sau* khi pre-flight đã xanh — trông như gate đã chạy và không báo gì. Ba commit mang theo mutant hỏng, và tuyên bố "52/52 mutant ✅" chưa từng được kiểm chứng.

Nay gate 4 **tự kiểm mục tiêu của mình TRƯỚC khi rebuild bất cứ thứ gì**:

* mỗi mutant phải trỏ vào một file **tồn tại**;
* mỗi anchor phải xuất hiện **đúng một lần**;
* mỗi file header-only mang quyết định phải có **ít nhất một mutant** (xem §4.9).

Sai → gate **đỏ ngay lập tức** với danh sách mutant hỏng, thay vì im lặng bỏ sót.

Chi tiết cách chạy, biến môi trường và bảng số đo: `tests/README.md`.

## 2. Tiêu chí "10/10" — mỗi tiêu chí phải trả lời được câu hỏi phản ví dụ

> **Nguyên tắc (sửa 2026-10-22).** Trước đây §2 **tự chấm điểm**: bốn gate
> định nghĩa tiêu chí, rồi bốn gate đó tự báo "xanh". Đó là điểm tự tham
> chiếu — một gate chết làm tiêu chí của chính nó biến thành *"không có
> tiêu chí"*. Và nó đã xảy ra: gate 4 chết 3 commit liên tiếp mà §2 vẫn ghi
> "✅ 52/52 mutant".
>
> Nay mỗi tiêu chí có **ba phần**: lệnh kiểm chứng, ngưỡng, và **câu hỏi
> phản ví dụ**: *"nếu gate này xanh, lớp lỗi nào vẫn lọt qua?"*. Một tiêu chí
> chỉ đạt khi câu trả lời là **"không có gì"** — và câu trả lời phải được
> **kiểm chứng bằng một mutant hoặc một test**, không phải bằng lời hứa.

| # | Tiêu chí | Lệnh / ngưỡng | Lớp lỗi còn lọt qua? | Bằng chứng chống lọt |
|---|----------|---------------|----------------------|----------------------|
| **C1** | 4 gate xanh | §1 — cả 4 lệnh exit 0 | *Một gate chết **im lặng*** | Tiền kiểm tự-mục tiêu của gate 4 (§1): mỗi mutant phải trỏ vào file tồn tại với anchor đúng một lần → sai là **đỏ ngay** |
| **C2** | Không TU nào thoát khỏi phép đo | Mọi `.cpp` trong `src/` (trừ 4 mục miễn trừ có lý do) xuất hiện trong báo cáo coverage | *Code **header-only*** — không phải TU nên gate 3 không thấy | §4.9 — `PINNED_HEADERS`: mọi header mang quyết định đều phải có ≥ 1 mutant, gate 4 từ chối khi thiếu |
| **C3** | Floor không bao giờ giảm | Mỗi file đo được có floor là **min của các môi trường tham chiếu** (làm tròn xuống) **và** ≥ baseline đã commit | *Một quyết định quan trọng nằm trong file có coverage cao* | coverage đo **dòng**, không đo **quyết định** → gate 4 ghim quyết định |
| **C4** | Nợ coverage được ghi nhận tường minh | File 0 % nằm trong bảng nợ (README) + in ra mỗi lần chạy | *Một lớp lỗi sống dưới một guard đã ghim ở **một thể hiện*** | §4.8 + §4.10 + §4.12 + §4.18 — mutant theo **lớp** quyết định, không theo một hàm |
| **C5** | Tài liệu khớp code | `AGENTS.md` + `tests/README.md` + file này mô tả đúng trạng thái đo được | *Tài liệu tự đánh giá mình* | Số liệu trong tài liệu **lấy từ output của gate**, không viết tay (§6) |
| **C6** | **Không lớp lỗi nào sống sót dưới một guard đã có** | Mỗi guard phải ghim **cả lớp** quyết định | — | §4.8 (khoá pipeline), §4.10 (exception barrier), §4.12 (inference ra khỏi GUI thread) và §4.18 (metadata plugin) — mỗi lần đóng lớp kèm mutant cho từng quyết định trong lớp |

### 2.1 Vì sao C6 là tiêu chí mới — và nó bắt được gì

Bốn lần trong lịch sử repo này, một guard được thêm vào **một thể hiện** của
một lớp quyết định, còn anh em của nó thì không:

| lớp quyết định | được ghim | **không** được ghim → lỗi sống |
|------------------|-----------|------------------------------|
| khoá pipeline gây freeze GUI | `getImageList()` | 7 phương thức còn lại của `IReconstructionService` |
| exception từ ONNX giết app | 3 hàm **load** của `AIProcessor` | 4 hàm **inference** + `VideoTrackerThread::run()` |
| blocking I/O ngoài GUI thread | mail stack | AI inference (chạy đồng bộ trên GUI thread) — đã đóng ở §4.12 |
| inference lỗi bị báo thành công | cờ `ok` của `runInferenceGuarded` | `.image` ở 3 entry point của `AIService` + `finishInference()` — đã đóng ở §4.13 |

Cả bốn đều **lọt qua toàn bộ bốn gate**: coverage đo dòng (các dòng đó đều
được thực thi), mutation ghim đúng *một* hàm, architecture guard là regex
trên mã nguồn. Gate không sai — chúng chỉ **không thấy** lớp.

C6 nói rõ: một guard chỉ được coi là đóng khi nó ghim **cả lớp**. §4.8, §4.10
và §4.12 là ba lần đóng lớp đó, và mỗi lần kèm **một mutant cho mỗi thể hiện
còn lại** — không phải một mutant đại diện.

### Số đo theo lớp (2026-12-31, MSVC 2022 / VS 17.12, Release)

| lớp | file .cpp | dòng đo được | tỉ lệ |
|-----|-----------|----------------|--------|
| `src/core` (kernel + guard) | 13 | 1 225 / 1 237 | 99,0 % |
| `src/app` (composition root) | 2 | 197 / 248 | 79,4 % |
| `src/services` | 43 | 3 633 / 4 727 | 76,9 % |
| `src/utils` (tiện ích dùng chung) | 9 | 412 / 470 | 87,7 % |
| `src/modules` (lớp plugin) | 35 | 3 447 / 5 063 | 68,1 % |
| **tổng** | **102** | **8 914 / 11 745** | **75,9 %** |

`src/services` có 44 translation unit **nguồn** nhưng 43 file **đo được**:
`PanStyle.cpp` chỉ là VTK boilerplate (`vtkStandardNewMacro`), nằm trong
`_NOT_MEASURABLE` của `tests/coverage_gate.py`. Ở đợt §4.19, hai file mới
(`AIAssistantPayloadBuilder.cpp`, `AgentActionDispatcher.cpp`) tách khỏi
`AIAssistant.cpp`; đợt §4.20 tách tiếp `AIAdminClient.cpp`. Lần đo ngày 28/12/2026 ghi nhận
499/779 dòng của `AIAssistant.cpp` (64,1 %). Bảng trên tính 102 tệp có ngưỡng.
`AgentTaskProgressWidget.cpp` được đo riêng với 170/212 dòng (80,2 %).

Đợt đóng **hai lớp lỗi** (§4.8 và §4.10) làm coverage **tăng** ở đúng
những file có guard mới — vì lỗi cũ nằm ở những dòng **chưa hề được thực
thi** (đường inference không có rào, đường truy vấn không đọc state đã
publish):

| file | trước | sau | vì sao |
|------|-------|-----|---------|
| `reconstructionservice.cpp` | 68,8 % (108/157) | **73,8 %** (118/160) | 7 phương thức chuyển sang state đã publish; worker publish kết quả |
| `reconstructionpipeline.cpp` | 49,5 % (94/190) | **52,5 %** (105/200) | `buildSnapshot()` (chuyển đổi ABI-neutral) có test riêng, rẻ |
| `videotrackerthread.cpp` | 50,8 % (30/59) | **73,1 %** (49/67) | rào exception của thread entry point + test có clip tổng hợp |
| `aiinferenceguard.cpp` | *(file mới)* | **71,4 %** (25/35) | một chỗ chứa exception cho **mọi** entry point inference |
| `tracksfm.cpp` | 93,2 % (55/59) | **96,6 %** | — |
| `aiservice.cpp` | 64,1 % (25/39) | 64,1 % (25/39) | không đổi (đường *load* đã có rào từ trước) |

Đợt này mở khoá lớp plugin: **18,6 % → 51,8 %**. Ba nguyên nhân:

* `TestPluginSmoke` trả về **panel thật** cho `getTabPanel()` (trước đó trả
  `nullptr`, nên toàn bộ đường ribbon không bao giờ chạy trong CI) và
  `addDockWidget`/`deleteDockWidget` thao tác lên `QMainWindow` thật;
* `TestPluginUi` biên dịch thêm `AITrainDockWidget.cpp`;
* `TestUserAuthDialogs` phủ luồng reset mật khẩu và lớp overlay nền.

Đợt §4.12 đo lại: `aiprocessorplugin.cpp` **34,4 % → 44,1 %** (144/419 →
193/438) — `TestPluginUi` giờ biên dịch cả `AIProcessorPlugin.cpp` (và
`VideoTrackerThread.cpp`) rồi gọi `initialize()`, `requestInference()`,
`finishInference()` thật; phần còn lại là dock train, cửa sổ chart và đường
tracking cần tương tác. `moderndialog.cpp` tăng 50 → 55 dòng vì test lỗi
inference dựng và đóng **hộp thoại cảnh báo thật**, kéo `src/utils`
**84,1 % → 85,2 %**. Floor `aiprocessorplugin.cpp` nâng **34 → 44** cùng
commit.

Đợt §4.13 (đóng lớp "inference thất bại bị báo thành công") đo lại toàn bộ
`src/`: **99 file đo được, 7 405 / 10 735 dòng = 69,0 % tại thời điểm đó**
(`MainWindow.cpp` gia nhập phép đo cùng `TestMainWindow`; số hiện tại là
**7 891 / 10 764** — xem bảng §2). Các file có quyết định mới
đều **tăng**, vì test mới đi qua đúng nhánh vừa được thêm:

| file | trước | sau | vì sao |
|------|-------|-----|---------|
| `aiservice.cpp` | 64,1 % (25/39) | **83,3 %** (40/48) | từ chối inference khi model chưa nạp + `imageOrEmpty` ở cả ba entry point |
| `aiinferenceguard.cpp` | 71,4 % (25/35) | **75,0 %** (30/40) | `imageOrEmpty` là biên duy nhất của đường lỗi |
| `maildockwidget.cpp` | 46,0 % (148/322) | **61,0 %** (208/341) | `TestPluginUi` dựng dock thật, `showInbox()` + `retranslate()` + chọn dòng → preview |
| `videotrackerthread.cpp` | 73,1 % (49/67) | **77,1 %** (54/70) | clip đọc được + backend trả ảnh rỗng ⇒ dừng vòng lặp, phát `errorOccurred` |
| `aiprocessorplugin.cpp` | 44,1 % (193/438) | **45,7 %** (204/446) | `onTrackingError` + cờ `m_trackingFailed` chặn hộp "đã xong" |
| `pluginhost.cpp` | 97,2 % (106/109) | **97,6 %** (123/126) | barrier `initialize()`/`cleanup()` chứa cả `catch (...)` |
| `aipredictionlogservice.cpp` | 100 % (19/19) | **100 %** (35/35) | seam `Writer` + barrier trên pool thread |
| `mailservice.cpp` | 27,0 % (66/244) | **32,2 %** (78/242) | `sendMail()` từ chối khi chưa cấu hình tài khoản |
| `crosshairgeometry.cpp` | 92,9 % (39/42) | **93,2 %** (41/44) | nhánh CORONAL của `normalizedToWorld` (nhánh duy nhất chưa có test) |
| `image2dloader.cpp` | 95,8 % (68/71) | **98,7 %** (75/76) | ảnh 1 kênh trong `loadFromMat` + `createFallbackReader` (quyết định chọn reader khi factory trả null) |

Floor nâng cùng commit: `aiservice` 64 → 83, `aiinferenceguard` 71 → 75,
`maildockwidget` 45 → 60, `videotrackerthread` 73 → 77,
`aiprocessorplugin` 44 → 45, `mailservice` 27 → 32,
`crosshairgeometry` 92 → 93, `image2dloader` 95 → 98.

**Bài học đo lường của đợt này.** Lần đo đầu tiên của gate 3 **đỏ** ở bốn
file, trong đó **ba file không hề bị sửa** (`crosshairgeometry.cpp`,
`image2dloader.cpp`, `maildockwidget.cpp`) nhưng tụt dưới floor. Nguyên nhân
không phải test yếu đi: một lần rebuild toàn bộ làm PDB gán **thêm dòng thực
thi** cho chính những file đó (+2, +2, +9 dòng mẫu số), nên tỉ lệ tụt trong
khi tử số không đổi. Gate đã làm đúng việc của nó — nó phát hiện phép đo cũ
**thiếu dòng**, không phải code xấu đi. Cách xử lý là **viết test thật cho
những dòng vừa hiện ra** (nhánh CORONAL, ảnh 1 kênh, dock mail) và **nâng**
floor, tuyệt đối không hạ floor. Đây cũng là lý do `tests/README.md` ghi
riêng bài học "run bị kill chỉ khôi phục source, không khôi phục binary":
cùng một hiện tượng, cùng một cách chẩn đoán sai.

**Bài học portability (2026-10-26).** Lần đầu gate 3 chạy trên CI
(`windows-latest`, VS 18 + Qt 6.5.3), **6 file tụt nhẹ dưới floor** trong khi
tử số gần như không đổi — cùng một hiện tượng PDB gán dòng, nhưng lần này do
**môi trường biên dịch khác**, không phải do rebuild. Ví dụ
`reconstructionservice.cpp`: local 155/174 (89,1 %), CI 155/177 (87,6 %);
`logger.cpp`: local 54/61, CI 50/57. Một floor bằng đúng số đo local biến
một môi trường được hỗ trợ thành build đỏ dù không có regression.

Vì vậy floor từ nay là **min của hai môi trường tham chiếu**, không phải giá
trị đo của một máy; gate **bỏ** cơ chế tự nâng floor khi một lần đo cao hơn
(một lần đo local không thể trở thành yêu cầu cho compiler khác). Chiều còn
lại vẫn là ratchet một chiều: `coverage_floors.json` là baseline, floor không
được hạ dưới nó — hạ floor vì CI là quyết định có ghi lý do, không phải phản
xạ. Sáu floor được hạ trong cùng commit với số đo CI: `aiprocessorplugin`
46 → 45, `settingsdialog` 91 → 90, `reconstructionservice` 89 → 87,
`crosshairmanager` 58 → 57, `dicomloader` 50 → 49, `logger` 88 → 87.
(`crosshairmanager` sau đó được nâng lại **97** khi `TestCrosshairManager`
phủ state machine của interactor — 2026-10-28.)

Đợt trước mở khoá lớp **service**: **49,6 % → 55,2 %**. Ba file được phủ bằng
test thật (không phải mock), vì cả ba là logic thuần CPU-side nên test được
không cần model, GPU hay server:

| file | trước | sau | vì sao test được |
|------|-------|-----|------------------|
| `reconstructionpostprocessor.cpp` | 20,0 % | **96,3 %** | densify (KNN + RNG cố định), Poisson meshing (bất biến "mặt không trỏ tới đỉnh đã bị trim"), texturing (best-view, nền đen, ghi file PLY) |
| `aiserverprocesscontroller.cpp` | 34,6 % | **94,7 %** | vòng đời tiến trình thật: nạp, start hoãn, kill dự phòng, thoát ngoài dự kiến, thu gom trong destructor |
| `reconstructionservice.cpp` | 60,9 % | **68,8 %** | khoá state publish tách khỏi khoá pipeline + hợp đồng "đọc được khi đang reconstruct" |

Cùng đợt, `aimodelloadservice.cpp` giữ **100 %** sau khi thêm nhánh bắt
exception (trước đó một exception từ ONNX làm kẹt `m_running` và không phát
tín hiệu kết thúc).

Mỗi floor được nâng **cùng commit với lần đo** (`coverage_gate.py
--update-baseline`): `reconstructionpostprocessor` 20 → 96,
`aiserverprocesscontroller` 34 → 94, `reconstructionservice` 60 → 68.

Đợt sau đó bật **Git LFS trong CI C++** (`lfs: true`) để có model ONNX thật,
và phủ thêm hai file bằng test thật:

| file | trước | sau | vì sao test được |
|------|-------|-----|------------------|
| `aiservice.cpp` | 10,3 % | **64,1 %** | `TestAIService` nạp model YOLO thật (`AIComputerVision/Models/*.onnx`) và chạy inference trên CPU |
| `aiprocessor.cpp` | 9,5 % | **17,7 %** | các đường từ chối model + khối `catch` mới |
| `chatmessagerenderer.cpp` | 5,6 % | **39,0 %** | `TestPluginUi` render lịch sử chat (user/assistant/agent trace) và kiểm HTML |

Hai phát hiện từ đợt này:

* **Lỗi bền vững thật**: `AIProcessor` chỉ bắt `Ort::Exception`. Một
  `std::bad_alloc` (máy hết RAM khi nạp session 227 MB) **thoát ra ngoài và
  giết app** — lời gọi đến từ UI thread. Nay bắt thêm `std::exception` và
  `...`: nạp model hỏng trả về "chưa nạp" thay vì làm sập ứng dụng.
* **Công cụ đo không host được session ONNX**: OpenCppCoverage nhân bộ nhớ
  của mọi phép cấp phát ⇒ tạo session ném `std::bad_alloc`. Vì vậy
  coverage gate đặt `AI_SERVICE_NO_MODELS=1` cho `TestAIService`: nó đo được
  **dòng của chính service** (chuyển tiếp, cờ sẵn sàng, từ chối model
  thiếu), còn **inference thật** vẫn được chứng minh ở lần CTest thường (không
  có exporter). Hai lớp bằng chứng, mỗi lớp ở đúng chỗ nó đúng.

### Guard layer: những nhánh còn lại đều đã được gọi tên

Các dòng còn lại trong `src/core` rơi vào hai lớp đã được tài liệu hoá:
dòng **không có mã** (dấu `}` mà MSVC gán thành dòng, câu lệnh `continue`,
hàm bị optimizer inline) và nhánh **chỉ xảy ra khi môi trường hỏng**
(DPAPI hỏng, bản cài đặt thiếu file dịch, thư mục cấu hình không ghi được).
Ngoài ra có một nhánh *nền tảng* đã được ghi rõ: `SecretVault` ghi
`plain:<value>` **chỉ** trên nền tảng không có backend OS — nền tảng có
backend thì **fail closed** (xem §4).

### Phát hiện được nhờ đo

Bộ gate không chỉ "giữ nguyên trạng" — nó đã bắt được các lỗi nghiêm trọng
trong lớp plugin (xem `tests/README.md`):

* `AIProcessorPlugin::cleanup()` xóa một `QWidget` qua API `QDockWidget*` →
  **hỏng heap**, app chết khi thoát.
* `ViewerPlugin::cleanup()` rỗng → widget của plugin sống sót sau khi DLL
  được unload → **crash khi thoát app**.
* `MailMessageFormatter::decodeQuotedPrintable()` đưa cả thân mail qua byte
  Latin-1 rồi giải mã lại theo UTF-8 → **mọi ký tự tiếng Việt trong mail
  thuần bị thay bằng U+FFFD** (mail hiển thị rác).
* `SmtpMailer::sendMail()` kiểm tra `to.isEmpty()` trên *danh sách* người
  nhận, nhưng overload một-người-nhận bọc đối số rỗng vào list ⇒ **người
  nhận rỗng lọt qua và mail được gửi mà không có RCPT TO nào**.

## 3. Vì sao cần bỏ unity build ở một số target

Công cụ đo map dòng đã thực thi thông qua PDB. Nếu một file nguồn dùng chung
unity translation unit với file khác, MSVC có thể **inline hết** → không sinh
mã cho file đó → PDB không nhắc tên file → exporter trả về class rỗng → file đó
đo được 0 % một cách âm thầm.

Đã gặp đúng lỗi này: `CrosshairGeometry.cpp` bị đo 0 % dù có test.

Cách sửa đã áp dụng:

* `tests/CMakeLists.txt`: `UNITY_BUILD OFF` cho các test có *môn học* là file
  nguồn (`TestCrosshairGeometry`, `TestMailMimeParser`, `TestCameraParamsParser`,
  `TestPointCloudFilter`, `TestAIYoloPostProcessor`).
* `CMakeLists.txt`: `UNITY_BUILD OFF` cho target ứng dụng `3D-Reconstruction`
  — nhờ vậy `Main.cpp` / `MainWindow.cpp` của app shell cũng hiện diện trong
  báo cáo. PCH vẫn hấp thụ chi phí header nặng (build lại: ~57 s).
* `src/core/AtRestCipher.cpp`: hàm đọc file khoá được đánh dấu
  `ATREST_NOINLINE` vì unity build gấp nó vào `loadKey()`.
* `src/core/CryptoUtils.cpp`: `verifyPassword()` được đánh dấu
  `CRYPTO_NOINLINE` và chỉ chấp nhận định dạng mật khẩu PBKDF2.

`AppCore` và plugin vẫn dùng unity: tất cả TU của chúng đều xuất hiện trong
báo cáo, và C2 sẽ bắt khi một TU mới bị "nuốt".

## 4. Rủi ro threading của mail stack (đã giảm, còn ghi nhận)

`IMailService` là API blocking; guard `mail::enforceBackgroundThread()` cảnh
báo/assert khi lời gọi chạy trên GUI thread. Trong lúc viết test SMTP, guard
bắt được một điều không thấy trước đó: **cả global pool lẫn pool riêng đều
có thể thực thi task *inline* trên thread gọi** (task đầu tiên được worker,
các task sau chạy trên GUI thread dù pool rảnh và `maxThreadCount=2`).

Đã đóng:

* `blocking::run()` (`src/utils/BlockingCall.h`) — helper dùng **thread riêng
  luôn**, trả về `QFuture` để watcher nhận kết quả trên thread của caller.
  5 call site của mail stack chuyển sang dùng nó ⇒ cam kết "không bao giờ
  chạy trên GUI thread" là chắc chắn, không còn phụ thuộc hành vi của pool.
* `TestSmtpMailer` ghim lại hợp đồng đó: lời gọi blocking phải chạy ngoài
  GUI thread (assert trên thread id) và không được phát cảnh báo của guard.

Pool riêng (`mail::workerPool()`) đã bị gỡ: thử nghiệm cho thấy kể cả pool
riêng rảnh cũng có thể chạy task inline, nên nó không thay thế được
`QThread` tường minh. **Luật kiến trúc mới**: `src/modules/**` không được
dùng `QtConcurrent::run` (guard chặn).

### 4.1 Đồng bộ lớp service: state publish tách khỏi khoá pipeline (đã đóng)

`ReconstructionService` dùng **một** `shared_mutex` cho cả pipeline lẫn state
mà UI đọc (`m_imageList`, `m_snapshot`). Worker giữ khoá đó **suốt** lần
reconstruct, nên `getImageList()` — được `ReconstructionPlugin` gọi ngay sau
khi bắt đầu chạy — phải chờ hết cả quá trình: **UI đóng băng**, trái với
chính comment "a query must not wait for it" trong file. `pointCount()` /
`hasResult()` còn kiểm `m_running` **ngoài** khoá (check-then-act).

Đã đóng: state publish có khoá riêng (`m_publishedMutex`), tách hẳn khỏi
`m_mutex`; các truy vấn lấy khoá **trước** rồi mới kiểm `m_running`.
`TestReconstructionPipeline::serviceImageListStaysReadableDuringReconstruction`
ghim hợp đồng (đo thời gian trả về khi reconstruction còn chạy), và mutant
"getImageList() waits on the pipeline lock" phải làm đỏ test đó.

`AIModelLoadService` không bọc `try/catch` quanh lời gọi loader: một exception
từ ONNX để `m_running` kẹt `true` và **không phát** `finished`/`cancelled` —
mọi lần load sau bị từ chối và consumer tưởng load còn chạy mãi. Đã đóng:
worker bắt `std::exception` và `...`, luôn reset `m_running`, luôn phát tín
hiệu kết thúc; ba test mới ghim, và mutant "a throwing loader is reported as
success" phải đỏ. Join trong destructor **cố ý không biên**: worker gọi vào
`IAIService` mà AppShell chỉ huỷ *sau* service này, nên dừng chờ sớm sẽ là
use-after-free chứ không phải shutdown nhanh.

### 4.2 `AIServerProcessController::stop()` không chặn GUI thread (đã đóng)

`stop()` gọi `terminate()` rồi `waitForFinished(1000)`, và nếu hết hạn thì
`kill()` + `waitForFinished(STOP_SERVER_TIMEOUT_MS = 3000)` — **trên thread gọi**,
tức là GUI thread. Trên Windows một tiến trình console Python bỏ qua
`WM_CLOSE`, nên `terminate()` luôn hết hạn: mỗi lần `startServer()` /
`restartServer()` / `stopServer()` đứng cửa sổ ~1 s.

Đã đóng theo hướng *không chặn*:

* `stop()` chỉ `terminate()` + **bật timer kill dự phòng** (`STOP_SERVER_TIMEOUT_MS`);
  tiến trình được thu gom trong `onFinished()` của event loop ⇒ không còn
  `waitForFinished()` nào trên GUI thread.
* `start()` **hoãn** nếu tiến trình cũ chưa chết (`m_pendingModelIndex`), nên
  chuỗi `stop(); start()` vẫn chạy đúng mà không phải chờ.
* Một stop **do ta yêu cầu** không được báo như crash: cờ `m_stopping` chặn
  `processFinished` (nếu không, `AIAssistant::onServerFinished()` sẽ chạy
  recovery và tạo vòng restart).
* Destructor là **chỗ duy nhất** còn chờ có biên — app đang thoát, và
  `QProcess` con không được sống lâu hơn controller.

Ghim bằng `TestAIServerProcessController` (test executable tự chạy lại làm
tiến trình giả, không cần server thật) + 3 mutant: start hoãn bị rơi, stop
bị báo nhầm là crash, timer kill không được bật.

### 4.3 ABI gate tự động: hash nội dung bề mặt interface (đã đóng)

`IPlugin::kApiVersion` là **số do người viết phải nhớ bump**. Sửa một
`I*.h` mà quên bump ⇒ host vẫn nạp plugin cũ với ABI khác, và lỗi hiện ra
ở chỗ không liên quan (crash, đọc sai vùng nhớ) thay vì lúc nạp.

Đã đóng: `IPlugin::kAbiFingerprint` nay **trộn** fingerprint toolchain,
**fingerprint SDK** (VTK / OpenCV / ONNX Runtime — những kiểu *vượt* biên
plugin) và **hash nội dung của bề mặt interface plugin-facing** — không phải
danh sách `I*.h` mà là *bao đóng* include giao diện (transitive `#include`
closure, cả dạng `"..."` lẫn `<...>` khi file đích nằm trong bề mặt) của
**mọi** header trong `src/include/` (interface `I*.h`, DTO chúng expose và
core glue được allow-list) và `src/utils/`. Bao đóng là cần thiết: plugin thấy
`IReconstructionService.h` **và** DTO nó include (`PointCloudData.h`) — hash
chỉ `I*.h` sẽ bỏ sót thay đổi của DTO đó.

Vì sao cần fingerprint SDK: `ISceneService` trao `vtkSmartPointer`/`vtkRenderer`,
`IAIService` nhận `cv::Mat`, và ABI ONNX Runtime nằm sau cả hai. Một bản VTK/
OpenCV/ONNX mới đổi layout struct và inline implementation **mà không** đổi Qt
hay compiler — fingerprint toolchain một mình sẽ chấp nhận nhầm plugin build
với SDK khác. `compute_sdk_fingerprint` (`cmake/InterfaceAbi.cmake`) băm
`VTK_VERSION|OpenCV_VERSION|ONNXRUNTIME_VERSION`; một stamp file ghi giá trị
đó vào `DEPENDS` của custom command, nên nâng dependency (CMake chạy lại,
stamp đổi) sẽ sinh lại header thay vì để giá trị cũ nằm lại.

`src/services/ai/AgentActionManifest.h` **không** nằm trong bề mặt: nó là
header PRIVATE của AppCore và không root nào include nó. Plugin không link tới
kiểu đó — `SignalBus::agentUiActionRequested` chỉ mang `QVariantMap`. (Trước
đây tài liệu này và `AGENTS.md` ghi sai rằng nó thuộc bề mặt; `APP_INTERFACE_
SEARCH_DIRS` có `src/services/ai` nhưng bao đóng hiện không kéo file nào từ đó,
nên entry ấy không đóng góp gì.)

Cơ chế:

* `cmake/PluginInterface.cmake` — **một** định nghĩa duy nhất của "bề mặt
  plugin-facing" (dùng chung cho generator và guard).
* `cmake/InterfaceAbi.cmake` — hash ổn định (tên file + nội dung file, không
  phụ thuộc đường dẫn tuyệt đối ⇒ cùng giá trị trên mọi máy).
* `cmake/GenerateInterfaceAbi.cmake` + custom command phụ thuộc **mọi** file
  của bề mặt ⇒ hash **không bao giờ cũ**.
* `TestInterfaceAbi` (CTest) ghim hai tính chất: **freshness** (hash sinh ra
  phải bằng hash tính lại từ file hiện tại) và **sensitivity** (đổi nội dung
  bất kỳ header nào ⇒ hash phải đổi). Nó cũng ghim **nửa SDK**: giá trị sinh
  ra phải khớp fingerprint của lần configure này, và generator phải thật sự
  phát giá trị nó được truyền (một header luôn ghi `0` sẽ làm bump VTK/OpenCV
  vô hình).
* `TestPluginHost::abiFingerprintCarriesTheInterfaceHash` ghim phần còn lại:
  fingerprint thật sự chứa hash đó **và** SDK fingerprint khác `0`; hai mutant
  ("the ABI fingerprint ignores the plugin-facing interface hash", "the ABI
  fingerprint ignores the VTK/OpenCV/ONNX versions") phải làm đỏ.

Bằng chứng đầu-cuối: `TestPluginSmoke` nạp **DLL plugin thật** — nó đi qua
cổng ABI với hash sinh ra ở AppCore, nên nếu hash lệch giữa AppCore và
plugin thì test đỏ.

### 4.4 `ServiceRegistry`: đăng ký trùng bị TỪ CHỐI (đã đóng)

Đăng ký trùng cùng một interface trước đây chỉ `qWarning` rồi **ghi đè** —
một plugin (hoặc một lỗi wiring trong composition root) có thể âm thầm
cướp service mà composition root đã cài. Nay lần **đầu tiên thắng**: lần
đăng ký sau bị từ chối, service cũ giữ nguyên. Mutant "duplicate service
registration replaces the existing service" phải làm đỏ `TestServiceRegistry`.

**Bề mặt plugin là read-only (đóng 2026-10).** `IAppContext::services()` trả
`const ServiceRegistry*`; lớp cơ sở chỉ còn `get()/getRequired()/has()`, còn
`registerService()/unregister()/clear()` là `protected` và chỉ được mở lại qua
`MutableServiceRegistry` — một header trong `src/core`, tức là **PRIVATE** trên
AppCore. Trước đó một plugin có thể `unregister<T>()` rồi
`registerService<T>(&fake)`: luật "lần đầu thắng" bị vô hiệu ngay từ phía
plugin. `TestServiceRegistry::testWriteSideIsCompositionRootOnly` kiểm bằng
SFINAE rằng write side **không biểu diễn được** qua `ServiceRegistry`; mutant
"the ServiceRegistry write side is public for every consumer" phải làm đỏ nó.
Rule 13 của guard chặn thêm đường `const_cast` và mọi lời gọi
`services()->registerService/unregister/clear` trong `src/modules/**`.

**ServiceKey là duy nhất và có namespace (đóng 2026-10).** Registry nhận diện
service bằng đúng một chuỗi `ServiceKey`; hai interface khai báo trùng chuỗi
thì lần đăng ký thứ hai bị từ chối, và `get<B>()` sẽ reinterpret con trỏ `A*`
thành `B*` — UB không thể phát hiện từ `void*`. Vì vậy `TestServiceKeys`
(`tests/CheckServiceKeys.cmake`) quét `src/include/I*.h`, từ chối key trùng và
key không theo dạng `com.3dreconstruction.service.<Interface>`; mutant
"planted: two interfaces declare the same ServiceKey" phải làm đỏ nó.

### 4.5 Ranh giới plugin: từ regex của guard → **compiler** (đã đóng)

Trước đây ranh giới "plugin chỉ được include interface" được **regex** của
guard kiểm (rule 1). Regex soi *mã nguồn*: một include bắc cầu, một đường dẫn
tương đối, hay một dòng `target_include_directories` làm cho cả ranh giới bị
lỡ. Tệ hơn: `AppCore` **PUBLIC** toàn bộ `src/core`, nên plugin *biên dịch
được* `UserManager.h`, `SecretVault.h`, `AppConfig.h`, `PluginHost.h` — chỉ là
guard sẽ báo lỗi khi ai đó viết dòng include đó.

Đã đóng bằng **build graph**:

| | trước | sau |
|---|--------|-----|
| bề mặt công khai của AppCore | `src/core` + `src/utils` | **`src/include`** + `src/utils` |
| `src/core` (kernel cụ thể) | PUBLIC | **PRIVATE** |
| plugin include `UserManager.h` | biên dịch được (guard cảnh báo) | **không biên dịch được** |

29 header plugin-facing được chuyển sang `src/include/`: các interface `I*.h`,
core glue được allow-list (`Global.h`, `AppConstants.h`, `AIMode.h`,
`SignalBus.h`, `ServiceRegistry.h`) và các DTO chúng phơi ra
(`PointCloudData.h`, `UIConstants.h`, …). `src/core` giữ lại **chỉ** phần
cụ thể: `UserManager`, `SecretVault`, `AppConfig`, `PluginHost`, `CryptoUtils`,
`OtpStore`, `LicenseKeyLedger`, `UserAccountStore`, `UserSettingsStore`,
`LanguageManager`, `AtRestCipher`, `PluginDependencyResolver`.

Bằng chứng: thêm `#include "UserManager.h"` vào `ViewerPlugin.cpp` ⇒
`error C1083: Cannot open include file: 'UserManager.h'` — **compiler** từ chối,
không cần guard.

Và để một dòng include path không thể vô hiệu hoá tất cả, **rule 11** của
guard kiểm *include path* của từng plugin: không được có `src/core`. Mutant
"planted: a plugin's include path hands it the concrete kernel headers" phải
làm đỏ `TestArchitectureBoundaries`.

Hệ quả phụ đáng kể: bề mặt ABI của plugin **bằng đúng một thư mục**
(`src/include` + `src/utils`), nên hash ABI (giờ gồm 46 file: 35 header trong
`src/include` + 11 header trong `src/utils`) và ranh giới đều lấy từ cùng một
nguồn sự thật.

### 4.6 `IUserManager` là AGGREGATE, không phải hợp đồng để phụ thuộc (đã đóng)

`IUserManager` trước đây gộp 6 năng lực vào một interface 167 dòng: đăng
nhập/phiên, mật khẩu + OTP, hồ sơ, quản trị tài khoản, credential SMTP,
vòng đời cấu hình (cộng `IUserPreferences` + `ILicenseService` đã tách từ
trước). Một plugin chỉ cần "tôi là ai" + "tùy chọn của tôi" cũng phải kéo
theo cả bề mặt quản trị tài khoản.

Đã đóng theo Interface Segregation:

| interface | năng lực | ai dùng |
|-----------|-----------|---------|
| `IAuthService` | đăng nhập/đăng xuất, danh tính hiện tại, quyền admin, mật khẩu + OTP, vòng đời store | 5 plugin (AI Assistant, Chat, Reconstruction, Mail) |
| `IUserProfileService` | hồ sơ của tài khoản hiện tại | `AvatarCropperDialog` |
| `IUserAdminService` | quản trị tài khoản | `AdminUserManagerDialog` |
| `ISmtpCredentialService` | credential gửi mail | `AdminUserManagerDialog` |
| `IUserPreferences` | tùy chọn + secret theo user | 5 plugin |
| `ILicenseService` | tra cứu/kích hoạt licence | `AboutDialog`, `LicenseActivationDialog` |

`IUserManager` giữ lại làm **aggregate** (kế thừa cả sáu) để composition
root đăng ký một implementation dưới một key; mỗi interface hẹp có **ServiceKey
riêng** và composition root đăng ký **cùng một instance** `UserManager` dưới
tất cả. `UserTypes.h` chứa các kiểu giá trị dùng chung (`UserInfo`,
`AuthError`, `UserRole`) để các interface hẹp không phải include lẫn nhau.

Bằng chứng: 5 plugin không còn `#include "IUserManager.h"`; chúng resolve
đúng hai interface mà chúng dùng. Mutant "the composition root does not
register the segregated IAuthService" phải làm đỏ `TestAppShell`.

### 4.7 Tin nhắn chat có kiểu, không phải `QJsonObject` (đã đóng)

`ChatSession::messages` là `QList<QJsonObject>` với magic key (`"role"`,
`"content"`, `"attachments"`, `"timestamp"`). Vai trò là **chuỗi tự do**, nên
một vai trò chỉ-UI (`assistant_agent`) từng lọt vào request và quay về
**HTTP 422** — lỗi chỉ lộ ra ở tầng HTTP, cách xa nguyên nhân.

Đã đóng: `ChatMessage` (`src/include/ChatMessage.h`) — vai trò là enum đóng
(`ChatRole::User/Assistant/System/AgentTrace`), attachment là danh sách đường
dẫn, và `isModelRole()` là **quyết định duy nhất** về cái gì được phép tới
model. Trạng thái không hợp lệ không còn viết được ra.

Định dạng **wire và đĩa giữ nguyên** (`toJson()`/`fromJson()` ánh xạ đúng
shape cũ), nên lịch sử chat đã niêm phong vẫn mở được và dịch vụ Python vẫn
nhận đúng payload. `ChatSessionStore` chỉ là chỗ gọi mapping.

Ghim: `TestChatSessionManager` (round-trip qua định dạng wire + hợp đồng
"agent trace không phải model role") và mutant "the UI-only agent trace is
accepted as a model role" phải đỏ.

### 4.8 Đóng **cả lớp** "khoá pipeline gây freeze GUI" (đã đóng 2026-10-22)

§4.1 đã tách khoá *published* khỏi khoá *pipeline* — nhưng chỉ cho **một**
phương thức. Worker giữ `m_mutex` (khoá pipeline) **độc quyền suốt lần
reconstruct**, nên 7 phương thức còn lại của `IReconstructionService` vẫn lấy
khoá đó và **đóng băng GUI thread tới hết lần chạy**:

| phương thức | trước | sau |
|-------------|-------|-----|
| `getImageList()` | `m_mutex` → đã sửa ở §4.1 | `m_publishedMutex` ✅ |
| `setImages()` | `m_mutex` (chặn) | `try_to_lock` → **từ chối** |
| `loadCameraParams()` | `m_mutex` (chặn) | `try_to_lock` → **từ chối** |
| `configure()` | `m_mutex` (chặn) | `try_to_lock` → **từ chối** |
| `processPointCloud()` | `m_mutex` (chặn) | `try_to_lock` → **từ chối** |
| `pointCloudSnapshot()` | `m_mutex` (chặn) | chỉ đọc state đã publish ✅ |
| `pointCount()` | `m_mutex` (chặn) | chỉ đọc state đã publish ✅ |
| `hasResult()` | `m_mutex` (chặn) | chỉ đọc state đã publish ✅ |

Hai nguyên tắc mới:

* **Truy vấn chỉ đọc state đã publish.** Worker **publish** snapshot + số điểm
  ngay khi lần chạy kết thúc (`publishResult()`, trong khi vẫn giữ khoá
  pipeline). UI đọc bản publish ⇒ **không phương thức nào của UI phải chạm
  vào pipeline**, kể cả khi đang reconstruct. (Việc copy point cloud cũng
  chuyển khỏi GUI thread sang worker thread.)
* **Phép chuyển đổi nằm cạnh dữ liệu nó chuyển.** `ReconstructionPipeline::
  buildSnapshot()` dựng bản ABI-neutral (BGR→RGB swap nằm ở đó) — nên nó
  được đo bởi bộ test *nhanh* của pipeline, thay vì chỉ bởi một lần
  reconstruct hoàn chỉnh (hậu kỳ nặng, không kịp dưới exporter).
* **Mutator từ chối thay vì chờ.** `try_to_lock` + kiểm tra `m_running` **dưới
  khoá**: nếu pipeline đang bận, thay đổi bị **từ chối** (kèm `qWarning`),
  không phải chờ. Ý nghĩa giữ nguyên so với `if (m_running) return;` cũ —
  chỉ khác ở chỗ nó **không chờ**.

Hai điểm phụ đáng lưu ý:

* `reconstruct()` reset snapshot **và** số điểm đã publish, nên trong lúc
  chạy, `pointCount()` trả 0 và `hasResult()` false — UI không phải suy đoán.
* Thứ tự khoá bất biến vẫn là `m_mutex` → `m_publishedMutex`, không bao giờ
  ngược lại.

Ghim: **4 mutant** (mỗi cái đảo một phương thức, không phải một đại diện) +
3 test mới trong `TestReconstructionService`
(`serviceQueriesStayNonBlockingDuringReconstruction`,
`serviceMutatorsDoNotWaitForTheRunningPipeline`,
`servicePublishesNothingWhileTheRunIsInFlight`).

Bộ test service nằm trong **một executable riêng**
(`tests/TestReconstructionService.cpp`): trường hợp "lần chạy đã hoàn tất"
cần một lần reconstruct đầy đủ, mà hậu kỳ nặng để lại vài gigabyte trong
heap — chạy thứ hai trong cùng tiến trình sẽ vượt quá thời hạn mỗi hàm. Một
test chỉ xanh trên máy nhanh thì không phải là test.

### 4.9 Điểm mù của code **header-only** (đã đóng 2026-10-22)

Gate 3 liệt kê các **translation unit `.cpp`** — nên một header **hoàn toàn
vô hình** với nó. Gate 4 thì ghim theo *file*, nên có thể ghim một header —
nhưng không ai bắt buộc phải làm thế. Hệ quả: `src/utils/BlockingCall.h`
(primitive blocking-I/O duy nhất của app, dùng bởi 5 luồng UI ở 2 plugin)
**không có mutant nào** và **không có floor nào**.

Đã đóng theo hai lớp:

1. **Danh sách `PINNED_HEADERS`** trong `tests/mutation_check.py`: mọi file
   header-only mang quyết định phải có **≥ 1 mutant**; thiếu ⇒ gate 4 **đỏ**
   với danh sách file thiếu. Danh sách hiện tại:
   `src/include/IPlugin.h`, `src/include/ServiceRegistry.h`,
   `src/include/ChatMessage.h`, `src/services/mail/MailThreadGuard.h`,
   `src/utils/BlockingCall.h`, `src/app/GuardedApplication.h`,
   `src/modules/AIAssistantPlugin/AgentTaskProgress.h`.
2. **Gate 4 tự kiểm mục tiêu của mình** trước khi rebuild bất cứ thứ gì:
   mỗi mutant phải trỏ vào file **tồn tại** với anchor **đúng một lần**.
   Sai ⇒ **đỏ ngay** với danh sách mutant hỏng.

Cái thứ hai là thứ đáng chú ý: trước đó một mutant trỏ vào
`src/core/ServiceRegistry.h` sau khi file đã chuyển sang `src/include/` làm
script abort bằng `FileNotFoundError` **sau** khi pre-flight đã xanh — trông
như gate đã chạy và không báo gì. Ba commit mang theo mutant hỏng, và tuyên
bố "52/52 mutant ✅" chưa từng được kiểm chứng.

Và khi gate chạy được, nó **tìm ra một mutant sống sót** — bằng chứng đầu
tiên rằng tuyên bố "52/52 mutant ✅" là sai:

> `AppShell: deferred services re-created on every call (held pointers dangle)`
> → **SURVIVED** (`TestAppShell` không nhận ra).

Vì sao? Test cũ so sánh **con trỏ trong registry** trước và sau lần gọi thứ
hai. Nhưng `ServiceRegistry` **từ chối** đăng ký trùng (lần đầu thắng, §4.4) —
nên registry **không thể** đổi: hai lần so sánh luôn bằng nhau. Lỗi thật của
một pha deferred không idempotent là: shell **thay** instance của mình ⇒
instance cũ bị **huỷ** trong khi registry vẫn trỏ vào nó ⇒ **dangling pointer**.

Đã đóng: test kiểm tra **sự sống của instance** (`QPointer` trên các service
thừa hưởng `QObject`), không phải danh tính của entry registry. Mutant đó
giờ **bị giết** — và đây là bằng chứng rằng gate, khi nó thật sự chạy, làm
được việc mà tài liệu từng tự nhận là đã làm.

### 4.10 Đóng **cả lớp** "exception ném ra ngoài giết ứng dụng" (đã đóng 2026-10-22)

ONNX Runtime (`Ort::Exception`), OpenCV (`cv::Exception`) và bộ cấp phát
(`std::bad_alloc` khi session 227 MB không vừa RAM) đều **ném**. Một
exception rời khỏi một Qt slot (GUI thread) hoặc `QThread::run()` (background
thread) sẽ tới `std::terminate()` ⇒ **abort toàn bộ ứng dụng** (0xC0000409).
Người dùng mất cả phiên làm việc vì một request thất bại.

Tình trạng cũ: lớp *load* đã có rào (`AIProcessor::loadDetectionModel` và
anh em bắt `Ort::Exception` + `std::exception` + `...`), nhưng **lớp
*inference* thì không**:

| đường | trước | sau |
|-------|-------|-----|
| `AIProcessor::runTracking` / `runSegmentation` / `runObjectDetection` / `detectObjects` | không có rào | qua `ai::runInferenceGuarded` / `ai::runDetectionGuarded` |
| `AIService::runDetection` / `runSegmentation` / `runTracking` / `detectObjects` | gọi thẳng `m_processor` | gọi qua guard (bề mặt plugin) |
| `VideoTrackerThread::run()` | không có rào | bọc toàn bộ vòng lặp, phát `errorOccurred` + `finishedTracking` |
| `blocking::run` (`src/utils/BlockingCall.h`) | không có rào | bọc, chuyển exception sang promise, **luôn** thả semaphore |

Đã đóng bằng **một chỗ duy nhất** cho đường inference:
`src/services/ai/AIInferenceGuard.{h,cpp}` — `ai::runInferenceGuarded()` và
`ai::runDetectionGuarded()`. Khi gọi ném, guard **chứa** exception, ghi nó vào
promise (để watcher thấy đây là lỗi, không phải kết quả rỗng) và trả về
**ảnh vào** cho caller — ảnh rỗng sẽ render thành "mất hình".

Và để **không thể** thêm một entry point inference mà quên guard: luật 12 của
`tests/CheckArchitectureBoundaries.cmake` đòi **số lời gọi thô bằng số guard**
trong `AIService.cpp` — thêm một lời gọi `m_processor->…` mà không bọc guard
là vi phạm, bị bắt ngay.

Ghim: **3 mutant** (guard của `AIInferenceGuard`, rào của `VideoTrackerThread`,
rào của `blocking::run`) + **1 mutant "planted"** cho luật 12 + 3 test mới
(`TestAIService::anInferenceExceptionIsContained`,
`TestAIService::aDetectionExceptionIsContained`,
`TestPluginWidgets::videoTrackerContainsAThrowingInference`).

**Nửa còn lại: GUI thread (đóng 2026-10).** Các rào trên chỉ phủ *worker
thread* và các entry point inference. Một slot GUI bất kỳ — timer, queued
connection, `QMetaObject::invokeMethod` — vẫn có thể ném và đi thẳng tới
`std::terminate()`. `src/app/GuardedApplication.h` override
`QApplication::notify()` và chứa exception ngay tại **một cửa duy nhất** mà
mọi event GUI đi qua; event được coi là đã xử lý (`return true`) để Qt không
đẩy tiếp cho widget cha và chạy lại đúng đoạn code hỏng. `TestGuardedApplication`
là một `main()` riêng: nó post một slot ném qua event loop và **sống sót** —
nếu rào mất, tiến trình abort (0xC0000409) và CTest đỏ. Mutant
"GuardedApplication: a throwing slot aborts the process" phải làm đỏ nó.

### 4.11 `blocking::run`: hợp đồng hoàn tất thay vì "may mắn" (đã đóng 2026-10-22)

`blocking::run` trả về một `QFuture` mà **không bao giờ gọi
`promise->finish()`**. Hệ quả đo được: `QPromise::~QPromise()` gọi
`cancelAndFinish()` cho một promise chưa finish ⇒ future được giao **ở trạng
thái CANCELLED**, và tín hiệu `finished` chỉ tới khi *đối tượng thread* bị
xoá (qua `deleteLater`) — tức là hợp đồng "kết quả được giao" phụ thuộc vào
một chi tiết vòng đời mà không ai viết ra. Thêm một dòng
`if (watcher.isCanceled()) return;` — rất tự nhiên — là kết quả bị bỏ rơi âm
thầm.

Đã đóng: `run()` gọi `promise->finish()` **tường minh** (future là
*completed*, không phải *cancelled*), **chứa** exception, và **luôn** thả
semaphore của `TaskTracker` — kể cả khi callable ném.

Một chi tiết quan trọng phát sinh khi sửa: exception **không** được lưu trên
promise, vì `QFuture::result()` **ném lại** exception đã lưu — và lần ném đó
xảy ra **trong slot của caller**, tức là lại về `std::terminate()`, chỉ xa
nguyên nhân thêm một khung stack. Caller nhận **result mặc định** (với kiểu
"có thành công không" thì đó là giá trị thất bại) và lỗi được ghi log. Một
callable muốn báo lỗi *nghiệp vụ* thì bắt lỗi ngay trong callable và trả về
trong result — đúng như mail stack đã làm (`errorMsg` do service điền).

Ghim: 2 mutant (`BlockingCall: the promise is never finished`,
`BlockingCall: an exception in the callable escapes the worker thread`) + 2
test trong `TestUtilsLayer`.

### 4.12 Đóng **cả lớp** "inference chạy trên GUI thread" (đã đóng 2026-10-22)

Đây là dòng cuối của bảng §2.1. `AIProcessorPlugin::onObjectDetection()` và
`onSegmentation()` gọi thẳng `IAIService::runDetection()` /
`runSegmentation()` **trong slot GUI**. Một lần ONNX chạy hàng trăm mili-giây
tới vài giây, nên cửa sổ đứng hình suốt thời gian đó — và ba gate trước
**không thấy**: coverage đo dòng (dòng đó có chạy), mutation ghim lớp *mail*,
còn architecture guard chỉ cấm `QtConcurrent::run` chứ không cấm một lời gọi
đồng bộ.

Đã đóng bằng **một đường duy nhất** cho cả hai entry point:

| quyết định | trước | sau |
|------------|-------|-----|
| nơi chạy inference | trong slot GUI | `blocking::run(task, &m_inferenceTasks)` — QThread riêng, không phải pool (pool có thể chạy inline trên thread gọi) |
| kết quả | áp ngay sau lời gọi | `QFutureWatcher<cv::Mat>` → `finishInference()`, chỉ áp khi `!result.empty()` |
| số inference đồng thời | không giới hạn | **một** (`m_inferenceRunning`): ONNX session dùng chung, hai kết quả tranh nhau cùng viewer thì kết quả cũ có thể thắng |
| teardown | không chờ | `cleanup()` đặt `m_cleanedUp`, chờ `m_inferenceTasks` **có bound 3 s** trước khi xoá widget; task chỉ giữ service AppCore + giá trị, nên nó có thể kết thúc sau khi plugin unload mà không chạm object của plugin |
| backend ném | lan ra slot → `std::terminate()` | hai tầng: `ai::runInferenceGuarded` chứa exception ngay trong `AIService` và trả **ảnh rỗng** qua `ai::imageOrEmpty`; nếu task vẫn ném (ví dụ `cv::imread` trên path hỏng) thì `blocking::run` chứa tiếp (§4.10/§4.11). Cả hai đường đều cho watcher một `cv::Mat` rỗng → `finishInference()` báo `aiproc.inference_failed` |

Ghim: **4 test** trong `TestPluginUi` — detection và segmentation chạy khác
GUI thread (so `QThread::currentThreadId()`), click thứ hai bị bỏ qua khi đang
chạy (và click sau khi xong vẫn chạy), backend ném được báo **đúng một lần**
và không đổi AI mode — cùng **2 mutant** (dispatch đồng bộ; bỏ busy guard).
`TestPluginUi` biên dịch thêm `AIProcessorPlugin.cpp` + `VideoTrackerThread.cpp`
để đo chính đường này.

Bài học lặp lại từ C6: guard kiến trúc là regex trên mã nguồn, nó **không**
thay được một test khẳng định thread id. Lớp lỗi này sống sót qua cả bốn gate
cho tới khi có một test hỏi đúng câu "inference chạy ở thread nào?".

### 4.13 Đóng lớp "inference thất bại bị báo thành công" (đã đóng 2026-10)

Ba tầng đều đúng, nhưng **hợp lại thì sai**:

| tầng | quyết định | hệ quả |
|------|-----------|---------|
| `ai::runInferenceGuarded` | khi ném, trả lại **chính ảnh input** và đặt `ok = false` | một renderer ngây thơ không vẽ khung đen — hợp lý cho *nó* |
| `AIService::runDetection/Segmentation/Tracking` | `return ...guard(...).image;` | **vứt bỏ `ok`/`error`**: input trở thành "kết quả" |
| `AIProcessorPlugin::finishInference` | `if (result.empty()) { báo lỗi }` | không bao giờ đúng → đặt AI mode và hiển thị ảnh **không đổi**, không một thông báo |

Đây đúng là lớp lỗi C6: mỗi tầng "đúng" theo hợp đồng riêng của nó. Tệ hơn,
§4.12 từng **tuyên bố** hành vi đúng (watcher nhận `cv::Mat` rỗng) — điều chỉ
đúng với fake backend ném trực tiếp trong test, không đúng với production nơi
`AIService` đã nuốt exception trước khi nó tới `blocking::run`.
`VideoTrackerThread` còn tệ hơn: `runTracking` trả ảnh input mỗi frame, nên
video "track" mà không track gì, và `errorOccurred` **không có receiver nào**
(`onObjectTracking()` chỉ connect `frameProcessed` + `finishedTracking`).

Đã đóng ở **một** chỗ: `ai::imageOrEmpty()` — biên service là nơi duy nhất
chuyển "outcome" thành "ảnh hoặc rỗng", đúng như `IAIService.h` đã ghi
("empty nếu lỗi"). Kèm theo:

* `AIService` từ chối chạy khi model chưa load (processor sẽ trả input, đọc
  như "không phát hiện gì"), trên **cả hai** API;
* `AIService::detectObjects()` trả `AIDetectionOutcome { ok, objects }` thay
  vì một `std::vector` trần: `ok == false` là "model chưa load / inference
  lỗi", `ok == true` + danh sách rỗng là "đã chạy, không có vật thể" — hai
  câu trả lời từng bị gộp làm một;
* `VideoTrackerThread::run()` dừng và phát `errorOccurred` khi frame rỗng;
* `AIProcessorPlugin::onTrackingError` được **connect**, và
  `onTrackingFinished()` không hiện hộp "đã xong" sau một lần lỗi.

Ghim: **7 mutant** (`imageOrEmpty` đảo điều kiện, bỏ readiness check ở
`runDetection` **và** ở `detectObjects`, plugin ném trong `initialize()`,
encoder ném trên pool thread, thread tracking coi frame rỗng là frame đã
track, và hộp "đã xong" hiện sau một lần lỗi) + 5 test mới:

| test | ghim điều gì |
|------|--------------|
| `TestAIService::anInferenceWithoutAModelReturnsEmpty` | model chưa load ⇒ **rỗng**, không phải ảnh input |
| `TestAIService::aMissingModelIsRefused` | model chưa load ⇒ `detectObjects().ok == false`, không phải "0 vật thể" |
| `TestAIService::aFailedOutcomeBecomesAnEmptyImage` | `ok = false` ⇒ **rỗng** (kể cả khi guard trả lại input) |
| `TestPluginUi::anEmptyInferenceResultIsReportedOnce` | ảnh rỗng ⇒ báo lỗi một lần, không render |
| `TestPluginWidgets::videoTrackerReportsAFailedInference` | clip đọc được + backend trả rỗng ⇒ dừng vòng lặp + `errorOccurred` |
| `TestPluginUi::aTrackingFailureIsNotReportedAsSuccess` | lỗi rồi ⇒ **đúng một** dialog, không có hộp "đã xong" |

Bài học: một guard chỉ thật sự đóng khi **quyết định thất bại được truyền ra
tới nơi tiêu thụ nó**. Guard nào "trả về giá trị an toàn thay vì báo lỗi" thì
phải kèm một cờ — và cờ đó phải có **đúng một** nơi tiêu thụ.

### 4.14 Loader đồng bộ không còn trên `IAIService` (đã đóng 2026-10)

`IAIService` từng phơi ba loader `loadDetectionModel` / `loadSegmentationModel`
/ `loadTrackingModel`. Chúng **blocking** (tạo ONNX session), và hợp đồng đúng
đã có sẵn: `IAIModelLoadService` chạy load trên worker do AppCore sở hữu. Nhưng
một plugin vẫn *biểu diễn được* lời gọi đồng bộ trực tiếp — đúng lỗi mà §4.12
đã đóng cho inference, chỉ ở đường load.

Đã đóng bằng kiểu: loader chuyển sang `IAIModelAdmin` trong
`src/services/ai` (PRIVATE trên AppCore); `AIService` implement cả hai,
`AIModelLoadService` nhận `IAIModelAdmin*`. Plugin chỉ còn
`IAIModelLoadService` (trigger) + `is*Ready()` (quan sát). Rule 14 của guard
cấm `IAIService.h` khai báo lại `load*Model`, và mutant "planted: IAIService
exposes a synchronous model loader to plugins" phải làm đỏ
`TestArchitectureBoundaries`.

### 4.15 Giải mã ảnh đính kèm và thumbnail in-memory (đã đóng 2026-10)

Trước đây tầng hiển thị tin nhắn (`ChatMessageRenderer`) và tiện ích file chỉ hỗ trợ nạp thumbnail dạng file ảnh thông thường trên đĩa. Khi hệ thống áp dụng niêm phong at-rest (AES-256-GCM, ADR 0031), ảnh đính kèm và thumbnail lưu dưới dạng phong bì mã hoá `enc:v1:`. Nếu giải mã bằng cách ghi file plaintext tạm ra đĩa, dữ liệu bí mật sẽ bị rò rỉ.

Đã đóng hoàn toàn:
* `FileUtilities::loadThumbnailPixmap(thumbPath)` nạp trực tiếp qua `readAttachment()` với ngữ cảnh `ThumbnailContext`, giải mã trong RAM và nạp thành `QPixmap` mà không ghi đĩa.
* `ChatMessageRenderer::attachmentImageDataUrl()` giải mã phong bì trực tiếp trong bộ nhớ để tạo base64 Data URL nhúng vào view HTML.
* Được ghim bởi `TestUtilsLayer` (`processAttachmentSealsTheStoredFiles`).

### 4.16 SceneService kiểm thử cô lập chế độ headless (đã đóng 2026-10)

Trước đây `SceneService` phụ thuộc cứng vào `QVTKOpenGLNativeWidget` và VTK RenderWindow hợp lệ trong constructor. Trong môi trường CI hoặc unit test không có màn hình/GPU thật (headless), việc khởi tạo `SceneService` gây segmentation fault / crash khi truy cập con trỏ null.

Đã đóng:
* Constructor của `SceneService` cho phép truyền widget null (`SceneService(nullptr, nullptr)`).
* Constructor nhận thêm một `vtkRenderWindow*` tường minh (tham số thứ tư). Đây là
  seam thật, không phải test hook: service phụ thuộc vào *render window* thay vì
  widget cụ thể, nên các nhánh chỉ chạy khi có cửa sổ — gỡ ba renderer MPR trong
  `resetToSingleRenderer`, dựng layout 2×2 trong `setupDicomRenderers`, gắn
  `PanStyle`, và bật/tắt orientation marker — đều được chạy trong test.
* Toàn bộ các luồng thao tác: `resetToSingleRenderer`, `setupDicomRenderers`,
  `setupCrosshairInteractor`, `applyViewSettings`, `setPointCloudData`,
  `loadImageActor`, `clear*` đều được bọc null-guard chặt chẽ đối với
  `m_vtkWidget` và `renderWindow()`.
* `TestSceneService` dùng một `HeadlessRenderWindow` (chỉ override `Render()`
  thành no-op) nên không cần GPU/OpenGL, và kiểm chứng: nạp OBJ+MTL, ảnh từ
  đường dẫn và `cv::Mat`, point cloud, cấu hình hiển thị (nền/lưới/trục), DICOM
  rỗng/không tồn tại, và một series DICOM thật 3 lát cắt (layout MPR, crosshair,
  chuyển về single renderer). Series mẫu được copy vào thư mục tạm để
  `DicomLoader` không ghi cache vào source tree.
* Đo được: `src/services/scene/sceneservice.cpp` **97.9 % (274/280)** trên tham
  chiếu cục bộ (VS 17.12, Release). Sáu dòng còn lại là thân `renderWindow()`
  bị inline (profiler không gán cho lời gọi nào) và hai dòng điều kiện không
  được gán nhánh — không phải hành vi chưa được test. Floor trong
  `tests/coverage_floors.json` là **95**.
* Bề mặt plugin chỉ còn *actor/renderer plumbing*: `ISceneService::vtkWidget()`
  đã bị gỡ (không có consumer production nào; widget sở hữu OpenGL surface
  không phải quyền của plugin), `IPlugin::kApiVersion` bump **6 → 7**. Phần
  VTK còn lại (`vtkRenderer*`, `vtkActor*`, `vtkSmartPointer`) là ngoại lệ
  được ghi trong header, giới hạn đúng ba dạng đó.

### 4.17 Vòng đời dỡ nạp plugin Qt và Hợp đồng Zero-Leak QObject (ADR-0032, đã đóng 2026-10)

Qt framework cố định thư viện nạp động thông qua cờ `QLibrary::PreventUnloadHint` nhằm bảo vệ vùng nhớ RTTI, vtable và hệ thống meta-object toàn cục không bị sập (`0xC0000005`) khi unmap thư viện. Do đó mã nhị phân `.dll` vẫn tồn tại trong không gian địa chỉ tiến trình.

Kiến trúc đã đóng đinh hợp đồng tách biệt giữa vòng đời ánh xạ nhị phân và vòng đời thành phần logic:
* Phân tầng 2 pha giải phóng: Pha 1 dỡ sạch đồng bộ toàn bộ widget UI (`IPlugin::cleanup()`), Pha 2 huỷ root component và đếm số lượng release (`PluginHost::shutdown()`).
* Quy chuẩn hoá thành văn bản kiến trúc chính thức: `Docs/ADR_PLUGIN_UNLOAD_LIFECYCLE.md` (ADR-0032).
* Được ghim và kiểm chứng tự động bởi `TestPluginSmoke`: cây widget của host shell sau `cleanup()` phải chứa **0** đối tượng của plugin.

### 4.18 Đóng **cả lớp** "exception từ metadata plugin" (đã đóng 2026-10)

§4.10 đã đóng lớp exception cho `initialize()` / `cleanup()` và cho các entry
point inference. Nhưng `PluginHost` còn gọi **sáu virtual khác** của plugin
trước khi bất kỳ widget nào được tạo:

| lời gọi | nơi gọi | hậu quả nếu ném |
|---------|---------|-----------------|
| `apiVersion()`, `abiFingerprint()` | `discover()` | exception thoát khỏi `load()`; app khởi động thất bại, không nêu plugin nào |
| `pluginName()`, `dependencies()`, `loadPhase()`, `loadOrder()` | `resolveOrder()` | thoát khỏi `load()` với `m_plugins` đã có phần tử, `m_errors` rỗng |
| `pluginName()` | `shutdown()` (gọi từ `~PluginHost()`) | destructor là `noexcept` ⇒ `std::terminate()` lúc thoát app |
| `pluginName()` | catch của `initializePlugin()` / `cleanupPlugin()` | exception thứ hai thoát khỏi chính barrier đang báo lỗi thứ nhất |

Đây đúng là lỗi C6: guard đã có cho hai entry point của cùng lớp (plugin code
do host gọi), nhưng các anh em metadata thì không. Metadata là code plugin
thật: một `QString` có thể ném `std::bad_alloc`, một plugin SDK có thể ném
kiểu riêng, và plugin build thiếu `/EHsc` có thể ném `int`.

Đã đóng bằng **một helper duy nhất**:
`pluginMetadata(subject, method, &m_errors, call)` trả `std::optional<T>`,
bắt `std::exception` + `...`, ghi lỗi kèm tên method và biến "plugin hỏng"
thành "plugin bị loại". Mọi call site đi qua nó; `safePluginName()` là biến
thể không bao giờ ném, dùng cho chính các thông điệp lỗi và cho `shutdown()`.
Vì barrier nằm ở một chỗ, **một mutant** đảo nó làm đỏ toàn bộ lớp; test dữ
liệu hoá (`metadataExceptionRejectsThePlugin`) chạy **sáu hook**, không phải
một đại diện.

Ghim: **2 mutant** (barrier trung tâm, `safePluginName`) + 4 test mới
(`metadataExceptionRejectsThePlugin` với 6 dòng dữ liệu,
`aNonStandardMetadataExceptionIsContained`,
`aThrowingPluginNameDoesNotEscapeShutdown`,
`aThrowingPluginNameDoesNotEscapeTheInitializeBarrier`).

### 4.19 Tách `AIAssistant`: payload, agent action, session facade (đã đóng 2026-11)

`AIAssistant` từng là god class 836 dòng: nó vừa giữ vòng đời server, vừa
dựng payload, vừa lọc/parse response của agent, vừa quản lý session và vừa
phát signal UI. Hệ quả không chỉ là khó đọc: **bộ lọc `application_action`
nằm lẫn trong `onReplyFinished()` 131 dòng** và có một lỗi sống — khi response
không có `request_id` ở cấp ngoài cùng, điều kiện lọc bị bỏ qua và **toàn bộ
lịch sử step** (gồm những action desktop đã chạy ở request trước) được phát
lại. Một response `completed` sau ACK vì thế có thể mở lại file / chạy lại
reconstruction.

Đã tách thành ba phần, `IAIAssistantService` và ABI hash **không đổi**:

| thành phần | trách nhiệm | đo |
|------------|-------------|----|
| `AIAssistantPayloadBuilder` | body `/v1/chat/completions` + `/v1/agent/execute`; lọc role UI-only; bỏ task khỏi history; đọc choice | 90,0 % (36/40), floor **89** |
| `AgentActionDispatcher` | quyết định **một** action được chạy; canonicalize qua manifest; giữ map `requestId → (session, insertIndex)` cho ACK | 100 % (32/32), floor **100** |
| `AIAssistant` | facade: server/queue/session/UI signal, không còn parse payload hay step | 60,5 % (297/491), floor **60** |

Luật của dispatcher là **một** quyết định duy nhất, và nó đóng cả lớp:

1. response **không** có `request_id` cấp ngoài cùng → không chạy gì (steps là
   lịch sử, không phải lệnh);
2. step chỉ chạy khi `params.request_id` **bằng đúng** id đó;
3. response ACK chỉ chạy khi nó park **một** `pending_ui_action` mới với id
   khác id vừa ACK (workflow nối tiếp);
4. action sai manifest → `uiActionRejected` → ACK thất bại, không dispatch.

Bốn mutant ghim bốn nhánh (empty response id, plain ACK, stale step, duplicate
step).

`resetTransientRequestState()` gọi `clearPending()` để ACK của server generation
cũ không thể rơi vào session khác sau restart. `TestAIAssistant` thêm 10 slot:
3 cho payload, 4 cho dispatcher và 3 test tích hợp — trong đó
`agentResponseWithoutRequestIdNeverReplaysHistory` đỏ nếu bất kỳ nhánh nào
trên bị đảo, còn `agentActionRejectionSendsFailureAck` ghim nhánh 4 (manifest
từ chối → ACK `success=false`, không dispatch).

### 4.20 Tách giao thức admin khỏi `AIAssistant` (đã đóng 2026-11)

Ba đường `restartModel` / `restartRAG` / `restartAgent` từng lặp lại trong
facade: kiểm tra server-ready, dựng URL + bearer, timeout, parse response và
phát status/error. `AIAdminClient` nay sở hữu trọn giao thức HTTP đó;
`AIAssistant` chỉ chuyển tiếp ba lệnh và signal, còn public
`IAIAssistantService` không đổi. `TestAIAssistant` dùng transport giả để ghim
port, success/error, trạng thái server-not-ready và cùng bearer của process.
Hai mutant mới bỏ bearer và bỏ server-ready guard; cả hai phải bị test giết.
Đợt đo cùng thay đổi phát hiện `MailMimeParser` tụt dưới floor cũ sau khi thêm
nhánh MIME; test multipart/base64/attachment nâng file lên 83,8 %, và mutant
thứ 99 ghim quyết định HTML phải thắng plain text trong `multipart/alternative`.

## 5. Nợ còn lại (có đo, chưa xử lý)

Xem bảng "coverage debt" trong `tests/README.md` — mỗi dòng là một file chưa
được test, kèm lý do (GUI-only, VTK-only, network-only) và hướng xử lý.

Nguyên tắc: nợ phải **được đo và được ghi**, không được biến mất khỏi báo cáo.

### 5.1 Dữ liệu at-rest phía C++

Nguyên tắc tương tự: **đã niêm phong thì phải ghi ra, chưa niêm phong thì
cũng phải ghi** — không có trạng thái "không biết".

| Dữ liệu | Trạng thái | Cơ chế |
|----------|-----------|--------|
| Lịch sử chat (`chat_sessions_<user>.json`) | **Đã niêm phong** | `SecretVault` (DPAPI CurrentUser trên Windows); trên Windows, tệp cũ phải được chuyển bằng `QtDataUpgrade` trước khi mở |
| Khoá licence, mật khẩu, SMTP credential | **Đã niêm phong** | `SecretVault` (`enc1:`) |
| **Khoá API của nhà cung cấp AI** | **Đã niêm phong** | `UserSettingsStore::secretKeys()` — khoá nằm trong namespace `secret_`, mã hoá bằng `SecretVault`; bản cũ trong `Config_User.ini` được chuyển ngoại tuyến |
| Tệp chat & thumbnail (thư mục con `Files` và `Images` trong `Upload` và `Thumbnails`) | **Đã niêm phong** | ADR 0031 — AES-256-GCM bằng **cùng key at-rest** mà dịch vụ AI dùng; giải mã hoàn toàn in-memory (§4.15) |
| **Trên POSIX** (`SecretVault`, `AtRestCipher`) | **Giới hạn nền tảng (documented)** | C++ app nhắm Windows Native (DPAPI + CNG); trên POSIX fallback lưu `plain:` có cảnh báo tường minh. AI Python service sở hữu cryptography độc lập trên mọi OS |

### 5.2 Vault fail-closed (đã đóng)

Trước đây `SecretVault::encrypt()` **fail-open**: khi `CryptProtectData` thất
bại trên Windows, bí mật được ghi thẳng vào đĩa dưới dạng `plain:<giá trị>`
— và `decrypt()` bóc marker đó *không cảnh báo*, nên hạ cấp bảo mật là
**vô hình**. Đây không phải giới hạn POSIX đã ghi nhận: đó là một lỗi trên
chính nền tảng có backend.

Đã đóng: `encrypt()` trả về chuỗi rỗng khi bảo vệ thất bại, và các caller
giữ nguyên giá trị đang lưu (`UserSettingsStore::storeSecret`,
`LicenseKeyLedger::save`). `SecretVault::protectionFailureFallback()` là quyết
định có tên, `setProtectionFailureForTesting()` là seam để ghim hành vi
fail-closed của các caller bằng mutation.

### 5.3 Nợ đã giải quyết & các quyết định kiến trúc

* **Nợ "ảnh đính kèm & thumbnail in-memory":** Đã giải quyết triệt để ở §4.15.
* **Nợ "SceneService testability":** Đã giải quyết triệt để ở §4.16.
* **Nợ "QPlugin unload lifecycle":** Đã giải quyết và chuẩn hoá tại ADR-0032 (§4.17).

#### `IAIAssistantService` là aggregate — **quyết định**, không phải nợ

`IUserManager` đã được tách thành các hợp đồng hẹp (§4.6) vì nó có **năm**
consumer độc lập, mỗi consumer chỉ dùng một phần bề mặt. `IAIAssistantService`
thì khác: nó có **đúng một** consumer (`AIAssistantPlugin`), và consumer đó
dùng **toàn bộ** bề mặt — vòng đời server (`startServer`/`stopServer`/
`isServerRunning`), phiên chat (`newChat`/`loadSession`/`renameSession`/
`deleteSession`/`getSessions`/`currentSessionId`), gửi/nhận (`sendMessage`,
`sendMessageToSession`, `getHistory`, `historyChanged`, `sessionsChanged`),
lỗi (`errorOccurred`), và cả nhánh agent (`executeAgentTask`/
`approveAgentAction`/`rejectAgentAction`/`reportUiActionResult` cùng bốn tín
hiệu agent). Một `IAIAssistantChatService` + `IAIAssistantServerService` sẽ
chỉ tạo ra hai interface mà cùng một lớp cài đặt cả hai, cùng một caller
resolve cả hai — tức là thêm bề mặt ABI (và một lần bump `kApiVersion`) mà
**không** cắt được phụ thuộc nào.

Quy tắc để đổi quyết định này (ghi lại để lần sau không phải suy lại): tách
khi và chỉ khi có **consumer thứ hai** chỉ cần một nửa bề mặt — ví dụ một
plugin "trạng thái server" chỉ đọc `serverStatus`/`serverStatusChanged`, hoặc
một cửa sổ lịch sử chỉ cần danh sách phiên. Lúc đó phép tách có một người
hưởng lợi đo được, và điều kiện "một caller dùng cả hai" không còn đúng.

## 6. Cách đo lại

```powershell
$env:PATH = "C:/Qt/6.9.3/msvc2022_64/bin;F:/PROJECTS/QT/vcpkg/installed/x64-windows/bin;$env:PATH"
cmake -B build -S . -G "Visual Studio 17 2022" `
  -DQT_QMAKE_EXECUTABLE=C:/Qt/6.9.3/msvc2022_64/bin/qmake.exe `
  -DBUILD_TESTING=ON `
  -DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME=F:/PROJECTS/QT/onnxruntime-1.20.1
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release --output-on-failure
python tests/coverage_gate.py
python tests/mutation_check.py
```

Bốn gate đều chạy offline (không tải ONNX Runtime 323 MB, không cài vcpkg).

### 6.1 Thứ tự chạy, và điều gì phải **xanh** trước khi kết luận

| bước | lệnh | phải xanh | nếu đỏ thì nghĩa là gì |
|------|-------|-----------|-----------------------|
| 1 | `cmake -DSOURCE_DIR=<repo> -P tests/CheckArchitectureBoundaries.cmake` | exit 0 | một luật ranh giới bị vi phạm |
| 2 | `ctest --test-dir build -C Release --output-on-failure` | 51/51 | một hợp đồng quan sát được bị phá |
| 3 | `python tests/coverage_gate.py` | "102 file(s) at or above their floors" | một file đã **thoát** khỏi phép đo, hoặc coverage **tụt** dưới floor |
| 4 | `python tests/mutation_check.py` | Mục tiêu "129/129 killed, 0 survived, 0 stale, 0 invalid" | một quyết định bảo vệ **không còn được ghim** |

Bước 4 **tự kiểm mục tiêu của mình trước khi rebuild** (file tồn tại, anchor
đúng một lần, header đã ghim) — nên nó đỏ **ngay** với danh sách mutant hỏng,
chứ không "chạy xong rồi không báo gì" như trước đây.

Số liệu trong tài liệu này lấy từ **output của các gate trên**, không viết
tay: đổi một số mà không đổi lệnh đo là tự ghi dối.
