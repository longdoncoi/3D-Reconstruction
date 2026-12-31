# Chuyển đồng loạt sang giao diện desktop v4

Dùng tài liệu này cho bản có `Config/agent_action_manifest.json` phiên bản 4.
Phát hành ứng dụng, AppCore, plugin, dịch vụ Python, cấu hình và công cụ
huấn luyện cùng một đợt. Không trộn tệp nhị phân giữa hai bản.

## Trước khi xếp lịch

- Kiểm kê theo máy và tài khoản Windows, kể cả máy ít kết nối. Ghi phiên
  bản, mã băm gói, đường dẫn dữ liệu, nơi giữ khóa, bên gọi bên ngoài,
  người chịu trách nhiệm và kết quả diễn tập. Giữ thông tin nhạy cảm trong
  hệ thống vận hành có kiểm soát truy cập. Báo cáo chung chỉ chứa số lượng.
- Xác nhận từng peer dùng [hợp đồng A2A mới](../AIAssistant/Docs/adr/0069-a2a-single-contract.md).
  Cấu hình riêng `AI_A2A_OUTBOUND_TOKEN` cho bên gọi. Không dùng lại token
  nhận yêu cầu. Kiểm tra HTTPS, mã hội thoại, phân quyền, tiếp tục tác vụ
  và lấy kết quả với chính các peer dự kiến phát hành.
- Đối chiếu 29 ID hành động trong manifest bản này. Công cụ duy nhất là
  `application_action`, ví dụ `mail.open`. Các tên công cụ cũ bị từ chối.
  Nhãn plugin tích hợp là `builtin.tools`, danh tính kiểm toán cục bộ là
  `desktop-local`. Cập nhật bộ lọc log và cấu hình tích hợp tương ứng.
- Hoàn thành các lệnh còn dùng tên cũ trên bản cũ. Kiểm tra từng yêu cầu
  đang chờ theo ID, phiên, chủ sở hữu, nội dung cần xác nhận và thời hạn.
  Không tự phê duyệt, gia hạn quyền hoặc suy đoán chủ sở hữu. Nếu không
  thể xác minh, giữ nguyên dữ liệu và dừng phát hành.
- Kiểm tra khả năng khôi phục bản cũ trên máy thử. Khóa DPAPI gắn với
  tài khoản Windows. Dùng đúng tài khoản, quyền truy cập và đường dẫn
  logic của hồ sơ, kể cả đường dẫn tuyệt đối trong tệp chat. Bản sao phải
  được bảo vệ cùng mức với dữ liệu gốc. Không đưa khóa hoặc bản sao vào Git.

## Chuẩn bị bộ cài

Từ thư mục gốc trên PowerShell, dùng môi trường đã cấu hình trong
[README](../README.md). Gói bảo trì cần có `QtDataUpgrade.exe`, AppCore
và các DLL tương ứng. Công cụ này chạy riêng trước khi mở ứng dụng.

CMake cài công cụ vào cùng thư mục `bin` với ứng dụng và AppCore.
Workflow phát hành lấy các tệp này từ `cmake --install`, bổ sung DLL
rồi chạy `QtDataUpgrade.exe --check` trên hồ sơ tạm trước khi tạo MSI.
Nếu dùng bộ cài mới, chuẩn bị bộ tệp cùng phiên bản trong thư mục riêng
trước khi thay bản cũ. Đặt `$upgrade` trỏ đến `QtDataUpgrade.exe` trong
bộ tệp đó thay cho đường dẫn build ở ví dụ dưới. Giữ các DLL bên cạnh
tệp thực thi. Không chạy công cụ trực tiếp trên hồ sơ đang mở.

```powershell
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --no-tests=error --output-on-failure
python -m AIComputerVision.cvtrain.cli --verify-manifest
python AIAssistant/scripts/upgrade_state.py --help
```

Xác minh cùng dấu nhận dạng ABI do CMake tạo, cùng phiên bản API plugin và
đủ sáu plugin. Kiểm tra riêng khả năng từ chối sai phiên bản và sai ABI.
Thử nạp và suy luận bằng cả ba mô hình phát hiện, phân đoạn và theo dõi.
Chỉ huấn luyện khi được yêu cầu riêng. Lệnh huấn luyện yêu cầu chọn rõ
`--det`, `--seg` hoặc `--track` và có thể chọn nhiều vai trò cùng lúc.

## Chuyển dữ liệu trong thời gian bảo trì

1. Đóng luồng nhận yêu cầu. Chờ tác vụ chạy xong hoặc đưa về trạng thái
   chờ đã xác minh. Dừng Qt và dịch vụ ghi dữ liệu. Chụp bản sao đồng bộ
   ứng dụng cũ, plugin, Python, cấu hình, khóa, chat, tệp đính kèm, SQLite
   và các tệp đi kèm, checkpoint và hàng đợi. Kiểm tra đọc lại và mã băm.
2. Chạy các bước dưới đây trên bản sao thử trước. Mỗi lệnh phải trả mã 0
   trước khi thực hiện bước tiếp. Chỉ chạy thao tác tương ứng với dữ liệu
   thực tế. Không tạo khóa mới thay cho khóa bị mất.
3. Xác định riêng hai đường dẫn dưới đây cho đúng tài khoản chạy ứng dụng.
   Khi diễn tập, trỏ cả hai tới bản sao được bảo vệ. Tạo trước các thư mục
   đích với quyền phù hợp.
   - Đặt `APP_DATA_DIR` theo môi trường **của tiến trình Python**. Khi Qt
     khởi chạy dịch vụ, `AIServerProcessController` luôn truyền giá trị
     `QStandardPaths::AppDataLocation` của ứng dụng, kể cả bản phát triển.
     Dữ liệu Python nằm trong thư mục con `AIAssistant`. Nếu chạy dịch vụ
     riêng với thư mục dữ liệu tùy chỉnh, đối chiếu `$state` và `$cache`
     với đường dẫn thực tế của dịch vụ trước khi chạy.
   - Đặt `QT_PROFILE_ROOT` cho phiên PowerShell bảo trì, trỏ thẳng đến
     `AppConfig::dataRootDir()`, nơi chứa `Config`, `Upload` và `Thumbnails`.
     Bản cài đặt dùng `<AppDataLocation>/3D-Reconstruction`. Bản phát triển
     dùng thư mục dự án có `CMakeLists.txt` mà Qt tìm được từ thư mục chứa
     ứng dụng. Biến này chỉ dùng trong ví dụ, không đổi nơi Qt lưu dữ liệu.

```powershell
if (-not $env:APP_DATA_DIR -or -not $env:QT_PROFILE_ROOT) { throw "Chưa chọn đủ hai thư mục" }
$qtRoot = (Resolve-Path -LiteralPath $env:QT_PROFILE_ROOT).Path
if (-not ((Test-Path -LiteralPath (Join-Path $qtRoot 'Config/Config.ini') -PathType Leaf) -or
          (Test-Path -LiteralPath (Join-Path $qtRoot 'Config/Config_User.ini') -PathType Leaf))) {
    throw "Không tìm thấy cấu hình hồ sơ Qt"
}
$pythonRoot = (Resolve-Path -LiteralPath $env:APP_DATA_DIR).Path
$state = Join-Path $pythonRoot 'AIAssistant'
$cache = Join-Path $state 'Cache'
[pscustomobject]@{ Qt = $qtRoot; Python = $state; Cache = $cache }
$upgrade = '.\build\Release\QtDataUpgrade.exe'
$script = 'AIAssistant/scripts/upgrade_state.py'
```

### Khóa mặc định trên Windows

Nếu bản cũ đã tạo tệp khóa mặc định chưa bọc bằng DPAPI, dùng các lệnh
dưới đây. Không áp dụng cho khóa ngoài do người vận hành cấu hình qua
`AI_STORAGE_KEY` hoặc `AI_STORAGE_KEY_FILE`. Tệp `.dpapi-backup` phải
được bảo vệ và lưu lại cùng bản sao khôi phục.

```powershell
$key = Join-Path $env:LOCALAPPDATA '3d-reconstruction/ai_assistant.key'
python $script --check --key $key
python $script --apply --key $key
```

### Hồ sơ Qt

```powershell
& $upgrade --check $qtRoot
& $upgrade --apply $qtRoot
& $upgrade --check $qtRoot
```

- Đối chiếu `files`, `verified`, `completed`, `failed`, `pending` và
  `changes`. Trước khi mở lại, hai số lỗi và chưa xử lý phải bằng 0.
  Lần kiểm tra cuối phải có `changes=0`. Đối chiếu số phiên, ID, tin nhắn,
  tệp, bí mật và giấy phép với kiểm kê theo từng tài khoản. Chỉ so khớp
  bí mật trong môi trường thử. Không in giá trị trong log.
- Công cụ đọc `Config/Config.ini`, `Config/Config_User.ini`, các tệp
  `Config/chat_sessions_*.json` cùng thư mục con `Images` và `Files` trong
  `Upload` và `Thumbnails`. Không chuyển ảnh đại diện. Khi gặp
  `password_reset_required`, thực hiện nâng cấp thông tin đăng nhập bằng
  bản cũ với chủ tài khoản hoặc quy trình đặt lại mật khẩu hợp lệ.
- Tệp hỏng, khóa không đọc được, tham chiếu tệp bị thiếu, bản ghi xung đột
  hoặc lỗi ghi đều chặn phát hành. Thư mục `.qt-upgrade-v1` chứa chỉ mục
  và bản sao phục hồi. Nếu lượt trước đã khôi phục, lưu trữ bản sao đó
  ở chỗ được bảo vệ trước khi chạy lượt chuyển mới.

### Dịch vụ Python

Đích hiện tại là `AIAssistant/Cache/tasks.sqlite` và đường dẫn checkpoint
được cấu hình chính xác. Nếu còn đường dẫn cũ, chép từng cơ sở dữ liệu
bằng SQLite, gồm các bản ghi đã commit trong WAL. Không chép rời từng
tệp vào thư mục đang hoạt động. Kiểm tra cả bộ nhớ, chỉ mục và trọng số
còn ở cây `AITraining` trước khi bỏ cây cũ. Chỉ chuyển thành phần đúng
vai trò và xác minh mã băm. Chỉ mục dẫn xuất có thể dựng lại từ nguồn
đã kiểm tra. Dịch vụ không tự tìm cây cũ khi khởi động.

```powershell
$source = Join-Path $state 'tasks.sqlite'
$target = Join-Path $cache 'tasks.sqlite'
python $script --check --sqlite $source $target
python $script --apply --sqlite $source $target
python $script --check --sqlite $source $target
```

Dùng cùng cú pháp với checkpoint nếu vị trí hoặc đuôi tệp thay đổi.
Không ghi đè cơ sở dữ liệu đích đã khác nguồn. Với dữ liệu trước định
dạng ràng buộc từng dòng, xác minh nguồn tin cậy rồi dùng
`python AIAssistant/scripts/migrate_state_row_binding.py` trên bản sao
đích và chạy lại với `--verify`. Dùng
`python AIAssistant/scripts/seal_plaintext_state.py` trên bản sao nguồn
tin cậy khi cần niêm phong dữ liệu trước mã hóa. Sau thay đổi nội dung,
dùng bản sao đồng bộ toàn bộ để khôi phục.

Với hàng đợi đã niêm phong, biến `$frozenQueue` trỏ tới bản sao nguồn,
`$owners` trỏ tới tệp JSON được bảo vệ ánh xạ từng mã yêu cầu sang chủ
sở hữu đã xác minh. Đích phải trống hoặc trùng khớp. Không ghi lên tệp
gốc. Thực hiện trên thư mục đích tách riêng khi cần bổ sung chủ sở hữu.

```powershell
$queue = Join-Path $state 'pending_agent_actions.json'
python $script --check --pending $frozenQueue $queue $owners
python $script --apply --pending $frozenQueue $queue $owners
python $script --check --pending $frozenQueue $queue $owners
```

Kiểm tra lại trạng thái, ID, chủ sở hữu, phiên và số bản ghi sau khi
khởi động lại. Mỗi lệnh Python báo kết quả cho một tệp. Trường `changes`
ở chế độ `--check` cho biết tệp có cần thay đổi hay không.

Khi tạo SQLite hoặc hàng đợi mới, công cụ ghi tệp xác nhận `.upgrade-v1`
cạnh đích. Giữ tệp này cùng đích trên cùng hệ thống tệp và giữ nguyên
đường dẫn nguồn cho đến khi kết thúc thời hạn khôi phục. Đích trùng khớp
đã có sẵn không được cấp xác nhận. Khi gặp tệp xác nhận còn sót sau gián
đoạn, dừng và đối chiếu với bản sao đồng bộ trước khi chạy tiếp.

## Mở lại hoặc khôi phục

- Thay toàn bộ bộ cài một lần khi các bước trên đã đạt. Vẫn đóng luồng
  nhận yêu cầu công khai. Dùng tài khoản thử để đăng nhập, mở chat, xem
  tệp và chạy một hành động Qt. Đối chiếu một `request_id` duy nhất,
  kết quả trả về và nội dung cuối hiển thị. Kiểm tra A2A qua hai tài
  khoản, từ chối truy cập chéo, khởi động lại và tiếp tục đúng một lần.
- Nếu còn máy chưa xác nhận, bản ghi chưa đối chiếu hoặc kiểm tra lỗi,
  giữ luồng nhận yêu cầu đóng. Khi xác nhận toàn bộ, mở lại và theo dõi
  lỗi giải mã, lỗi quyền, tác vụ treo, lỗi plugin và kết quả trả về.
- Nếu lỗi khi chưa có ghi mới, dừng mọi tiến trình. Dùng `--rollback`
  với đúng tham số nguồn và đích của lần chuyển Python. Chỉ đích do công
  cụ tạo và còn khớp với tệp xác nhận mới được chuyển sang `.rolled-back`.
  Nếu thiếu xác nhận, đích được giữ nguyên (`changes=0`). Đối chiếu với
  kết quả `--apply` ban đầu trước khi mở lại. Chạy
  `& $upgrade --rollback $qtRoot` nếu đã chuyển hồ sơ Qt, rồi khôi phục khóa
  bằng `python $script --rollback --key $key` nếu đã bọc khóa. Khôi phục
  đồng thời bộ cài, cấu hình và dữ liệu về cùng mốc. Đối chiếu mã băm
  cùng khả năng mở hội thoại và tiếp tục tác vụ trước khi mở lại.
- Khi đã phát sinh ghi mới, chụp thêm bản sao sau lỗi và đối soát các
  thay đổi. Không ép khôi phục khi công cụ từ chối. Kiểm tra toàn bộ hồ
  sơ và bộ phiên bản đã khôi phục trước khi nhận yêu cầu trở lại.
