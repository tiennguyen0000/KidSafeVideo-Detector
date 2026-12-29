# VGuard4Kids Mobile

Ứng dụng React Native + Expo + TypeScript dùng chung FastAPI với `frontend/`.
Điều hướng bằng Expo Router, hỗ trợ Android, iOS và bản xem trước trên web.

## Chạy ứng dụng

Yêu cầu Node.js tương thích Expo SDK 58 (nên dùng Node 24 LTS).
Tại thư mục gốc dự án, chạy backend bằng Docker Compose như README gốc.
Sau đó:

```sh
cd mobile
npm ci
npm start
```

Mở bằng Expo Go tương thích SDK 58 hoặc development build. Chọn `a` để mở
Android Emulator, `i` cho iOS Simulator trên macOS. Chạy `npm run web` để xem
giao diện trên trình duyệt. Máy ảo cần được cài đặt và khởi chạy sẵn.

Với điện thoại thật khi mạng LAN/WSL không truy cập được Metro, dùng:

```sh
npm run start:tunnel
```

Lệnh này mở Expo Go qua ngrok trên cổng 8083. Lần đầu Expo CLI có thể hỏi cài
`@expo/ngrok` toàn cục. Giữ terminal chạy và mở mã QR/liên kết vừa được in ra.
Khi thay đường hầm, quay về Home của Expo Go rồi mở liên kết mới.
Nếu gặp `Failed to download remote update`, kiểm tra manifest và bundle qua
đường hầm; HTTP 200 ở `/status` chưa xác nhận điện thoại tải được bundle.
Đường hầm Metro chỉ chuyển mã ứng dụng; địa chỉ backend vẫn cấu hình riêng bên dưới.

## Kết nối backend

Trong **Cài đặt → Kết nối máy chủ**, nhập địa chỉ FastAPI và chọn **Lưu và kết nối**:

| Môi trường | Địa chỉ |
| --- | --- |
| Android Emulator chuẩn | `http://10.0.2.2:8001` |
| iOS Simulator / web trên máy backend | `http://localhost:8001` |
| Điện thoại thật | `http://<IP-LAN-máy-backend>:8001` |

Điện thoại và máy chủ phải truy cập được nhau qua mạng; mở cổng 8001 trên
firewall nếu cần. Với Docker trong WSL, dùng IP LAN của Windows và bảo đảm
cổng Docker được công bố tới mạng LAN. `localhost` trên điện thoại là chính
điện thoại, không phải máy chạy backend.

Có thể sao chép `.env.example` thành `.env.local` rồi sửa `EXPO_PUBLIC_API_URL`
để đặt địa chỉ mặc định trước khi khởi động Metro. Cài đặt đã lưu trong ứng dụng
sẽ ưu tiên hơn biến môi trường. Không đưa khóa API vào biến `EXPO_PUBLIC_*`.
Backend cần Airflow, Kafka, Citus và MinIO hoạt động để tìm kiếm/phân loại/train;
không chỉ riêng FastAPI. Web chạy qua HTTPS cần API HTTPS để tránh mixed content.

## Chức năng

- **Khám phá:** tìm video, theo dõi tìm kiếm và batch inference; lọc video/Shorts,
  lọc nhãn an toàn/cần chú ý, thử lại lỗi; che nội dung trước khi có kết quả và
  che video nguy hại cho tới khi người dùng chủ động mở; xem video trong trình phát.
- **Huấn luyện:** chọn Ultra-Light/Balanced, Gated Fusion/
  Image Only/Text Only; chỉnh epoch, tái sử dụng cache; nhập CSV sẵn có trên server,
  tiền xử lý, auto-train; theo dõi job và khôi phục job sau khi mở lại ứng dụng;
  thư viện model, metrics theo epoch, ma trận nhầm lẫn, phân tích lỗi và gate weights.
- **Cài đặt:** sáng/tối, mode mặc định, địa chỉ API; trạng thái API/database và
  số liệu hệ thống. Cài đặt lưu cục bộ qua AsyncStorage.

Model chạy trên backend. Ứng dụng không tải hay huấn luyện model trên điện thoại.
Danh sách xuất hiện ngay sau tìm kiếm. Kết quả cache theo mode hiện ngay và cho phép xem;
video mới cập nhật riêng theo từng bước tải, tiền xử lý và nhận diện. Một video lỗi không
ẩn danh sách hoặc kết quả của video khác; **Thử lại** chỉ gửi lại video tương ứng.
Mặc định hiển thị tất cả video. Search DAG có thể trả cả video thường và Shorts;
nếu bộ lọc loại video không có kết quả, app hiển thị toàn bộ danh sách kèm thông báo.
TikTok có thể xem khi backend trả dữ liệu tương ứng; DAG tìm kiếm hiện tại chỉ tìm YouTube.
Khi dừng theo dõi, job trên server vẫn tiếp tục. Các request theo dõi được hủy
khi thay máy chủ/mode hoặc unmount và tạm ngừng khi ứng dụng chạy nền.
Trình phát nhúng có thể bị nền tảng hoặc chủ sở hữu video hạn chế; dùng **Mở video gốc**.
WebView gửi `Referer` dạng `https://<applicationId>/` khi mở YouTube theo yêu cầu
nhận diện ứng dụng của YouTube (lỗi 153 nếu thiếu). `expo-application` lấy ID đang
chạy thực tế: Expo Go hoặc ứng dụng đã cài. Khung phát có chiều cao tối thiểu 200 px.

## Kiểm tra và build

```sh
npm run typecheck
npm run lint
npm test
npx expo install --check
npx expo-doctor
npm run export:web
npx expo export --platform android --output-dir dist-android
npx expo export --platform ios --output-dir dist-ios
```

Xuất bundle không đồng nghĩa đã build APK/IPA hay kiểm tra trên thiết bị thật.
Để tạo APK thử nghiệm bằng Expo Build, đăng nhập tài khoản Expo rồi chạy:

```sh
npx eas-cli@latest build --platform android --profile preview
```

`eas.json` có sẵn profile development, preview (APK) và production. Trước khi
phát hành, đặt application ID, ký ứng dụng và API HTTPS theo môi trường triển khai.

## APK Android cài trực tiếp

Bản 1.0.1 sửa luồng tìm kiếm và nhận diện, dùng versionCode 2 để cài cập nhật
trên bản 1.0.0. APK được lưu tại `artifacts/VGuard4Kids-1.0.1.apk` sau khi build.
Thư mục `artifacts/` không đưa lên Git hay gửi lại vào gói build.
File `.sha256` và `.validation.json` bên cạnh ghi nhận kiểm tra toàn vẹn,
chữ ký APK v2, package `com.vguard4kids.mobile`, chế độ release và JS bundle nhúng sẵn.

Tải APK về điện thoại Android 7.0 trở lên, mở file và cho phép ứng dụng đang mở
file cài đặt từ nguồn này nếu Android yêu cầu. Bản `preview` chạy độc lập,
không cần Expo Go hay Metro. Sau khi cài, vào **Cài đặt → Kết nối máy chủ** để
nhập địa chỉ API mà điện thoại truy cập được. Model và dữ liệu vẫn chạy ở backend.

Để build lại, dùng lệnh Expo Build bên trên trong thư mục `mobile/`.
File `.easignore` ở gốc repository giới hạn gói upload vào mã nguồn mobile,
loại backend, dữ liệu, file môi trường và các bản build cũ.

Nếu app báo tải video thất bại, kiểm tra log task `ingest_from_youtube_search`
trong DAG `data_ingestion`. Image Airflow cần cả `yt-dlp[default]` và Deno để xử lý
YouTube hiện tại; phiên bản được khai báo trong `docker/requirements/youtube-requirements.txt`
và `docker/airflow.Dockerfile`. Sau khi sửa các file này, build lại service Airflow.

## Cấu trúc

```text
src/app/          Ba màn hình và layout điều hướng
src/components/  UI, video card/player, modal metrics
src/hooks/       Tìm kiếm/inference và theo dõi training
src/lib/         API client, kiểu dữ liệu và xử lý domain
src/state/       Cấu hình, theme và lưu trữ cục bộ
```

Tài liệu nền tảng: [Expo SDK 58](https://docs.expo.dev/versions/v58.0.0/).
