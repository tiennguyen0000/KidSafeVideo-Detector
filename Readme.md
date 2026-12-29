# VGuard4Kids

Bản bàn giao nằm trong [submit/](submit/). Các bước cài đặt mới dưới đây áp dụng tại `submit/source/`; hướng dẫn chi tiết ở [HUONG_DAN_CAI_DAT.md](submit/HUONG_DAN_CAI_DAT.md).

Hệ thống đánh giá học đa phương thức hình ảnh–văn bản cho phân loại video tiếng Việt, hướng tới sàng lọc nội dung không phù hợp với trẻ em. Bốn nhãn thực nghiệm là `Safe`, `Aggressive`, `Sexual` và `Superstition`.

## Phạm vi mô hình

Hai cấu hình encoder được hỗ trợ:

| Cấu hình | Nhánh hình ảnh | Nhánh văn bản | Số chiều ảnh / text |
| --- | --- | --- | --- |
| Ultra-Light (`ultra_light`) | EfficientNet-B0 | Multilingual MiniLM-L12-v2 | 1280 / 384 |
| Balanced (`balanced`) | ResNet50 | SimCSE–PhoBERT | 2048 / 768 |

Mỗi cấu hình có ba lựa chọn huấn luyện: **Gated Fusion**, **Image Only** và **Text Only**. Encoder trích xuất đặc trưng được giữ cố định; pipeline huấn luyện lớp tổng hợp/phân loại trên các embedding đã tính trước. Các nhánh ảnh và text được tổng hợp độc lập trước khi kết hợp. Text lấy từ transcript và tiêu đề; mô hình phân loại không có encoder âm thanh và không đồng bộ frame–text theo timestamp.

Attention Fusion, semantic alignment và kiểm thử riêng đầu vào mâu thuẫn chưa được triển khai trong bản này. Balanced sử dụng encoder và head lớn hơn; kết quả hiện có chưa chứng minh cấu hình này luôn tốt hơn Ultra-Light.

## Kiến trúc phần mềm

- **React + Vite + Nginx:** giao diện nhập dữ liệu, huấn luyện, xem lịch sử và suy luận.
- **FastAPI:** API cho giao diện và điều phối yêu cầu.
- **Kafka + ZooKeeper:** hàng đợi cho các tác vụ bất đồng bộ.
- **Airflow LocalExecutor:** tổ chức pipeline ingestion, preprocessing, training và inference.
- **Spark `local[*]` + PyTorch CPU:** xử lý embedding và huấn luyện; Spark chạy trong container Airflow.
- **PostgreSQL 16:** một instance lưu metadata ứng dụng và metadata Airflow.
- **MinIO:** lưu video, mẫu đã xử lý, embedding và checkpoint.

## Cài đặt nhanh

Cần Docker Engine/Docker Desktop, Docker Compose v2 và Python 3.9+ để tạo cấu hình. Trên Windows, chạy Docker Desktop với WSL2. Các thư viện ứng dụng được cài trong Docker.

Tại thư mục chứa `docker-compose.yml`:

```bash
python3 setup_env.py
docker compose up -d --build
docker compose ps
```

Windows PowerShell có thể thay `python3` bằng `py -3`. Script tạo `.env` với mật khẩu PostgreSQL, MinIO và khóa Airflow mới, đồng thời tạo các thư mục dữ liệu. Không chạy lại script khi đã có `.env`. Tài khoản Airflow cục bộ mặc định là `admin` / `admin`.

| Thành phần | Địa chỉ |
| --- | --- |
| Giao diện | http://localhost:3000 |
| API health | http://localhost:8001/health |
| Swagger API | http://localhost:8001/docs |
| Airflow | http://localhost:8081 |
| MinIO Console | http://localhost:9001 |

Lần build đầu cần Internet để tải image, thư viện và trọng số encoder. Khi xử lý dữ liệu, cần cấp đủ RAM cho Docker và dung lượng ổ đĩa cho video/cache; nên bắt đầu với 16 GB RAM và ít nhất 30 GB dung lượng trống ngoài phần lưu dataset. Đây là cấu hình chuẩn bị môi trường, không phải số đo hiệu năng.

## Chuẩn bị dữ liệu

`data/` trong gói bàn giao được để rỗng. Dataset, checkpoint, database dump và khóa API không đi kèm. Sau khi khởi tạo, giao diện chưa có dữ liệu/lịch sử mô hình; cần nhập dữ liệu, tiền xử lý và huấn luyện trước khi dự đoán bằng model mới.

Nguồn dữ liệu: xem `DATASET_LINK.txt` ở thư mục bàn giao. Đường dẫn Kaggle ở đó là **placeholder cần thay bằng URL dataset thật**.

Bố trí dữ liệu sau khi tải:

```text
data/
  raw/
    labels.csv
    videos/
      Safe/
      Aggressive/
      Sexual/
      Superstition/
```

CSV UTF-8 cần các cột sau:

| Cột | Ý nghĩa |
| --- | --- |
| `link` | Định danh/URL video; cần có để nhập dữ liệu. |
| `category_real` | Nhãn thuộc bốn lớp; có thể dùng `label` nếu thiếu cột này. |
| `filename` | Đường dẫn tương đối trong `data/raw/videos`, ví dụ `Safe/video001.mp4`. |
| `speech2text` | Transcript có sẵn; parser cũng hỗ trợ tên `transcript`. |
| `title` | Tiêu đề, tùy chọn; parser cũng hỗ trợ `video_title`. |

Nếu không có file video cục bộ, ingestion thử tải từ URL; khả năng tải phụ thuộc nền tảng và tình trạng liên kết. Transcript có sẵn được nhập từ CSV; API Groq chỉ cần cho bước speech-to-text khi pipeline phải tạo transcript còn thiếu. Tìm kiếm YouTube cần `YOUTUBE_API_KEY`. Cấu hình các khóa tùy chọn trong `.env` rồi tạo lại container Airflow khi thay đổi.

## Chạy pipeline

1. Đặt CSV/video theo cấu trúc trên và mở giao diện để kích hoạt ingestion. Đường dẫn CSV trong Airflow là `/opt/airflow/data/raw/labels.csv`; có thể chọn file CSV khác trong giao diện.
2. Đợi ingestion và preprocessing hoàn tất. Theo dõi DAG trong Airflow; không kích hoạt training khi chưa có sample train/validation cho đủ bốn lớp.
3. Chọn Ultra-Light hoặc Balanced, rồi chọn Gated Fusion, Image Only hoặc Text Only. Training tính embedding bằng Spark, huấn luyện head và lưu checkpoint/metrics.
4. Xem trạng thái và kết quả tại trang Training. Sau khi có model được kích hoạt cho cấu hình tương ứng, có thể thử suy luận qua giao diện.

Có thể kích hoạt ingestion qua API mà chưa tự động train:

```bash
curl -X POST 'http://localhost:8001/api/ingest?csv_path=labels.csv&auto_train=false&mode=ultra_light'
```

Nếu dùng PowerShell, gọi `curl.exe`. DAG tự động nối tiếp preprocessing; nếu bật `auto_train`, training chỉ bắt đầu sau preprocessing. Không tắt Spark cho bước tính embedding huấn luyện.

## Số liệu thực nghiệm đã lưu

Đợt thực nghiệm trong báo cáo kiểm kê **6.538 video có nhãn**: 5.234 train, 652 validation, 652 test (xấp xỉ 80/10/10). Tạo biến thể trên train làm tăng số sample train lên 7.105; đây không phải 7.105 video độc lập. Các số dưới đây là kết quả test của checkpoint đã chọn theo validation:

| Cấu hình Gated Fusion | Test accuracy | Test macro F1 |
| --- | --- | --- |
| Ultra-Light | 81,75% | 82,10% |
| Balanced, lần chạy chính | 81,90% | 82,42% |

Các baseline đơn phương thức và kết quả từng lớp nằm trong báo cáo cùng CSV kết quả ở thư mục bàn giao. Không dùng kết quả tra cứu video đã biết để tính chất lượng mô hình: API có nhánh trả nhãn có sẵn với `source=feature_store`. Các chỉ số thực nghiệm nêu trên đến từ tập test trong pipeline training.

## Cấu trúc mã nguồn

```text
backend/
  api/                 Endpoint FastAPI
  airflow/dags/        Pipeline Airflow
  common/              Data, IO, model, Spark và pipeline dùng chung
  scripts/             Kiểm tra dữ liệu, export metrics và bảo trì schema
frontend/              React, asset và cấu hình Vite
config/                Cấu hình encoder, nhãn và tiền xử lý
docker/                Dockerfile, dependency, Nginx, SQL khởi tạo
data/                  Rỗng khi bàn giao
.env.example           Cấu hình mẫu, không chứa khóa API
setup_env.py           Tạo .env và thư mục dữ liệu cục bộ
docker-compose.yml     Khởi chạy các dịch vụ
```

## Theo dõi và dừng hệ thống

```bash
docker compose logs -f api airflow
docker compose down
```

`docker compose down` giữ các volume PostgreSQL, MinIO và cache để lần khởi động sau dùng tiếp. Các file SQL trong `docker/init-db` được chạy khi volume PostgreSQL khởi tạo lần đầu.
