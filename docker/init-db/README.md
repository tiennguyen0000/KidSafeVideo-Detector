# Khởi tạo CSDL phân tán trong `docker/init-db`

Thư mục này hiện chỉ còn **một chế độ khởi tạo duy nhất**:

- `PostgreSQL + Citus`
- không còn chế độ PostgreSQL 1 node
- không còn lớp tương thích cũ kiểu bảng/view `videos`

Mục tiêu là giữ hệ thống nhất quán với kiến trúc phân tán thật đang dùng trong đồ án.

## Luồng khởi tạo

Khi `docker compose up --build` chạy từ DB trắng, coordinator sẽ thực thi lần lượt:

1. `00-citus-init.sql`
2. `01-init-distributed.sql`
3. `02-horizontal-fragmentation.sql`
4. các file migration bổ sung như `03-*`, `04-*`, `05-*`, `06-*`

## Từng file làm gì

### `00-citus-init.sql`

File này biến PostgreSQL thành một **Citus cluster**:

- bật extension `citus`
- đăng ký `4 worker nodes`
- đặt số shard mặc định
- bật một số tối ưu cho distributed query

Vì sao cần bước này:

- coordinator phải biết các worker nào tham gia cụm
- từ đây mới có thể `distribute` bảng ra nhiều node
- nếu không có bước này thì toàn bộ schema phía sau chỉ là PostgreSQL thường

Lưu ý:

- file này có cơ chế retry khi add worker
- mục đích là tránh lỗi lúc coordinator lên sớm hơn worker

### `01-init-distributed.sql`

File này tạo **schema logic** của hệ thống.

Điểm quan trọng nhất là bảng video đã được tách thành:

- `videos_meta`: phần nhẹ, hay truy cập
- `videos_content`: phần nặng như `title`, `transcript`, `storage_path`

Đây là **phân mảnh dọc** ở mức thiết kế bảng.

Ngoài ra file này còn tạo các bảng nghiệp vụ chính:

- `video_preprocess`
- `samples`
- `predictions`
- `fusion_config`
- `model_registry`
- `search_results`
- `training_metrics`
- `sample_predictions`
- `gate_weights`

Vì sao làm vậy:

- metadata và content của video có đặc tính truy cập khác nhau
- phần huấn luyện, suy luận, cache, metric được tách thành các bảng đúng theo nghiệp vụ
- code backend và API bây giờ đọc trực tiếp các bảng thật này, không đi qua lớp tương thích cũ

### `02-horizontal-fragmentation.sql`

File này mới là nơi biến các bảng thành **distributed tables** hoặc **reference tables**.

#### Nhóm phân tán theo `video_id`

- `videos_meta`
- `videos_content`
- `video_preprocess`
- `samples`
- `predictions`

Ý nghĩa:

- mọi dữ liệu gắn với cùng một video đi về cùng một nhóm shard
- các join theo `video_id` có cơ hội chạy cục bộ, ít tốn mạng hơn

#### Nhóm phân tán theo `model_id`

- `training_metrics`
- `sample_predictions`
- `gate_weights`

Ý nghĩa:

- dữ liệu phân tích của cùng một model được đặt gần nhau
- các màn hình như metrics, error analysis, gate weights sẽ hợp logic hơn

#### Nhóm `reference table`

- `fusion_config`
- `model_registry`
- `search_results`

Ý nghĩa:

- đây là các bảng nhỏ, đọc nhiều
- Citus sao chép chúng lên mọi worker để giảm nhu cầu kéo dữ liệu qua mạng

### Các file migration bổ sung

Sau 3 file chính, thư mục này còn vài file mở rộng schema:

- `02-remove-mode-column.sql`
  - bỏ cột `mode` cũ ở bảng `samples`
  - lý do: sample bây giờ là dữ liệu dùng chung, không nên gắn chặt với một mode train/inference cụ thể
- `03-add-training-metrics.sql`
  - tạo bảng `training_metrics`
  - mở rộng `model_registry` để lưu `training_config`, `best_epoch`, `total_epochs`, `training_time_seconds`
  - lý do: tách metric theo từng epoch khỏi metadata tổng quát của model
- `03-verify-citus.sql`
  - không tạo dữ liệu nghiệp vụ mới
  - dùng để kiểm tra cluster, shard, colocation và trạng thái phân phối
  - lý do: giúp xác nhận cụm Citus đã được khởi tạo đúng
- `04-add-search-results.sql`
  - tạo bảng `search_results`
  - thêm hàm dọn cache hết hạn
  - lý do: kết quả search cần được chia sẻ giữa API và Airflow qua DB thay vì cache trong RAM
- `05-add-sample-predictions.sql`
  - tạo bảng `sample_predictions`
  - lý do: lưu dự đoán ở mức từng sample để phục vụ error analysis, confusion samples và UI phân tích
- `06-add-gate-weights.sql`
  - tạo bảng `gate_weights`
  - lý do: lưu riêng thống kê trọng số fusion của model, thay vì nhồi toàn bộ vào một JSON lớn

## Vì sao kiến trúc này hợp lý

Thiết kế hiện tại có 2 trục phân tán rõ ràng:

- trục `video_id`: phục vụ ingest, preprocessing, inference
- trục `model_id`: phục vụ training, metrics, phân tích lỗi

Điều này hợp lý vì hệ thống thực tế cũng có 2 cụm nghiệp vụ lớn:

- xử lý dữ liệu video
- quản lý và phân tích model

Ngoài ra, việc tách `videos_meta` và `videos_content` giúp:

- query thống kê nhẹ hơn
- giảm đọc thừa transcript/storage path khi không cần
- phù hợp hơn với tư duy CSDL phân tán thay vì giữ một bảng video quá to

## Những gì đã bị loại bỏ

Sau đợt làm gọn này, hệ thống không còn:

- file init cho PostgreSQL 1 node
- schema khởi tạo kiểu cũ chỉ phục vụ local non-distributed
- `videos` compatibility view để “giả lập” schema cũ
- logic backend phụ thuộc vào `videos`, `training_samples`, `training_samples_v2` như nguồn dữ liệu chính

Nói ngắn gọn:

- DB bây giờ là **Citus-only**
- code cũng đã được chỉnh theo đúng schema phân tán thật, với bảng sample chuẩn là `samples`

## Thuật ngữ

### `Coordinator`

Node điều phối của Citus. Node này nhận query từ ứng dụng rồi phân phối công việc cho worker.

### `Worker node`

Node chứa shard dữ liệu và thực thi một phần query.

### `Shard`

Một mảnh dữ liệu con của bảng phân tán.

### `Distributed table`

Bảng được chia dữ liệu ra nhiều worker theo một cột phân phối.

### `Reference table`

Bảng nhỏ được sao chép sang mọi worker để join/lookup thuận tiện hơn.

### `Vertical fragmentation`

Phân mảnh dọc: tách cột của một bảng thành nhiều bảng khác nhau. Ở đây là `videos_meta` và `videos_content`.

### `Horizontal fragmentation`

Phân mảnh ngang: chia các dòng dữ liệu của bảng theo khóa phân phối, ví dụ `video_id` hoặc `model_id`.

### `Hash distribution`

Phân phối dữ liệu bằng hàm băm của khóa phân phối. Đây là cơ chế chính đang dùng trong hệ thống.

### `Co-location`

Đặt các bảng có cùng khóa phân phối vào cùng nhóm shard để join cục bộ hiệu quả hơn.

## Kết luận

`docker/init-db` hiện không còn là nơi chứa nhiều cách khởi tạo khác nhau nữa.  
Nó đã được làm gọn thành một hướng duy nhất:

- khởi tạo Citus cluster
- tạo schema phân tán thật
- phân phối bảng theo đúng nghiệp vụ của hệ thống

Đây là cách phù hợp hơn cho đồ án/demo hệ phân tán vì phần thiết kế CSDL và phần code chạy thật đã thống nhất với nhau.
