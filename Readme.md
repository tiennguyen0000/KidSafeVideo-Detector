# VGuard4Kids

VGuard4Kids là hệ thống đa phương thức phát hiện nội dung video không phù hợp với trẻ em trên TikTok, YouTube Shorts và YouTube. Hệ thống kết hợp **hình ảnh** (16 khung hình), **văn bản** (transcript + tiêu đề) và, ở chế độ Ultra-Light, **âm thanh** (tiếng động, nhạc nền) để phân loại video thành bốn nhóm:

- `Safe`
- `Aggressive`
- `Sexual`
- `Superstition`

Danh sách các cải tiến so với phiên bản trong báo cáo, kèm lý do và số liệu: xem [IMPROVEMENTS.md](IMPROVEMENTS.md).

## Điểm nổi bật

- Hai chế độ encoder:
  - **Ultra-Light:** EfficientNet-B0 + Multilingual MiniLM (+ PANNs CNN14 cho âm thanh), chạy được trên CPU.
  - **Balanced:** ResNet50 + SimCSE-PhoBERT, khai thác ngữ nghĩa tiếng Việt tốt hơn.
- Encoder đóng băng, embedding được tính một lần và cache trên MinIO; phần được huấn luyện là Attention Pooling + **Gated Fusion** (GMU).
- Gated Fusion 2 nhánh (ảnh + text) hoặc 3 nhánh (ảnh + text + âm thanh, chỉ Ultra-Light).
- Baseline để so sánh: Image Only, Text Only, Average Fusion.
- Pipeline hoàn chỉnh: tìm kiếm/thu thập video, tiền xử lý, huấn luyện, suy luận.
- Kiến trúc microservices: React, FastAPI, Airflow, Kafka, Spark, MinIO và PostgreSQL/Citus.

## Kết quả (Ultra-Light, tập test 652 mẫu)

| Mô hình | Test accuracy | Test macro-F1 |
| --- | --- | --- |
| Image Only, 5 seed | 74,94 ± 0,79% | 0,753 ± 0,008 |
| Text Only, 5 seed | 72,73 ± 0,71% | 0,734 ± 0,008 |
| Average Fusion (ảnh + text), 5 seed | 81,66 ± 0,92% | 0,823 ± 0,008 |
| Gated Fusion (ảnh + text), 5 seed | 81,81 ± 0,72% | 0,825 ± 0,007 |
| **Gated Fusion + âm thanh**, 5 seed | **83,13 ± 0,73%** | **0,837 ± 0,007** |

5-fold cross-validation trên train + val (chia theo video): thêm âm thanh tăng accuracy +0,90 ± 0,33 điểm và macro-F1 +1,09 ± 0,37 điểm, tốt hơn ở cả 5/5 fold. Chi tiết: [IMPROVEMENTS.md](IMPROVEMENTS.md).

## Dữ liệu

ViHarm4Kids gồm **6.537 video tiếng Việt** từ TikTok, YouTube Shorts và YouTube. Video được chia **80/10/10** theo từng lớp thành train/val/test. Lớp Sexual và Superstition được nhân đôi (augmentation) trong tập train, nên số sample là train 7.103 / val 652 / test 652.

## Khởi chạy

Yêu cầu: Docker và Docker Compose (trên Windows nên chạy trong WSL).

1. Tạo file `.env` với các biến PostgreSQL, MinIO, Airflow, Kafka và API key:
   - `YOUTUBE_API_KEY`: API key YouTube Data API v3, dùng cho chức năng tìm kiếm video.
   - `GROQ_API_KEY` / `GROQ_API_KEYS`: dùng cho speech-to-text (Whisper qua Groq).
2. Chạy:

```bash
docker compose up -d --build
```

Sau khi sửa `.env`, cần **tạo lại** container (`docker compose up -d airflow`), `restart` không nạp lại biến môi trường.

Các dịch vụ chính:

| Dịch vụ | Địa chỉ |
| --- | --- |
| Giao diện | http://localhost:3000 |
| FastAPI | http://localhost:8001 |
| Airflow | http://localhost:8081 |
| MinIO Console | http://localhost:9001 |
| PostgreSQL/Citus (DBeaver, psql) | `localhost:5433` |

Kiểm tra hoặc dừng hệ thống:

```bash
docker compose ps
docker compose down
```

## Huấn luyện

Huấn luyện từ giao diện: **Training → chọn pipeline → Start Training**.

- `Gated Fusion`: ảnh + text.
- `Gated Fusion + Audio`: ảnh + text + âm thanh (chỉ Ultra-Light).
- `Image Only`, `Text Only`, `Average Fusion`: baseline.

Không trigger DAG `training_advanced_fusion` trực tiếp bằng nút ▶ trong Airflow: DAG cần một yêu cầu huấn luyện trong Kafka do API tạo ra.

Mô hình vừa train xong tự trở thành mô hình active. Cột Accuracy trên trang Training là **val accuracy tốt nhất**; kết quả test nằm ở bảng `TEST RESULTS` cuối log train (trong bảng này cột "Train" là val tốt nhất, cột "Val" là test).

## Script hữu ích (chạy trong container Airflow)

```bash
# Đánh giá lại một mô hình trên val/test
docker compose exec airflow python /opt/airflow/scripts/evaluate_model_test.py --model-id <id> --split test

# Phân tích lỗi (HTML có lưới frame + transcript cho từng mẫu sai)
docker compose exec airflow python /opt/airflow/scripts/analyze_errors.py --gated <id> --image <id> --text <id> --split val

# Thí nghiệm nhiều seed / k-fold trên embedding đã cache (không ghi vào model_registry)
docker compose exec airflow python /opt/airflow/scripts/experiment_fusion_variants.py --variants baseline,mm:img+txt+aud --seeds 0,1,2,3,4
docker compose exec airflow python /opt/airflow/scripts/experiment_kfold.py --folds 5 --seeds 0,1,2

# Tính embedding âm thanh cho toàn bộ video (idempotent, bỏ qua video đã có)
docker compose exec airflow python /opt/airflow/scripts/extract_audio_embeddings.py
```

Kết quả được ghi vào `data/reports/`.

## Cấu trúc chính

```text
backend/       API, Airflow DAG, pipeline, mô hình và script
frontend/      Giao diện React + Vite
config/        Cấu hình hệ thống và mô hình (config.yaml)
docker/        Dockerfile, dependency và script khởi tạo Citus
data/          Dữ liệu cục bộ, báo cáo thí nghiệm, trọng số CNN14 (không đưa lên Git)
```

## Tác giả

Trong-Hop Do, Tin Thanh Nguyen, Tien Cong Nguyen và Qui Ngoc Nguyen
University of Information Technology — VNU-HCM.
