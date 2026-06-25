# VGuard4Kids

VGuard4Kids là hệ thống đa phương thức phát hiện nội dung video không phù hợp với trẻ em trên TikTok, YouTube Shorts và YouTube. Hệ thống kết hợp hình ảnh từ khung hình và văn bản từ transcript để phân loại video thành bốn nhóm:

- `Safe`
- `Aggressive`
- `Sexual`
- `Superstition`

## Điểm nổi bật

- Hai chế độ vận hành:
  - **Ultra-Light:** EfficientNet-B0 + Multilingual MiniLM, phù hợp máy không GPU.
  - **Balanced:** ResNet50 + PhoBERT, khai thác ngữ nghĩa tiếng Việt tốt hơn.
- Attention Pooling cùng Gated Fusion hoặc Attention Fusion.
- Pipeline hoàn chỉnh cho thu thập dữ liệu, tiền xử lý, huấn luyện và suy luận.
- Kiến trúc microservices gồm React, FastAPI, Airflow, Kafka, Spark, MinIO và PostgreSQL/Citus.
- Ultra-Light đạt **81,9% accuracy** trên tập ViHarm4Kids trong môi trường RAM 16 GB, không GPU.

## Dữ liệu

ViHarm4Kids gồm **6.537 video tiếng Việt**, được thu thập từ TikTok, YouTube Shorts và YouTube. Dữ liệu được chia theo tỷ lệ 70/15/15 cho tập huấn luyện, validation và kiểm thử.

## Khởi chạy

Yêu cầu: Docker và Docker Compose.

Tạo file `.env` và cấu hình các biến PostgreSQL, MinIO, Airflow, Kafka cùng API key cần thiết, sau đó chạy:

```bash
docker compose up -d --build
```

Các dịch vụ chính:

| Dịch vụ | Địa chỉ |
| --- | --- |
| Giao diện | http://localhost:3000 |
| FastAPI | http://localhost:8001 |
| Airflow | http://localhost:8081 |
| MinIO Console | http://localhost:9001 |

Kiểm tra hoặc dừng hệ thống:

```bash
docker compose ps
docker compose down
```

## Cấu trúc chính

```text
backend/       API, Airflow DAG, pipeline và mô hình
frontend/      Giao diện React + Vite
config/        Cấu hình hệ thống và mô hình
docker/        Dockerfile, dependency và script khởi tạo Citus
data/          Dữ liệu cục bộ, không đưa lên Git
report.tex     Báo cáo kỹ thuật của dự án
```

## Tác giả

Trong-Hop Do, Tin Thanh Nguyen, Tien Cong Nguyen và Qui Ngoc Nguyen
University of Information Technology — VNU-HCM.
