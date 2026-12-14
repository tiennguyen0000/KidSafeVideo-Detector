# Các cải tiến so với phiên bản trong báo cáo

Tài liệu này liệt kê những gì đã thay đổi trong VGuard4Kids sau phiên bản mô tả trong báo cáo (`13_BaoCao.pdf`), kèm lý do và kết quả đo được. Mọi số liệu là trên mode **Ultra-Light**, cùng tập test 652 mẫu, trừ khi ghi khác.

Quy ước đánh giá: chọn mô hình/cấu hình theo **val**, chỉ báo cáo **test**. Vì một lần train dao động khoảng ±0,7 điểm giữa các seed, các so sánh quan trọng được chạy **5 seed** hoặc **5-fold cross-validation**.

## Tóm tắt

| # | Thay đổi | Loại | Tác động đo được |
| --- | --- | --- | --- |
| 1 | Làm sạch transcript (lọc câu Whisper bịa ra) | Dữ liệu | Khoảng +0,5 điểm test (81,13 → trung bình 81,6), nằm trong dao động giữa các lần chạy |
| 2 | Bỏ lớp `dim_reducer` cố định | Mô hình | +1,0 điểm test (81,6 → 82,6) |
| 3 | Sửa frame đen ở video ngắn | Dữ liệu | Không đổi accuracy; dữ liệu nhất quán với inference |
| 4 | Thêm nhánh âm thanh (PANNs CNN14) + Gated 3 nhánh | Mô hình | +0,9 acc, +1,1 macro-F1 (5-fold CV, 5/5 fold tốt hơn) |
| 5 | Quy trình đánh giá nhiều seed, k-fold, phân tích lỗi | Phương pháp | Kết luận đáng tin hơn so với một lần chạy |
| 6 | Sửa hạ tầng (Citus, Airflow, tải YouTube) | Hệ thống | Train/inference chạy ổn định |

Kết quả cuối (5 seed, test):

| Cấu hình | Test accuracy | Test macro-F1 |
| --- | --- | --- |
| Báo cáo gốc (Gated, ảnh + text, 1 lần chạy) | 80,83% | 0,8135 |
| Gated (ảnh + text), sau cải tiến 1–3 | 81,81 ± 0,72% | 0,825 ± 0,007 |
| **Gated + âm thanh** | **83,13 ± 0,73%** | **0,837 ± 0,007** |

Mô hình đang chạy production: model 12 (`v_gated_av_20261122_130546`), val 82,67% / test 83,59% (một lần train, nằm trong khoảng 5 seed ở trên).

---

## 1. Làm sạch transcript

**Vấn đề.** Khoảng 41% video thiếu transcript ban đầu. Khi bổ sung bằng Whisper, khoảng 1.968 transcript là câu **bịa** kiểu "Hãy subscribe cho kênh…" mà Whisper sinh ra khi video chỉ có nhạc hoặc im lặng. Nhánh text vì vậy học từ nội dung không có thật.

**Đã làm.** Cập nhật `data/raw/labels.csv` với transcript STT mới, rồi chạy `backend/scripts/refresh_transcripts.py` để cập nhật có chọn lọc: 836 video / 1.208 sample. Chỉ tính lại embedding text của các sample đó, không ingest lại toàn bộ.

**Kết quả.** Gated test 81,13% (model 1, transcript cũ) → 81,90% và 81,29% (model 2 và 5, transcript mới, cùng cấu hình). Trung bình tăng khoảng 0,5 điểm, nhưng hai lần chạy cùng cấu hình đã lệch nhau 0,6 điểm, nên mức tăng chưa tách được khỏi dao động. Giá trị chính của bước này là loại nhiễu rõ ràng khỏi dữ liệu.

## 2. Bỏ lớp `dim_reducer`

**Vấn đề.** Sau EfficientNet-B0, đặc trưng ảnh đi qua `Linear(1280→1280)` có trọng số **ngẫu nhiên và bị đóng băng**, rồi tới LayerNorm và ReLU, trước khi lưu cache.
- Lớp này không giảm chiều, dù tên gọi là vậy.
- Nó không bao giờ được train.
- ReLU sau LayerNorm đưa **49,9% giá trị về 0**. Phần thông tin này mất trước khi tới phần mô hình được train.

Việc giảm chiều có học đã được lớp `img_proj` (1280→256) trong Gated Fusion đảm nhận, nên `dim_reducer` vừa thừa vừa gây hại.

**Đã làm.** Thêm cờ `models.ultra_light.use_dim_reducer: false` trong `config/config.yaml`. Code vẫn giữ lớp này dưới dạng tùy chọn, để tái hiện được các model cũ (1–5). Embedding ảnh được tính lại một lần.

**Kết quả.** Gated test 81,6% → 82,6% (trung bình model 6 và 7), F1 0,824 → 0,835.

## 3. Sửa frame đen ở video ngắn

**Vấn đề.** Frame được lấy ở 1 fps, nên video ngắn hơn 16 giây có ít hơn 16 frame thật, và phần còn lại bị chèn frame đen. 1.466 sample (17,4%) bị ảnh hưởng, nhiều nhất là lớp Sexual với 802 sample. 411 cặp augment của lớp Sexual giống hệt nhau. Khi inference video mới, cách lấy frame cũng khác lúc train.

**Đã làm.**
- `backend/common/data/frame_sampling.py` (mới): với video ngắn, lấy toàn bộ frame gốc rồi chọn ngẫu nhiên 1 frame mỗi đoạn, luôn đủ 16 frame thật.
- `preprocessing_dag.py` dùng logic này cho video mới.
- `backend/scripts/refresh_short_frames.py` sửa 1.466 sample cũ. **Frame và embedding cũ được sao lưu** ở `backup/padded_frames_v1/` trên MinIO trước khi ghi đè, kèm manifest trong `data/reports/refresh_short_frames_*.json`.

**Kết quả.** Accuracy gần như không đổi (model 10: test 82,67%, val 82,98%). Đây là bước làm sạch để dữ liệu train khớp với dữ liệu inference, không phải bước tăng điểm.

## 4. Thêm nhánh âm thanh

**Vấn đề.** Transcript chỉ giữ lời nói. Tiếng hét, tiếng đánh nhau, tiếng súng nổ, nhạc rùng rợn hay nhạc gợi cảm đều bị mất. Phân tích lỗi cho thấy:
- Fusion ảnh + text đã bão hòa: các thử nghiệm regularization, pooling theo thời gian, tanh, text dẫn hướng frame đều không tăng.
- Encoder đóng băng là giới hạn chính, nên cần **thêm thông tin đầu vào** chứ không phải chỉnh tiếp phần fusion.

Ý tưởng tham khảo từ Ahmed et al. (2024), *Enhanced Multimodal Content Moderation of Children's Videos using Audiovisual Fusion* (arXiv:2405.06128).

**Đã làm.**
- `backend/common/data/audio_embedding.py` (mới): tách âm thanh bằng ffmpeg (mono, 32 kHz), cắt **16 đoạn phủ toàn bộ video** (tối đa 60 giây, video dài hơn thì rải đều các đoạn), rồi chạy **PANNs CNN14 đóng băng** để ra embedding `[16, 2048]`. Embedding được cache **theo video**, vì các sample augment của cùng một video dùng chung âm thanh, tại `embeddings_audio/cnn14/` trên MinIO. Video không có tiếng dùng vector 0 và cờ `has_audio=False`.
- `MultiModalGatedFusionClassifier` trong `advanced_fusion.py`: GMU mở rộng cho 3 nhánh, mỗi nhánh một lớp chiếu riêng, gate dùng softmax trên 3 modality nên tổng trọng số bằng 1.
- Pipeline train, inference (Spark), preprocessing (task mới `extract_audio_embeddings`), API (`use_audio`) và UI (lựa chọn "Gated Fusion + Audio", cột Audio trong Gate Weights) đều đã hỗ trợ âm thanh.
- Model mới vẫn có `model_type = fusion_gated`. `training_config.modalities = ['img', 'txt', 'aud']` cho biết model dùng nhánh nào. Model cũ không có khóa này được hiểu là ảnh + text, nên vẫn load và chạy bình thường.

**Kết quả.**

5-fold cross-validation trên train + val, chia theo video, mỗi fold 3 seed:

| | CV val acc | CV val F1 | Test acc | Test F1 |
| --- | --- | --- | --- | --- |
| Ảnh + text | 82,46 ± 0,63 | 82,87 ± 0,56 | 81,71 ± 0,21 | 82,35 ± 0,18 |
| Ảnh + text + âm thanh | 83,36 ± 0,64 | 83,97 ± 0,63 | 82,49 ± 0,67 | 83,06 ± 0,60 |
| **Chênh lệch (ghép cặp)** | **+0,90 ± 0,33** | **+1,09 ± 0,37** | +0,78 ± 0,68 | +0,71 ± 0,62 |

Âm thanh tốt hơn ở **5/5 fold** trên cả accuracy và F1.

Ablation (5 seed, tập chia cố định, val accuracy):

| Cấu hình | Val acc | Test acc |
| --- | --- | --- |
| Ảnh + text + âm thanh | 83,22 ± 0,75 | 83,13 ± 0,73 |
| Ảnh + text | 83,07 ± 0,48 | 81,20 ± 0,75 |
| Text + âm thanh | 81,07 ± 0,39 | 78,37 ± 0,57 |
| Ảnh + âm thanh | 76,99 ± 0,34 | 77,11 ± 0,95 |
| Chỉ âm thanh | 63,99 ± 0,79 | 60,40 ± 1,75 |

Nhận xét:
- Âm thanh **không thay được transcript**: ảnh + âm thanh thấp hơn ảnh + text khoảng 6 điểm. Nghĩa của lời nói vẫn cần đến bước STT.
- Âm thanh bổ sung cho text khá rõ: text + âm thanh đạt 81,1, so với Text Only khoảng 77,5.
- Gate chia trọng số khoảng **ảnh 41–44%, text 33–34%, âm thanh 23–24%**.
- Theo lớp, F1 test của model 12 so với model 10: Superstition 0,836 → 0,868 và Sexual 0,866 → 0,876 tăng rõ nhất. Aggressive gần như không đổi (0,787 → 0,781).
- Thống kê nhãn AudioSet theo lớp:
  - Superstition có nhạc rùng rợn cao gấp khoảng 3 lần Safe, và có tụng niệm.
  - Aggressive có tiếng súng cao gấp khoảng 4 lần, la hét gấp khoảng 2,7 lần.
  - Sexual có nhạc điện tử và nhạc nhảy cao gấp khoảng 3 lần, và ít lời nói nhất.

Chi phí: tính embedding âm thanh cho 6.537 video mất khoảng 2 giờ trên CPU (khoảng 1,1 giây/video), chỉ tính một lần.

## 5. Quy trình đánh giá

**Vấn đề.**
- Tập val chỉ có 652 mẫu, nên sai số chuẩn khoảng ±1,5 điểm.
- Code train không cố định seed: cùng một cấu hình, hai lần train lệch nhau khoảng 1 điểm.
- So sánh hai lần chạy đơn lẻ có thể dẫn tới kết luận sai. Ví dụ, ensemble chọn trọng số theo val đạt val 84,5% nhưng test chỉ 81,6%, thấp hơn Gated đơn.

**Đã làm.**
- `backend/scripts/experiment_fusion_variants.py`: train nhiều seed trực tiếp từ cache, không ghi vào `model_registry`, báo cáo trung bình ± độ lệch chuẩn.
- `backend/scripts/experiment_kfold.py`: k-fold phân tầng theo lớp và chia theo video, nên các sample augment không bị rò rỉ giữa train và val. So sánh ghép cặp trên cùng fold và seed.
- `backend/scripts/analyze_errors.py`: phân tích lỗi. Xuất file HTML với lưới 16 frame, transcript và dự đoán của Gated / Image / Text cho từng mẫu sai. Phân loại lỗi thành "cả 3 model sai", "fusion bỏ lỡ nhánh đúng", v.v.
- `backend/scripts/evaluate_model_test.py`: đánh giá lại một model đã lưu trên val hoặc test.

**Các hướng đã thử nhưng không cải thiện** (giữ lại để tham khảo trong báo cáo):

| Thử nghiệm | Kết quả (5 seed) |
| --- | --- |
| Nhóm A: padding mask, modality dropout, aux loss, mixup, logit bias, chọn theo F1 | Không tăng (model 3, 4) |
| GMU dùng tanh thay ReLU | Val 82,42 ± 0,77, ngang baseline |
| Lớp Transformer theo thời gian trên 16 frame | Val 80,06 ± 0,87, **kém hơn** 2,7 điểm |
| Pooling ảnh với query từ text | Val 82,49 ± 0,60, ngang baseline |
| Ensemble 5 seed | +0,1 điểm, không đáng |
| Ensemble Gated + Image + Text | Overfit vào val (test 81,6% < 82,7%) |

## 6. Sửa hạ tầng

| Vấn đề | Cách sửa |
| --- | --- |
| Cổng 5432 trên máy đã bị PostgreSQL trong WSL chiếm | Citus coordinator dùng cổng host **5433** |
| Airflow bị kill giữa chừng khi train lâu (gunicorn timeout, mất heartbeat của scheduler) | Scheduler chạy bằng `exec` làm tiến trình chính, webserver chạy trong vòng lặp tự khởi động lại, 1 worker, timeout 600 giây, `SPARK_MASTER=local[2]`, tăng ngưỡng health/zombie |
| YouTube: phần lớn video báo "Requested format is not available" | yt-dlp từ cuối 2025 cần một JavaScript runtime. Image Airflow cài **Deno** và dùng `yt-dlp[default]` (kèm `yt-dlp-ejs`). Xem [yt-dlp EJS](https://github.com/yt-dlp/yt-dlp/wiki/EJS) |
| Repo apt `bullseye-pgdg` của image gốc Airflow trả về 404 khi build | Không sửa lớp apt. Deno được giải nén bằng Python |
| Tìm kiếm YouTube lỗi "default credentials were not found" | Đặt `YOUTUBE_API_KEY` trong `.env` rồi **tạo lại** container (`docker compose up -d airflow`) |

**Vấn đề đã biết.** Có lúc 6.537 video của dataset mang trạng thái `pending` dù đã có sample. Khi đó DAG preprocessing lên kế hoạch xử lý lại toàn bộ, có thể tạo sample trùng. Lần gặp gần nhất, run đã được dừng trước bước tạo sample và trạng thái đã được sửa về `preprocessed`. Nguyên nhân gốc chưa xác định. Nếu log preprocessing ghi `Sample plan: <hàng nghìn> training`, hãy dừng run ngay.

## Các điểm trong báo cáo cần cập nhật cho khớp với code

- Báo cáo ghi dùng Ray, code dùng **Spark**.
- Báo cáo ghi CUDA, image chỉ chạy **CPU**.
- Average Fusion: code lấy trung bình **đặc trưng**, không phải trung bình xác suất.
- Hàm mất mát: **focal loss** (γ = 2) kèm label smoothing 0,1, không phải cross-entropy thuần.
- Gate là **vector** (mỗi chiều một trọng số), không phải một số.
- Các topic Kafka preprocessing/status chưa có consumer.
- Tỷ lệ chia dữ liệu là **80/10/10**, không phải 70/15/15.
- Attention Fusion không còn trong code.
- Bảng kết quả trong báo cáo dùng dữ liệu và đặc trưng cũ. Cần thay bằng các bảng ở trên.
