# Thuật Toán Và Mô Hình Sử Dụng

## 1. Bài toán mà dự án đang giải

Hệ thống hiện tại là một bài toán **phân loại video đa phương thức**.

- Đầu vào chính:
  - **hình ảnh** từ video
  - **văn bản** lấy từ transcript
- Đầu ra chính:
  - dự đoán nhãn video thuộc một trong 4 lớp:
    - `Safe`
    - `Aggressive`
    - `Sexual`
    - `Superstition`

Nói ngắn gọn, đây là mô hình **multimodal video classification**, trong đó mỗi video được biểu diễn bằng cả **frame** lẫn **text** rồi mới hợp nhất để phân loại.

## 2. Dữ liệu mà mô hình thật sự dùng

Theo triển khai hiện tại trong code, mỗi `sample` sau preprocessing sẽ được chuẩn hóa về dạng:

- **16 frame**
- **5 text chunks**

### 2.1. Nhánh ảnh

- Hệ thống chọn tối đa **16 frame** cho mỗi sample.
- Các frame này được đưa qua bộ mã hóa ảnh để tạo embedding chuỗi:
  - đầu vào logic: `16 frames`
  - đầu ra logic: `16 vector ảnh`

### 2.2. Nhánh văn bản

- Transcript được chia thành các đoạn, mặc định khoảng **50 từ / chunk**.
- Hệ thống chọn **5 chunk liên tiếp**.
- Nếu video có `title`, code hiện tại ưu tiên:
  - dùng `title` làm chunk đầu
  - rồi lấy thêm `4` chunk transcript

Vì vậy, đầu vào text của mô hình không phải là toàn bộ transcript, mà là **một cửa sổ văn bản ngắn nhưng giàu tín hiệu hơn**.

## 3. Kiến trúc thuật toán tổng thể

## 3.1. Luồng offline cho training

Training hiện tại đi theo hướng **batch / offline**:

1. Video được ingest vào hệ thống.
2. Preprocessing tạo `samples`.
3. Mỗi sample sinh:
   - frame đã chọn
   - transcript chunks đã chọn
4. Encoder ảnh và encoder văn bản tạo embedding.
5. Embedding được lưu trước để giảm tải khi train.
6. Mô hình train phần:
   - attention pooling
   - fusion
   - classifier

Ý tưởng quan trọng là:

- **encoder nền được giữ frozen**
- chỉ train phần **pooling + fusion + head**

Cách này giúp hệ thống:

- nhẹ hơn
- phù hợp máy tài nguyên vừa phải
- dễ triển khai trong DAG / batch pipeline

## 3.2. Luồng online bất đồng bộ cho inference

Inference hiện tại không phải streaming thời gian thực thuần túy, mà là:

- nhận video
- đưa qua ingest / preprocessing
- sinh sample inference
- chạy mô hình
- trả kết quả khi hoàn tất

Về bản chất, đây là **async online inference** hoặc **near-online inference**, không phải live stream inference theo từng frame thời gian thực.

## 4. Các mô hình đang dùng trong dự án

## 4.1. Chế độ `ultra_light`

Đây là chế độ tối ưu cho máy vừa phải, ưu tiên nhẹ và thực dụng.

### Nhánh ảnh

- Backbone: **EfficientNet-B0**
- Embedding gốc: `1280`
- Sau đó giảm chiều để ổn định pipeline

### Nhánh text

- Backbone: **SentenceTransformer / MiniLM đa ngôn ngữ**
- Cấu hình hiện tại trỏ tới:
  - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Kích thước embedding text: `384`

### Ý nghĩa

Chế độ này phù hợp khi:

- muốn train nhanh hơn
- ít RAM / ít GPU
- chấp nhận độ mạnh vừa phải để đổi lấy tính triển khai

## 4.2. Chế độ `balanced`

Đây là chế độ nặng hơn, ưu tiên biểu diễn tốt hơn.

### Nhánh ảnh

- Backbone: **ResNet50**
- Embedding ảnh: `2048`

### Nhánh text

- Trong code triển khai thực tế, nhánh này đang dùng:
  - **PhoBERT base** (`vinai/phobert-base`)
- Embedding text: `768`

### Ý nghĩa

Chế độ này phù hợp khi:

- chấp nhận mô hình nặng hơn
- cần biểu diễn text/ảnh mạnh hơn
- muốn tăng năng lực fusion

## 5. Khối học chính của hệ thống

Phần quan trọng nhất của dự án không nằm ở backbone, mà nằm ở **cách gom chuỗi frame / chuỗi text và hợp nhất hai nhánh**.

## 5.1. Attention Pooling

Vì mỗi sample có:

- chuỗi `16` frame embeddings
- chuỗi `5` text embeddings

nên hệ thống không gộp bằng trung bình đơn giản ngay từ đầu. Thay vào đó, nó dùng **attention pooling** để học:

- frame nào quan trọng hơn
- chunk text nào quan trọng hơn

Ý nghĩa:

- nếu chỉ một vài frame chứa tín hiệu độc hại, attention có thể đẩy trọng số vào các frame đó
- nếu chỉ một đoạn transcript ngắn mang tín hiệu nhạy cảm, attention có thể tập trung vào đoạn đó

## 5.2. Gated Fusion

Sau khi có:

- một vector ảnh đã pool
- một vector text đã pool

hệ thống dùng **Gated Multimodal Fusion** để học trọng số động giữa hai nhánh.

Ý tưởng:

- nếu ảnh đáng tin hơn, gate nghiêng về ảnh
- nếu text đáng tin hơn, gate nghiêng về text
- nếu cả hai cùng hữu ích, gate giữ cân bằng

Đây là lý do trong hệ thống có thêm phần phân tích `gate_weights`: nó cho biết mô hình đang thiên về **image** hay **text** ở từng lớp.

## 5.3. Classifier head

Sau fusion, hệ thống dùng một head MLP nhỏ để dự đoán trực tiếp 4 lớp:

- `Safe`
- `Aggressive`
- `Sexual`
- `Superstition`

## 6. Các kỹ thuật huấn luyện đang dùng

Ngoài backbone và fusion, pipeline train còn dùng một số kỹ thuật giúp ổn định học:

- **precompute embeddings**
  - giảm chi phí train lặp lại
- **AdamW**
  - tối ưu ổn định hơn cho head nhỏ
- **CosineAnnealingWarmRestarts**
  - điều chỉnh learning rate theo chu kỳ
- **label smoothing**
  - giảm overfit và giảm tự tin quá mức
- **early stopping**
  - dừng sớm khi validation không còn cải thiện
- **mixup ở embedding-level**
  - hiện bật cho mode `balanced`

## 7. Ghi chú quan trọng về implementation hiện tại

Phần này rất đáng nói khi viết báo cáo, vì nó phản ánh đúng trạng thái code hiện nay.

### 7.1. Mô hình đang chạy thật

Trong lõi train / inference hiện tại, kiến trúc chạy thật đang xoay quanh:

- **Frozen encoders**
- **AttentionPooling**
- **GatedFusionClassifier**

Tức là nếu nói ngắn gọn, kiến trúc trung tâm hiện tại là:

> `Image/Text Encoder -> Attention Pooling -> Gated Fusion -> Classifier`

### 7.2. Về nhánh `attention fusion`

Trong DAG có nhánh tên kiểu:

- `train_gated_fusion`
- `train_attention_fusion`

Tuy nhiên, trong lõi `train_with_advanced_fusion.py`, mô hình train thực tế hiện vẫn tập trung vào `GatedFusionClassifier`.

Vì vậy, cách mô tả **an toàn và đúng với implementation hiện tại** là:

- hệ thống **đã hỗ trợ orchestration theo nhiều nhánh fusion**
- nhưng **kiến trúc lõi đang dùng thật chủ yếu là attention pooling + gated fusion**

## 8. Vì sao thiết kế này hợp lý cho đồ án

Với một đồ án hệ thống phân tán + AI, cách chọn mô hình như hiện tại là hợp lý vì:

- không cố fine-tune toàn bộ backbone rất nặng
- tách preprocessing và training rõ ràng
- dễ đưa vào batch pipeline
- có khả năng giải thích tương đối:
  - attention trên frame/chunk
  - gate giữa text và image
- dễ mở rộng:
  - đổi encoder
  - đổi fusion head
  - thêm audio/OCR sau này

Nói cách khác, đây là một thiết kế **thực dụng, đủ hiện đại, và triển khai được thật**, thay vì chỉ đẹp trên lý thuyết.

## 9. Các bài báo gần đây có ý tưởng tương đồng

Các bài dưới đây không phải bài nào cũng trùng hoàn toàn bài toán của dự án, nhưng đều có **điểm tương đồng rõ ràng**:

- cùng làm **video classification / video moderation**
- hoặc cùng dùng **multimodal fusion**
- hoặc cùng khai thác **frame + transcript / text / audio**
- hoặc cùng hướng tới **harmful / fake / hateful short-video detection**

| Bài báo | Venue / Năm | Điểm giống với dự án | Điểm khác chính | Link |
|---|---|---|---|---|
| **HateMM: A Multi-Modal Dataset for Hate Video Classification** | ICWSM 2023 | Cùng là **phân loại video độc hại** bằng nhiều modality; chỉ ra multimodal tốt hơn unimodal | Bài này thiên về **hate / non-hate**, dùng video + audio + hình ảnh; dự án của bạn phân lớp theo an toàn/nội dung độc hại cụ thể hơn | [ICWSM 2023](https://ojs.aaai.org/index.php/ICWSM/article/view/22209) |
| **FakeSV: A Multimodal Benchmark with Rich Social Context for Fake News Detection on Short Video Platforms** | AAAI 2023 | Cùng là **short-video classification** và dùng **cross-modal correlation** | Bài này thiên về **fake news detection**, có thêm social context như comments / publisher profile | [AAAI 2023](https://ojs.aaai.org/index.php/AAAI/article/view/26689) |
| **Interpretable Short Video Rumor Detection Based on Modality Tampering** | LREC-COLING 2024 | Cùng làm **phân loại short video** bằng nhiều modality; nhấn mạnh lý do phải nhìn vào quan hệ giữa các modality | Bài này đi mạnh vào **interpretability** và **modality tampering pretraining** | [LREC-COLING 2024 PDF](https://aclanthology.org/2024.lrec-main.804.pdf) |
| **MultiClimate: Multimodal Stance Detection on Climate Change Videos** | NLP4PI 2024 | Rất gần ở chỗ dùng **video + transcript pairs** và chứng minh fusion tốt hơn dùng riêng từng nhánh | Bài toán là **stance detection**, không phải harmful content detection | [NLP4PI 2024](https://aclanthology.org/2024.nlp4pi-1.27/) |
| **Cross-Modal Fusion and Attention Mechanism for Weakly Supervised Video Anomaly Detection** | CVPR Workshops 2024 | Gần ở ý tưởng **attention + cross-modal fusion** cho video có tín hiệu bất thường như violence / nudity | Đây là **anomaly detection / weak supervision**, không phải phân lớp nội dung như hệ của bạn | [CVPRW 2024](https://openaccess.thecvf.com/content/CVPR2024W/MULA/html/Ghadiya_Cross-Modal_Fusion_and_Attention_Mechanism_for_Weakly_Supervised_Video_Anomaly_CVPRW_2024_paper.html) |
| **HVGuard: Utilizing Multimodal Large Language Models for Hateful Video Detection** | EMNLP 2025 | Cùng là **hateful/harmful video detection**, cùng nhấn mạnh tương tác giữa nhiều modality | Bài này đi xa hơn với **MLLM + Chain-of-Thought + Mixture-of-Experts**, nặng hơn nhiều so với kiến trúc đồ án | [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.456/) |
| **Multimodal Hate Detection Using Dual-Stream Graph Neural Networks** | BMVC 2025 | Cùng làm **hateful video classification** và cố gắng nhấn mạnh các phần tử “độc hại thật sự” trong video | Dùng **dual-stream GNN** và modeling dạng graph, phức tạp hơn mô hình fusion head của dự án | [BMVC 2025 PDF](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_408/paper.pdf) |
| **MTikGuard System: A Transformer-Based Multimodal System for Child-Safe Content Moderation on TikTok** | PACLIC 2025 | Đây là bài gần nhất với dự án của bạn: **moderation video cho trẻ em**, dùng **visual + speech-to-text + text**, có cả **Kafka/Spark/Docker/Airflow** trong kiến trúc triển khai | MTikGuard dùng transformer-based multimodal system và mở rộng dataset TikHarm; hệ của bạn hiện thiên về **frozen encoders + attention pooling + gated fusion** | [PACLIC 2025](https://aclanthology.org/2025.paclic-1.62/) |

## 10. Nhóm bài báo nào giống dự án nhất

Nếu phải chọn các bài **gần nhất** với hệ của bạn, mình sẽ xếp như sau:

### Gần nhất về bài toán và tinh thần triển khai

1. **MTikGuard (PACLIC 2025)**
2. **HateMM (ICWSM 2023)**
3. **HVGuard (EMNLP 2025)**

### Gần nhất về cơ chế fusion / multimodal reasoning

1. **Interpretable Short Video Rumor Detection Based on Modality Tampering (LREC-COLING 2024)**
2. **Cross-Modal Fusion and Attention Mechanism for Weakly Supervised Video Anomaly Detection (CVPRW 2024)**
3. **FakeSV (AAAI 2023)**

### Gần nhất về kiểu dữ liệu frame + transcript

1. **MultiClimate (NLP4PI 2024)**

## 11. Kết luận ngắn gọn

Nếu phải mô tả dự án trong một câu ngắn, cách nói đúng và gọn nhất là:

> Đây là một hệ thống **multimodal video classification** dùng **frame embeddings + transcript embeddings**, sau đó áp dụng **attention pooling** và **gated fusion** để phân loại video theo mức độ an toàn / độc hại.

Nếu phải nói theo góc nhìn kỹ thuật triển khai:

> Đây là một kiến trúc **frozen backbone + lightweight trainable fusion head**, phù hợp với đồ án vì cân bằng được giữa chất lượng mô hình, chi phí tính toán, và khả năng tích hợp vào pipeline phân tán.
