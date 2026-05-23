# Phân mảnh cơ sở dữ liệu phân tán trong KidSafeVideo Detector

## 1. Ý chính trước

Nếu nói thật ngắn gọn, thiết kế CSDL phân tán của hệ thống này có thể hiểu như sau:

- **Phân mảnh dọc**: tách dữ liệu video thành 2 phần
  - phần nhẹ: `videos_meta`
  - phần nặng: `videos_content`
- **Phân mảnh ngang**: chia dữ liệu theo khóa để đưa lên nhiều node
  - nhóm dữ liệu video chia theo `video_id`
  - nhóm dữ liệu đánh giá model chia theo `model_id`
- **Co-location**: những bảng có cùng khóa được đặt gần nhau để join nhanh hơn
- **Reference table**: một số bảng nhỏ được sao chép sang mọi worker

Nói dễ hiểu hơn:

- dữ liệu của **cùng một video** sẽ được gom về cùng một khu
- dữ liệu của **cùng một model** sẽ được gom về cùng một khu khác
- phần nội dung nặng như transcript sẽ bị tách khỏi phần metadata nhẹ

---

## 2. Hình dung bằng một ví dụ

Giả sử có video:

- `video_id = vid_001`

Video này có:

- tên file
- nhãn
- trạng thái preprocessing
- transcript dài
- đường dẫn object storage
- các sample dùng để train/inference
- kết quả prediction

Thay vì nhét tất cả vào một bảng lớn, hệ thống chia như sau:

```text
vid_001
│
├─ videos_meta
│  ├─ filename
│  ├─ label
│  └─ status_preprocess
│
├─ videos_content
│  ├─ title
│  ├─ transcript
│  └─ storage_path
│
├─ training_samples_v2
│  ├─ sample_1
│  ├─ sample_2
│  └─ sample_3
│
└─ predictions
   └─ kết quả suy luận của vid_001
```

Ý tưởng ở đây là:

- phần nào hay truy vấn thì để nhẹ
- phần nào nặng thì tách riêng
- mọi thứ liên quan đến `vid_001` nên nằm gần nhau

Đó chính là chỗ kết hợp giữa **phân mảnh dọc** và **phân mảnh ngang**.

---

## 3. Phân mảnh dọc là gì trong hệ thống này?

### 3.1. Hiểu đơn giản

Phân mảnh dọc là chia dữ liệu theo **cột**.

Tức là:

- không chia theo dòng trước
- mà chia một bảng lớn thành nhiều bảng nhỏ hơn, mỗi bảng giữ một nhóm thuộc tính

### 3.2. Hệ thống đang làm điều đó ở đâu?

Rõ nhất là ở dữ liệu video:

#### Bảng `videos_meta`

Chứa phần nhẹ, hay dùng:

- `video_id`
- `filename`
- `label`
- `status_preprocess`
- `created_at`
- `updated_at`

Đây là phần mà hệ thống phải đọc thường xuyên để:

- kiểm tra video đã có chưa
- xem đang ở trạng thái nào
- lấy nhãn
- join với sample

#### Bảng `videos_content`

Chứa phần nặng, ít cần hơn trong mọi truy vấn:

- `video_id`
- `title`
- `transcript`
- `storage_path`
- `created_at`
- `updated_at`

### 3.3. Vì sao phải tách như vậy?

Vì `transcript` là dữ liệu lớn.  
Nếu để transcript nằm chung với metadata thì ngay cả lúc chỉ muốn:

- xem danh sách video
- đổi trạng thái preprocessing
- tìm sample để train

hệ thống vẫn có thể phải kéo theo phần dữ liệu nặng không cần thiết.

### 3.4. Sơ đồ dễ nhìn

```text
Trước khi tách

videos
├─ video_id
├─ filename
├─ label
├─ status_preprocess
├─ title
├─ transcript
└─ storage_path


Sau khi tách dọc

videos_meta                  videos_content
├─ video_id                  ├─ video_id
├─ filename                  ├─ title
├─ label                     ├─ transcript
└─ status_preprocess         └─ storage_path
```

### 3.5. Ý nghĩa

Phân mảnh dọc giúp:

- truy vấn thường ngày nhẹ hơn
- giảm I/O
- giảm dữ liệu phải đọc trên mỗi shard
- tăng tốc các thao tác metadata

---

## 4. Phân mảnh ngang là gì trong hệ thống này?

### 4.1. Hiểu đơn giản

Phân mảnh ngang là chia dữ liệu theo **dòng**.

Ví dụ:

- video A đi node 1
- video B đi node 2
- video C đi node 3

Tức là:

- cùng một cấu trúc bảng
- nhưng các dòng được chia sang nhiều máy khác nhau

### 4.2. Hệ thống chia theo khóa nào?

Hệ thống có 2 cụm chính:

- cụm dữ liệu video: chia theo `video_id`
- cụm dữ liệu model: chia theo `model_id`

### 4.3. Lưu ý kỹ thuật quan trọng

Trong comment SQL có nhắc đến `LIST` và `RANGE`, nhưng phần triển khai hiện tại đang dùng thực tế chủ yếu là:

- **hash-based horizontal fragmentation**

Nghĩa là:

- hệ thống băm `video_id` hoặc `model_id`
- rồi phân phối dữ liệu tương ứng lên các worker

---

## 5. Nhóm phân mảnh ngang theo `video_id`

Đây là nhóm bảng gắn với vòng đời của một video:

- `videos_meta`
- `videos_content`
- `video_preprocess`
- `training_samples`
- `training_samples_v2`
- `predictions`

### 5.1. Cách hiểu trực quan

Hãy tưởng tượng hệ thống có 4 worker:

```text
Worker 1   Worker 2   Worker 3   Worker 4
```

Khi một `video_id` được băm, ví dụ `vid_001` rơi vào Worker 2, thì các dữ liệu đi theo video đó cũng được đưa về cùng khu vực:

```text
Worker 2
├─ videos_meta(vid_001)
├─ videos_content(vid_001)
├─ video_preprocess(vid_001)
├─ training_samples_v2(vid_001, ...)
└─ predictions(vid_001, ...)
```

### 5.2. Ý nghĩa

Thiết kế này giúp:

- thông tin của cùng một video nằm gần nhau
- join local dễ hơn
- giảm join chéo node
- thuận lợi cho pipeline ingest -> preprocess -> sample -> predict

### 5.3. Bảng quan trọng nhất trong nhóm này

`training_samples_v2` là bảng rất quan trọng vì:

- một video có thể sinh nhiều sample
- sample cần đi cùng metadata video
- worker train/inference có thể lấy sample và metadata theo local join

---

## 6. Nhóm phân mảnh ngang theo `model_id`

Đây là nhóm bảng phục vụ đánh giá model:

- `training_metrics`
- `sample_predictions`
- `gate_weights`

### 6.1. Cách hiểu trực quan

Nếu `model_id = 12` rơi vào Worker 3, thì dữ liệu liên quan model đó sẽ được gom về gần nhau:

```text
Worker 3
├─ training_metrics(model_12)
├─ sample_predictions(model_12, ...)
└─ gate_weights(model_12)
```

### 6.2. Ý nghĩa

Thiết kế này giúp:

- xem metric train/val/test của một model nhanh hơn
- làm error analysis theo model dễ hơn
- giữ các dữ liệu đánh giá của cùng model trong cùng vùng dữ liệu

---

## 7. Co-location là gì và vì sao quan trọng?

Co-location không phải là một kiểu phân mảnh riêng, mà là cách **đặt các bảng liên quan lên cùng khu shard**.

Hiểu đơn giản:

- nếu hai bảng cùng chia theo `video_id`
- và cùng được co-locate
- thì dòng của `vid_001` ở bảng này sẽ nằm gần dòng `vid_001` ở bảng kia

### 7.1. Minh họa

```text
Không co-location

videos_meta(vid_001)        ở Worker 1
training_samples_v2(vid_001) ở Worker 4

=> muốn join phải đi qua mạng


Có co-location

videos_meta(vid_001)         ở Worker 2
training_samples_v2(vid_001) ở Worker 2

=> join local, nhanh hơn
```

### 7.2. Hệ thống đang co-locate theo 2 cụm

#### Cụm theo `video_id`

- `videos_meta`
- `videos_content`
- `video_preprocess`
- `training_samples`
- `training_samples_v2`
- `predictions`

#### Cụm theo `model_id`

- `training_metrics`
- `sample_predictions`
- `gate_weights`

---

## 8. Reference table là gì?

Ngoài phân mảnh dọc và ngang, hệ thống còn có các bảng nhỏ được **sao chép toàn bộ** sang mọi worker.

Trong dự án này:

- `fusion_config`
- `model_registry`
- `search_results`

### 8.1. Tại sao không shard các bảng này?

Vì các bảng này:

- nhỏ
- hay đọc
- ít ghi

Nên cách hợp lý hơn là sao chép sang mọi node để:

- đọc local
- giảm truy vấn quay về coordinator
- tiện join với dữ liệu đang xử lý trên worker

### 8.2. Hình dung đơn giản

```text
Worker 1   Worker 2   Worker 3   Worker 4
   │          │          │          │
   ├─ fusion_config
   ├─ fusion_config
   ├─ fusion_config
   └─ fusion_config
```

Tức là bảng này không bị chia nhỏ, mà được copy nguyên bản đến các worker.

---

## 9. Nhìn toàn bộ bằng một sơ đồ

```text
                         CSDL phân tán Citus
                                 │
        ┌────────────────────────┼────────────────────────┐
        │                        │                        │
        │                        │                        │
   Phân mảnh dọc            Phân mảnh ngang          Reference table
        │                        │                        │
        │                        │                        │
 videos_meta +               Theo video_id            fusion_config
 videos_content              Theo model_id            model_registry
                                                      search_results
```

Chi tiết hơn:

```text
1. Tách dọc
   videos_meta        : phần nhẹ
   videos_content     : phần nặng

2. Chia ngang theo video_id
   videos_meta
   videos_content
   video_preprocess
   training_samples
   training_samples_v2
   predictions

3. Chia ngang theo model_id
   training_metrics
   sample_predictions
   gate_weights
```

---

## 10. Cách nói ngắn gọn để thuyết trình

Bạn có thể nói như sau:

> Trong hệ thống này, cơ sở dữ liệu phân tán được tổ chức theo hai hướng chính.  
> Thứ nhất là phân mảnh dọc: dữ liệu video được tách thành phần metadata nhẹ trong `videos_meta` và phần nội dung nặng trong `videos_content`.  
> Thứ hai là phân mảnh ngang: các bảng liên quan đến video được chia theo `video_id`, còn các bảng liên quan đến đánh giá model được chia theo `model_id`.  
> Ngoài ra, các bảng có cùng khóa được co-locate để join local nhanh hơn, còn các bảng nhỏ như `fusion_config` và `model_registry` được sao chép sang mọi worker dưới dạng reference table.

---

## 11. Kết luận

Điểm cốt lõi không phải là nhớ hết tên bảng, mà là nhớ mối liên hệ này:

```text
Video
=> tách cột nhẹ / nặng
=> gom dữ liệu cùng video về cùng shard

Model
=> gom metric và phân tích của cùng model về cùng shard

Bảng nhỏ
=> sao chép sang mọi worker
```

Nếu cần chốt một câu:

> Hệ thống dùng phân mảnh dọc để làm dữ liệu gọn hơn, dùng phân mảnh ngang để chia tải lên nhiều node, và dùng co-location để giữ các dữ liệu liên quan nằm gần nhau.
