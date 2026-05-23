# So sánh chi tiết giữa đồ án hiện tại và đồ án tham khảo

## Ghi chú nguồn

- **Đồ án hiện tại**: hệ thống `KidSafeVideo Detector` trong repo này.
- **Đồ án tham khảo**: [NHOM13_BTL1 (1).txt](/mnt/d/Desktop/Desktop/LAB/KidSafeVideo-Detector/NHOM13_BTL1%20(1).txt).
- File tham khảo bị lỗi encoding nhẹ, nhưng vẫn đọc được các ý chính:
  - bài toán **cửa hàng cầu lông đa chi nhánh**
  - mô hình **3 site CN1/CN2/CN3**
  - có **phân mảnh ngang, phân mảnh dọc, nhân bản**
  - có **database link**
  - có **phân quyền**
  - có **truy vấn phân tán liên site**
  - có **function/procedure/ràng buộc toàn vẹn**
  - có **isolation level / anomaly**
  - có **tối ưu truy vấn và chỉ mục Oracle**

---

## Bảng so sánh tổng thể

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Tên bài toán | Cửa hàng cầu lông đa chi nhánh | Hệ thống phát hiện nội dung video không an toàn cho trẻ em |
| Loại bài toán | Quản trị giao dịch bán hàng phân tán | Pipeline ML + multimedia + CSDL phân tán |
| Trọng tâm học thuật | CSDL phân tán cổ điển theo site | Hệ thống phân tán hiện đại, data/ML workflow |
| Phong cách hệ thống | DB-centric | Service-centric + workflow-centric + DB-centric |
| Mục tiêu chính | Mô hình hóa phân mảnh, cấp quyền, database link, truy vấn liên chi nhánh | Chạy được ingest, preprocess, training, inference, analytics trên stack phân tán |
| Mức độ “sát lý thuyết CSDL phân tán cổ điển” | Rất sát | Trung bình đến khá, nhưng thiên về hệ thống thực thi hơn |
| Mức độ “gần thực tế triển khai hệ thống dữ liệu/ML” | Trung bình | Cao hơn |

---

## 1. Mô hình phân tán nền tảng

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Kiểu phân tán chính | Nhiều **site/chi nhánh** độc lập | Một **distributed database cluster** + nhiều service |
| Số site/node DB nhìn thấy rõ | 3 chi nhánh: CN1, CN2, CN3 | 1 coordinator + 4 worker DB trong Citus |
| Tính chất logical DB | Nhiều DB/site liên kết với nhau | Một DB logic thống nhất, dữ liệu nằm trên nhiều worker |
| Cách truy cập liên node | Qua `DB link` kiểu Oracle | Ứng dụng truy cập coordinator; Citus tự điều phối |
| Mức độ tự trị của từng site | Cao hơn, gần kiểu site độc lập | Thấp hơn, vì worker phụ thuộc coordinator |
| Cách người dùng nhìn hệ thống | Mỗi chi nhánh như một “nút dữ liệu” riêng | Toàn cụm trông như một PostgreSQL duy nhất |
| Kiểu phân tán phù hợp giáo trình truyền thống | Rất phù hợp | Có phù hợp, nhưng là bản hiện đại hơn |

**Nhận xét**  
Đồ án tham khảo gần mô hình “distributed database by sites”. Dự án hiện tại gần mô hình “shared distributed cluster” hơn.

---

## 2. Công nghệ và hệ quản trị

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Hệ quản trị/định hướng | Oracle-style distributed DB | PostgreSQL + Citus |
| Tính năng phân tán cốt lõi | DB link, site allocation, phân quyền theo site | distributed table, reference table, co-location, hash sharding |
| Cách triển khai | Nghiêng về script SQL và mô hình logic | Có Docker stack chạy thật |
| Tính tự động khi truy vấn phân tán | Thấp hơn, phải viết rõ site/link | Cao hơn, Citus xử lý routing nội bộ |
| Phụ thuộc middleware ngoài DB | Không nổi bật | Có Airflow, API, MinIO, Kafka |

---

## 3. Miền dữ liệu và schema

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Thực thể chính | CHINHANH, KHACHHANG, SANPHAM, NHANVIEN, HOADON, CTHD, TONKHO | videos_meta, videos_content, video_preprocess, samples, predictions, model_registry, training_metrics, sample_predictions, gate_weights |
| Bản chất dữ liệu | Chủ yếu giao dịch quan hệ truyền thống | Quan hệ + metadata ML + analytics + object storage references |
| Loại dữ liệu nặng | Không nổi bật, chủ yếu transactional | transcript, frame/chunk metadata, prediction probability, model artifact path |
| Quan hệ nghiệp vụ | Bán hàng đa chi nhánh | Video ingest → preprocessing → training/inference → analytics |
| Độ phức tạp schema | Vừa phải, dễ diễn giải | Cao hơn vì có cả dữ liệu nghiệp vụ và ML |

---

## 4. Phân mảnh dọc, ngang, nhân bản

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Phân mảnh dọc | Có, rõ nhất ở `NHANVIEN_PUBLIC` / `NHANVIEN_PRIVATE` | Có, rõ nhất ở `videos_meta` / `videos_content` |
| Ý nghĩa phân mảnh dọc | Tách thông tin công khai và lương | Tách metadata nhẹ và content nặng |
| Phân mảnh ngang | Có, theo chi nhánh với HOADON, CTHD, TONKHO, NHANVIEN | Có, theo `video_id` và `model_id` |
| Kiểu khóa phân phối | Theo site/chi nhánh (`MACHINHANH`) | Theo nghiệp vụ dữ liệu (`video_id`, `model_id`) |
| Nhân bản | Có, `SANPHAM`, `KHACHHANG` replicated toàn bộ | Có, `fusion_config`, `model_registry`, `search_results` là reference tables |
| Mức độ rõ về “mảnh” trong thuyết trình | Rất trực quan: CN1/CN2/CN3 | Ít trực quan hơn, vì mảnh là shard hash do Citus quản lý |
| Co-location | Không nhấn mạnh bằng thuật ngữ hiện đại | Có, là ý rất quan trọng của hệ hiện tại |

**Nhận xét**  
Đồ án tham khảo dễ trình bày hơn về mặt “mảnh nằm ở đâu”. Dự án hiện tại mạnh hơn về tính kỹ thuật thực thi và hiệu năng join cục bộ.

---

## 5. Phân bố dữ liệu vật lý

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Cách nói về nơi đặt dữ liệu | Rõ theo CN1, CN2, CN3 và bảng nào ở đâu | Theo worker shard trong Citus |
| Tính minh bạch vị trí dữ liệu | Cao | Trung bình |
| Kiểu phân bổ | Thủ công, do người thiết kế xác định | Logic qua `create_distributed_table(...)` |
| Có bảng “share toàn hệ thống” | Có | Có |
| Hỗ trợ scale-out tự động hơn | Thấp | Cao hơn |

---

## 6. Cách viết truy vấn phân tán

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| SQL người viết thấy | SQL có chỉ rõ site/link, ví dụ `CN3.HOADON@CN3_GiamDoc` | SQL PostgreSQL gần như bình thường |
| Người viết có phải biết node từ xa không | Có | Không bắt buộc |
| Query liên mảnh | Viết tường minh | Citus planner/coordinator xử lý phần lớn |
| Kiểu truy vấn phân tán trong bài | Top doanh thu, khách mua nhiều chi nhánh, hàng còn/hết, tăng trưởng chi nhánh | thống kê video, metrics model, gate weights, confusion samples, inference results |
| Mức độ “thấy rõ truy vấn phân tán” | Rất rõ | Ít rõ hơn vì bị trừu tượng hóa |
| Nỗi lo chính khi viết query | DB link, hợp nhất kết quả từ nhiều site | shard key, co-location, tránh non-colocated distributed join |

**Ví dụ khác biệt cốt lõi**

| Dạng | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Truy vấn liên node | `SELECT ... FROM CN2.HOADON@CN2_GiamDoc` | `SELECT ... FROM samples JOIN videos_meta ...` |
| Tối ưu hóa | Giảm số truy vấn remote, rút gọn cây truy vấn | Ưu tiên join cùng shard key, tránh join chéo `video_id` và `model_id` |
| Mối lo lỗi | link/permission/site availability | distributed join không colocated, Citus constraint |

---

## 7. Tính “chuẩn giáo trình” của phần truy vấn phân tán

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Có các truy vấn liên site cụ thể | Có, rất nhiều | Không theo kiểu site-based |
| Có yêu cầu “thực hiện tại CN1/CN2/CN3” | Có | Không |
| Có chứng minh truy vấn toàn cục vs cục bộ | Có | Không tường minh theo văn phong giáo trình |
| Có phần cây truy vấn rút gọn | Có | Không phải trọng tâm |
| Có phần EXPLAIN và rewrite query | Có | Có một phần, nhưng không sâu bằng mẫu |

**Nhận xét**  
Nếu so theo môn “Cơ sở dữ liệu phân tán” kiểu truyền thống, đồ án tham khảo nổi trội hơn ở phần truy vấn phân tán lý thuyết.

---

## 8. Phân quyền và bảo mật

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Phân quyền trong DB | Rất rõ: GiamDoc, QuanLy1, NhanVien1... | Không phải trọng tâm ở mức SQL GRANT theo vai trò nghiệp vụ |
| Phân quyền theo site/chi nhánh | Có | Không |
| Phân quyền chi tiết theo bảng | Có | Chưa phải điểm nhấn |
| Mức độ phù hợp bài tập quản trị CSDL | Rất cao | Thấp hơn |
| Bảo mật hệ thống tổng thể | Chủ yếu ở lớp DB | Chủ yếu ở lớp service/config/container, nhưng chưa nhấn mạnh role SQL |

---

## 9. Function, procedure, ràng buộc toàn vẹn

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Function/procedure SQL | Có, trình bày rõ | Có logic ứng dụng, nhưng không nhấn mạnh stored procedure kiểu bài tập |
| Đồng bộ dữ liệu liên site | Có procedure kiểu `DongBoKhachHang` | Không đồng bộ kiểu DB-link; thay vào đó là workflow ở tầng ứng dụng |
| Ràng buộc toàn vẹn phân tán | Có phần riêng | Có FK/index/unique, nhưng chưa diễn giải riêng thành “distributed integrity constraints” |
| Trọng tâm xử lý nghiệp vụ | Bên trong DB | Chủ yếu ở API/DAG/pipeline |

---

## 10. Giao dịch và mức cô lập

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Có phần riêng về isolation level | Có | Gần như không |
| Có minh họa lost update | Có | Không viết thành bài mục riêng |
| Có phantom read / dirty read / unrepeatable read / deadlock | Có | Không trình bày riêng |
| Có giải pháp transaction-level | Có, theo Oracle session | Không phải phần trung tâm |
| Độ mạnh về lý thuyết giao dịch phân tán | Rất cao | Thấp |

**Nhận xét**  
Nếu thầy/cô chú ý phần “tính nhất quán giao dịch phân tán”, đồ án tham khảo mạnh hơn rất nhiều.

---

## 11. Tối ưu truy vấn và chỉ mục

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Có chương tối ưu truy vấn riêng | Có | Không thành chương riêng |
| Có EXPLAIN, cây truy vấn, rút gọn | Có | Không trình bày theo lối đó |
| Có chương về chỉ mục Oracle | Có, rất chi tiết | Không có chương lý thuyết chỉ mục riêng |
| Tối ưu hiện tại nằm ở đâu | Viết lại query và index | Thiết kế shard key, co-location, reference table, cache, object storage split |
| Hình thức tối ưu | Tối ưu SQL truyền thống | Tối ưu kiến trúc + workflow + phân tán dữ liệu |

---

## 12. Kiến trúc ứng dụng tổng thể

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Ứng dụng đa tầng | Không nổi bật | Có frontend + API + Airflow + DB + MinIO + Kafka |
| Workflow engine | Không | Có Airflow |
| Object storage | Không | Có MinIO |
| Message queue | Không nổi bật | Có Kafka |
| ML training/inference | Không | Có |
| Microservice | Không phải trọng tâm | Có |
| Khả năng demo chạy thật | Nghiêng về SQL demo | Cao hơn ở mức hệ thống |

---

## 13. Training và inference

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Có ML pipeline | Không | Có |
| Training | Không | Có, kiểu batch/offline |
| Inference | Không | Có, bất đồng bộ theo micro-batch |
| Luồng dữ liệu | Giao dịch bán hàng | Ingest video → preprocess → sample → train/infer |
| Giá trị kỹ thuật hiện đại | Thấp | Cao |

---

## 14. Mức độ “phân tán đúng nghĩa”

| Tiêu chí | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Phân tán dữ liệu | Có | Có |
| Phân tán truy vấn | Có, rất rõ | Có, nhưng bị Citus che bớt |
| Phân tán giao dịch | Có minh họa rõ | Không nhấn mạnh |
| Phân tán tính toán | Không | Có một phần qua Spark / workflow |
| Phân tán lưu trữ | Không rõ | Có MinIO tách khỏi DB |
| Phân tán ứng dụng | Không nổi bật | Có |
| Tính hiện đại của kiến trúc | Trung bình | Cao |

---

## 15. Điểm mạnh của đồ án tham khảo so với dự án hiện tại

| Mặt mạnh của đồ án tham khảo | Vì sao mạnh hơn |
|---|---|
| Sát giáo trình CSDL phân tán cổ điển | Có site rõ ràng, database link, phân quyền, truy vấn liên site |
| Phần transaction/isolation mạnh | Có ví dụ lost update, phantom read, deadlock |
| Phần tối ưu truy vấn rõ | Có EXPLAIN, query tree, rewrite |
| Phần role/permission rõ | Dễ bảo vệ khi hỏi về quản trị dữ liệu |
| Dễ trực quan hóa vị trí dữ liệu | CN1, CN2, CN3 rất dễ hiểu |

---

## 16. Điểm mạnh của dự án hiện tại so với đồ án tham khảo

| Mặt mạnh của dự án hiện tại | Vì sao mạnh hơn |
|---|---|
| Hệ thống chạy thật end-to-end | Có API, DAG, DB, object storage, search, train, infer |
| Kiến trúc hiện đại hơn | Citus cluster, Airflow, Kafka, MinIO |
| Phân tán không chỉ ở DB | Có service, workflow, storage, compute |
| Gần bài toán thực tế hơn | Xử lý video/ML phức tạp hơn dữ liệu bán hàng mẫu |
| Có dữ liệu nặng và kỹ thuật tách lớp dữ liệu | `videos_meta` / `videos_content` là thiết kế hợp lý |
| Có analytics model | metrics, gate_weights, sample_predictions |

---

## 17. Dự án hiện tại còn yếu hơn đồ án tham khảo ở đâu nếu nhìn theo tiêu chí môn học

| Điểm còn yếu | Giải thích |
|---|---|
| Chưa “site-based” rõ như CN1/CN2/CN3 | Citus cluster là một DB logic, không trực quan bằng mô hình nhiều site |
| Thiếu phần database link | Vì kiến trúc hiện tại không dùng kiểu đó |
| Thiếu phần phân quyền DB theo vai trò nghiệp vụ | Hiện chủ yếu ở tầng app/workflow |
| Thiếu chương isolation/anomaly | Dù hệ có transaction, nhưng chưa trình bày học thuật |
| Thiếu chương tối ưu truy vấn cổ điển | Chưa có cây truy vấn, explain, rewrite dạng báo cáo |
| Query phân tán ít “lộ mặt” | Vì coordinator/Citus làm ẩn bớt |

---

## 18. Nếu so theo mục tiêu bảo vệ đồ án môn CSDL phân tán

| Góc nhìn chấm | Đồ án tham khảo | Dự án hiện tại |
|---|---|---|
| Sát khung môn học truyền thống | Rất mạnh | Khá |
| Chạy được thực tế | Vừa | Mạnh |
| Độ hiện đại công nghệ | Vừa | Mạnh |
| Dễ giải thích phân mảnh | Rất dễ | Dễ nếu giải thích tốt Citus |
| Dễ giải thích truy vấn phân tán | Rất dễ | Khó hơn một chút |
| Dễ giải thích transaction anomaly | Rất dễ | Chưa có sẵn |
| Dễ gây ấn tượng kỹ thuật hệ thống | Trung bình | Cao |

---

## 19. Kết luận ngắn gọn

| Câu hỏi | Kết luận |
|---|---|
| Đồ án nào “chuẩn giáo trình CSDL phân tán” hơn? | **Đồ án tham khảo** |
| Đồ án nào “mạnh về hệ thống chạy thật, hiện đại, đa thành phần” hơn? | **Dự án hiện tại** |
| Đồ án nào dễ bảo vệ phần site / database link / phân quyền / anomaly hơn? | **Đồ án tham khảo** |
| Đồ án nào dễ gây ấn tượng ở phần pipeline, microservice, workflow, ML, object storage? | **Dự án hiện tại** |
| Nếu giữ dự án hiện tại để bảo vệ môn này, cần bù gì? | Nên bổ sung phần **so sánh với mô hình site-based**, **transaction anomaly**, **tối ưu truy vấn phân tán**, và **phân quyền** |

---

## 20. Kết luận thực tế cho dự án của bạn

Nếu thầy/cô đánh giá theo hướng:

- “Có đúng là CSDL phân tán không?”
- “Có phân mảnh dọc/ngang không?”
- “Có nhiều node không?”
- “Có dữ liệu phân bố và truy vấn trên cụm không?”

thì dự án hiện tại **đạt**.

Nếu thầy/cô đánh giá theo hướng:

- “Có mô hình site truyền thống không?”
- “Có database link không?”
- “Có phân quyền từng site/từng vai trò không?”
- “Có minh họa lost update / phantom read / deadlock không?”

thì dự án hiện tại **thua đồ án tham khảo ở mặt học thuật cổ điển**.

Nói ngắn gọn:

- **Đồ án tham khảo mạnh về lý thuyết CSDL phân tán cổ điển**
- **Dự án hiện tại mạnh về kiến trúc hệ thống phân tán hiện đại và khả năng chạy thật**

