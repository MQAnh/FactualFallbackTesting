# Kế hoạch phân tích 300 fact

Trước khi đọc kết quả của lượt 300 fact, chọn Longform làm phép đo chính.
Đơn vị so sánh là fact. Dùng cùng bộ 300 fact, đồng thời báo cáo riêng
270 fact chưa dùng trong pilot và từng nguồn 100 fact. Không gộp các
prompt của cùng fact thành quan sát độc lập. Bộ 270 là phân tích độ nhạy
vì đã xem dữ liệu đầu vào và vị trí token trước khi chạy.

| Nhóm | Editor | Chọn vị trí subject | Context (z, key) | AlphaEdit |
| --- | --- | --- | --- | --- |
| E1 | pilot 093e1f4 | hành vi pilot | 1, 1 | 4.096 token |
| E2 | pilot 093e1f4 | đã sửa | 1, 1 | 4.096 token |
| E3 | pilot 093e1f4 | đã sửa | 6, 6 | 2.517.232 token |
| E4 | upstream | cuối subject | 6, 6 | 2.517.232 token |

Dùng chung Qwen BF16, Transformers 4.46.3, PyTorch 2.5.1, seed 42, A100
80GB, prompt thô và greedy. Tái tạo hành vi pilot khi tokenizer thiếu
encode_plus cho E1, giữ nguyên cách mã hóa target đó cho E2 và E3.
Projector nhỏ dựng lại từ WikiText-2 có 1.173 chiều bị loại ở lớp 5
so với 1.174 trong log cũ. E1 là đối chứng trong môi trường chung.
E1–E3 dùng MEMIT của pilot (ridge, không dùng projector hay covariance).
E4 dùng MEMIT có covariance WikiText-2. Không quy chênh lệch E3–E4
riêng cho một yếu tố. Mỗi bộ trọng số sau edit phải được hoàn nguyên
chính xác trước khi chạy lượt tiếp theo.

Chấm bằng src/eval/metrics.py của pilot trên các token ID đã lưu.
Báo cáo độ chính xác ban đầu, FFR có điều kiện, FFR toàn bộ, tỷ lệ
đúng ban đầu và không phát hiện fallback (SER), locality, Wilson 95%.
Không có mẫu đủ điều kiện thì để trống FFR có điều kiện.
Tính FFR tích lũy ở 32/50/100/150/200 token theo vị trí repo trả về
(đổi sang đếm từ 1), giữ nguyên mẫu số ban đầu, kèm số phản hồi đạt
giới hạn. Cửa sổ so sánh Direct và Longform chung là 32 token.
CoT chỉ tính trên MQuaKE. Đánh giá phát hiện chuỗi theo quy tắc,
cần xem văn bản khi kết luận về nghĩa.

Ghép cặp E1→E2, E2→E3, E3→E4, E1→E4 theo phương pháp, prompt và fact.
Đối với FFR có điều kiện, chỉ ghép các fact đủ điều kiện ở cả hai lượt.
Báo cáo số chuyển trạng thái, McNemar chính xác hai phía và khoảng
bootstrap theo cặp. Các kiểm định mang tính thăm dò và không hiệu chỉnh
đa so sánh. Không kết luận quan hệ nhân quả từ chênh lệch FFR có điều kiện.
