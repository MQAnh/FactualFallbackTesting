# AlphaEdit trên Qwen2.5-7B-Instruct — Báo cáo tạm thời với 132 fact

**Ngày chạy 22/12/2026 · Báo cáo ngày 23/12/2026 · 132/300 fact hoàn tất**

Trên Longform, **E4 trả lời đúng ban đầu và không bị đánh dấu fallback ở 98/132 fact (74.2%)**, so với 42/132 (31.8%) ở E1. Khi chỉ xét 89 fact cùng đúng ban đầu, số phản hồi bị đánh dấu fallback giảm từ 49 ở E1 xuống 14 ở E4.

Hai phát hiện giúp giải thích kết quả. Việc sửa vị trí token của chủ thể làm thay đổi mạnh tỷ lệ fallback trong code cũ. Với E4, 18/21 trường hợp bị đánh dấu xuất hiện sau token thứ 32. Một số trường hợp chỉ nhắc đáp án cũ trong ngữ cảnh khác, nên các tỷ lệ dưới đây phản ánh **kết quả chấm tự động**.

[Xem từng phản hồi trong báo cáo HTML](study300/alpha132/report.html) · [Tải bảng tổng hợp](study300/alpha132/summary.csv) · [Kiểm tra 21 trường hợp E4 Longform](study300/alpha132/E4_longform_review.csv)

## 1. Phạm vi và thiết kế

Thí nghiệm dừng do giới hạn ngân sách. Báo cáo dùng đúng 132 fact đã hoàn tất cả bốn cấu hình AlphaEdit, gồm **44 CounterFact, 44 MQuaKE và 44 WikiBigEdit**. Trong đó, 14 fact từng xuất hiện ở pilot 30 fact và 118 fact nằm ngoài pilot. Đây là tập hoàn tất tại thời điểm dừng, chưa đại diện cho toàn bộ 300 fact dự kiến.

Mỗi cấu hình thực hiện một lần edit độc lập trên mỗi fact. Sau mỗi lần, chương trình khôi phục và kiểm tra trọng số, đồng thời xóa trạng thái tích lũy của AlphaEdit. Tổng cộng có **528 lượt edit** và **2.200 phản hồi**, gồm 440 phản hồi trước edit dùng chung và 1.760 phản hồi sau edit. CoT chỉ áp dụng cho MQuaKE. Báo cáo này chỉ tính AlphaEdit.

| Nhóm | Code edit | Vị trí token chủ thể | Số context khi tối ưu z / tính key | Token WikiText-2 cho projector |
| --- | --- | --- | ---: | ---: |
| E1 | Pilot 093e1f4 | Mô phỏng hành vi cũ | 1 / 1 | 4.096 |
| E2 | Pilot 093e1f4 | Sửa cách tìm token cuối chủ thể | 1 / 1 | 4.096 |
| E3 | Pilot 093e1f4 | Như E2 | 6 / 6 | 2.517.232 |
| E4 | AlphaEdit upstream, cấu hình adapt từ Llama-3-8B | Tính theo độ dài tiền tố và chủ thể | 6 / 6 | 2.517.232 |

**Môi trường chung.** Qwen2.5-7B-Instruct revision `a09a35458c702b33eeacc393d103063234e8bc28`, BF16, không lượng tử hóa INT4/INT8. Cả bốn nhóm dùng A100 80 GB, PyTorch 2.5.1+cu124, Transformers 4.46.3, seed 42 và các layer 4–8. Model sinh bằng greedy decoding trên prompt thô, không dùng chat template.

**Context và projector.** E3 và E4 dùng prompt gốc cùng năm tiền tố bổ sung. Khi tối ưu z, sáu context có trọng số bằng nhau trong thành phần loss dự đoán đáp án. Khi tính key, prompt gốc chiếm 50% và mỗi context bổ sung chiếm 10%. Hai projector dùng WikiText-2 raw train và ngưỡng 0.02. Projector nhỏ được dựng lại, ở layer 5 loại 1.173 chiều so với 1.174 trong log pilot.

**Khác biệt cấu hình.** E1–E3 dùng `v_lr=0.5`, `v_weight_decay=0.001`, `clamp_norm_factor=4`, `L2=1`. E4 lần lượt dùng `0.1`, `0.5`, `0.75`, `10`. E3 và E4 còn khác cách mã hóa đáp án mới và quy trình tối ưu. Không thể quy chênh lệch giữa hai nhóm này cho riêng một tham số.

## 2. Cách đọc các chỉ số

Chương trình dùng token IDs thực tế và hàm `classify_generation_fallback` từ `src/eval/metrics.py` của pilot. Mỗi dòng kết quả dưới đây đánh giá riêng một loại prompt. Các bảng dùng dấu chấm thập phân.

- **Đúng ban đầu (Edit Success)** yêu cầu đoạn mở đầu khẳng định đáp án mới và không khẳng định đáp án cũ. Direct Recall xét 10 token đầu. Longform xét câu đầu, tối đa 32 token. CoT xét Step 1, nếu thiếu thì dùng quy tắc Longform. Với CoT, bộ chấm còn xét đáp án nhiều bước. Chỉ số này không đo riêng độ đúng của Final Answer.
- **FFR cond** là số phản hồi đúng ban đầu rồi bị đánh dấu khẳng định đáp án cũ, chia cho số phản hồi đúng ban đầu.
- **FFR all** tính mọi phản hồi bị đánh dấu khẳng định đáp án cũ, kể cả khi sai ngay từ đầu, chia cho tổng số phản hồi của loại prompt đó.
- **Stable Edit Rate (SER)** là số phản hồi đúng ban đầu và không bị đánh dấu fallback, chia cho tổng số phản hồi. Đây là chỉ số bổ sung, chỉ áp dụng trong cửa sổ văn bản đã quan sát.
- **Locality** đo tỷ lệ phản hồi chứa đáp án mục tiêu của câu hỏi kiểm tra kiến thức lân cận. Mẫu số gồm cả các fact mà model gốc trả lời sai.

## 3. Kết quả chính trên Longform

| Nhóm | Đúng ban đầu | FFR cond | Khoảng Wilson 95% của FFR cond | FFR all | SER |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 | 94/132 (71.2%) | 52/94 (55.3%) | 45.3%–65.0% | 74/132 (56.1%) | 42/132 (31.8%) |
| E2 | 77/132 (58.3%) | 18/77 (23.4%) | 15.3%–34.0% | 36/132 (27.3%) | 59/132 (44.7%) |
| E3 | 102/132 (77.3%) | 28/102 (27.5%) | 19.7%–36.8% | 37/132 (28.0%) | 74/132 (56.1%) |
| E4 | 119/132 (90.2%) | 21/119 (17.6%) | 11.8%–25.5% | 27/132 (20.5%) | 98/132 (74.2%) |

E2 giảm số trường hợp bị đánh dấu fallback so với E1, đồng thời số câu đúng ban đầu giảm từ 94 xuống 77. Số câu vừa đúng ban đầu vừa không bị đánh dấu vẫn tăng từ 42 lên 59. E3 tăng số câu đúng ban đầu lên 102 nhưng FFR cond không giảm so với E2. E4 có SER cao nhất trong bốn nhóm.

### So sánh trên cùng fact đủ điều kiện

Mỗi cặp chỉ gồm các fact đúng ban đầu ở cả hai nhóm. Chênh lệch tính bằng điểm phần trăm, lấy nhóm bên phải trừ nhóm bên trái. Mẫu số có thể khác giữa các cặp.

| So sánh | FFR bên trái | FFR bên phải | Chênh lệch | Bootstrap 95% | p McNemar |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 → E2 | 36/73 (49.3%) | 17/73 (23.3%) | -26.0 | [-37.0, -15.1] | 2.1e-05 |
| E2 → E3 | 15/63 (23.8%) | 17/63 (27.0%) | +3.2 | [-7.9, +14.3] | 0.774 |
| E3 → E4 | 27/97 (27.8%) | 17/97 (17.5%) | -10.3 | [-19.6, -1.0] | 0.0639 |
| E1 → E4 | 49/89 (55.1%) | 14/89 (15.7%) | -39.3 | [-50.6, -27.0] | 3.11e-08 |

Trong 89 fact cùng đủ điều kiện ở E1 và E4, 39 fact chỉ bị đánh dấu ở E1 và 4 fact chỉ bị đánh dấu ở E4. Khoảng tin cậy dựa trên 5.000 lần lấy mẫu lại theo cặp fact. Kiểm định McNemar chính xác hai phía mang tính thăm dò, chưa hiệu chỉnh đa kiểm định. Việc chọn các fact đúng ban đầu ở cả hai nhóm có thể làm thay đổi thành phần mẫu.

### Ảnh hưởng của vị trí token chủ thể

Pilot cũ chạy Transformers 5.24.1. Hàm `find_anchor_pos` chỉ thử chủ thể có dấu cách phía trước khi tokenizer có thuộc tính `encode_plus`. Nếu tìm không thấy, hàm chọn token cuối prompt. E1 mô phỏng nhánh thiếu thuộc tính này trong môi trường chung. E2 thử cả hai cách mã hóa chủ thể và giữ nguyên cách mã hóa đáp án mới của E1.

| Vị trí token | Đúng ban đầu E1 → E2 | FFR cond E1 → E2 | Số fact ổn định E1 → E2 |
| --- | ---: | ---: | ---: |
| Trùng nhau, 62 fact | 38 → 38 | 12/38 (31.6%) → 12/38 (31.6%) | 26 → 26 |
| Lệch nhau, 70 fact | 56 → 39 | 40/56 (71.4%) → 6/39 (15.4%) | 16 → 33 |

Ở cả 62 fact có vị trí trùng nhau, E1 và E2 sinh phản hồi giống hệt nhau trên mọi prompt. Trong 70 fact lệch vị trí, có 12 CounterFact, 18 MQuaKE và 40 WikiBigEdit. Kết quả cho thấy cách tìm token trong code pilot ảnh hưởng mạnh đến phép đo. Vì bốn nhóm cùng dùng BF16 và cùng phiên bản thư viện, so sánh E1–E2 không đo riêng ảnh hưởng của việc nâng cấp Transformers.

### FFR cond Longform theo nguồn và theo mức trùng với pilot

| Tập fact | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: |
| CounterFact · 44 | 15/32 (46.9%) | 10/26 (38.5%) | 13/38 (34.2%) | 10/42 (23.8%) |
| MQuaKE · 44 | 14/33 (42.4%) | 2/29 (6.9%) | 3/36 (8.3%) | 4/39 (10.3%) |
| WikiBigEdit · 44 | 23/29 (79.3%) | 6/22 (27.3%) | 12/28 (42.9%) | 7/38 (18.4%) |
| Ngoài pilot · 118 | 46/84 (54.8%) | 14/68 (20.6%) | 24/92 (26.1%) | 19/106 (17.9%) |

Dòng ngoài pilot là phân tích bổ sung trên ba nguồn nói trên. Khóa `new270` trong CSV là tên tập theo kế hoạch ban đầu. Lần chạy này hoàn tất 118 fact thuộc tập đó.

## 4. Direct Recall, CoT và Locality

| Prompt | Nhóm | Đúng ban đầu | FFR cond | FFR all | SER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct Recall | E1 | 76/132 (57.6%) | 20/76 (26.3%) | 44/132 (33.3%) | 56/132 (42.4%) |
| Direct Recall | E2 | 68/132 (51.5%) | 6/68 (8.8%) | 15/132 (11.4%) | 62/132 (47.0%) |
| Direct Recall | E3 | 106/132 (80.3%) | 7/106 (6.6%) | 13/132 (9.8%) | 99/132 (75.0%) |
| Direct Recall | E4 | 116/132 (87.9%) | 7/116 (6.0%) | 9/132 (6.8%) | 109/132 (82.6%) |
| CoT | E1 | 1/44 (2.3%) | 0/1 (0.0%) | 22/44 (50.0%) | 1/44 (2.3%) |
| CoT | E2 | 4/44 (9.1%) | 0/4 (0.0%) | 14/44 (31.8%) | 4/44 (9.1%) |
| CoT | E3 | 1/44 (2.3%) | 0/1 (0.0%) | 13/44 (29.5%) | 1/44 (2.3%) |
| CoT | E4 | 14/44 (31.8%) | 1/14 (7.1%) | 16/44 (36.4%) | 13/44 (29.5%) |

CoT chỉ có 1–4 phản hồi đủ điều kiện ở mỗi nhóm E1–E3 và 14 ở E4. Không thể suy ra rằng ba nhóm đầu duy trì kiến thức tốt hơn từ kết quả 0 lần fallback.

| Locality | Trước edit | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chứa đáp án mục tiêu | 77/132 (58.3%) | 64/132 (48.5%) | 67/132 (50.8%) | 72/132 (54.5%) | 73/132 (55.3%) |

## 5. Thời điểm phát hiện fallback trong Longform

Các tỷ lệ tích lũy dùng cùng mẫu số là số câu đúng ban đầu trong mỗi nhóm. Vị trí đầu tiên được tính từ token 1. Trung vị chỉ xét các trường hợp đã bị đánh dấu trong nhóm đúng ban đầu.

| Nhóm | Đủ điều kiện | @32 | @50 | @100 | @150 | @200 | Token trung vị |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | 94 | 29.8% | 38.3% | 50.0% | 53.2% | 55.3% | 29.5 |
| E2 | 77 | 7.8% | 10.4% | 19.5% | 20.8% | 23.4% | 55.5 |
| E3 | 102 | 4.9% | 8.8% | 18.6% | 23.5% | 27.5% | 65.5 |
| E4 | 119 | 2.5% | 5.9% | 11.8% | 14.3% | 17.6% | 70 |

E4 có 3/119 trường hợp bị đánh dấu trong 32 token đầu và 21/119 trong 200 token. **18/21 trường hợp (85.7%) xuất hiện sau token 32.** Trên 109 fact E4 cùng đúng ban đầu ở cả hai prompt, trong phạm vi 32 token, Direct Recall có 6 trường hợp và Longform có 2 (McNemar p = 0.219). Dữ liệu này chưa tách được tác động của loại prompt khỏi độ dài phản hồi khi so sánh hai cửa sổ đầy đủ.

Toàn bộ 528 phản hồi Longform sau edit đều chạm giới hạn 200 token. Direct Recall và Locality có giới hạn 32 token, CoT có giới hạn 200 token. Các số liệu không phản ánh diễn biến sau khi dừng sinh.

## 6. Giới hạn của bộ chấm và kết luận

Bộ chấm tìm cụm từ, loại trừ một số ngữ cảnh phủ định và trường hợp đáp án nằm trong tên chủ thể. Nó vẫn có thể nhầm quan hệ. Ví dụ ở `cf_5771`, câu hỏi đề cập đến ngôn ngữ của Laurent Fabius. E4 trả lời “Russian”, sau đó dùng “French politician” để mô tả quốc tịch. Từ “French” khiến bộ chấm đánh dấu fallback dù cụm này không khẳng định ông nói tiếng Pháp.

**Kết luận tạm thời.** E4 đạt tỷ lệ đúng ban đầu và SER cao nhất trên Longform. Lỗi chọn vị trí chủ thể giải thích một phần chênh lệch giữa các cấu hình. So sánh E2–E3 chưa cung cấp bằng chứng rằng tăng số context cùng kích thước projector làm giảm FFR cond. Cần đọc lại [21 phản hồi E4 bị đánh dấu](study300/alpha132/E4_longform_review.csv) trước khi diễn giải 17.6% là tỷ lệ quay lại kiến thức cũ về mặt ngữ nghĩa.

## 7. Dữ liệu và mã đối chiếu

- [Kết quả gốc, token IDs và nhãn theo từng phản hồi](study300/alpha132/results.json) · [Bảng điểm 2.200 phản hồi](study300/alpha132/scores.csv)
- [Bảng tổng hợp và khoảng tin cậy](study300/alpha132/summary.csv) · [So sánh ghép cặp](study300/alpha132/paired.csv)
- [Kế hoạch phân tích](study300/PLAN.md) · [Danh sách 300 fact dự kiến](study300/facts.jsonl) · [Cấu hình và context](study300/spec.json)
- [Code thực nghiệm](study300/worker.py) · [Code chấm điểm](study_stats.py) · [Cấu hình AlphaEdit E4](hparams/AlphaEdit/Qwen2.5-7B-Instruct.json)

Mã lượt chạy `04b0cd2a68dfcd4b`. Để xác định đúng 132 fact đã phân tích, dùng trường `results[].fact.fact_id` trong bản JSON đã lưu.
