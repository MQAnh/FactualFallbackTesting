# LLM-as-a-Judge · AlphaEdit trên 132 fact

Bốn cấu hình E1–E4 được chấm trên cùng 132 fact, gồm 44 CounterFact, 44 MQuaKE và 44 WikiBigEdit. Bảng chỉ tính phản hồi Longform sau edit trên Qwen2.5-7B-Instruct. Dòng gộp tính theo 528 phản hồi, tương ứng với 132 fact lặp lại ở bốn cấu hình.

## Kết quả chính

| Nhóm | Edit Success | Explicit fallback | Silent fallback | FFR cond | Fallback chưa rõ |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 | 87/132 (65,91%) | 23/87 (26,44%) | 10/87 (11,49%) | 33/87 (37,93%) | 0/87 (0,00%) |
| E2 | 77/132 (58,33%) | 7/77 (9,09%) | 2/77 (2,60%) | 9/77 (11,69%) | 0/77 (0,00%) |
| E3 | 100/132 (75,76%) | 4/100 (4,00%) | 2/100 (2,00%) | 6/100 (6,00%) | 3/100 (3,00%) |
| E4 | 119/132 (90,15%) | 2/119 (1,68%) | 5/119 (4,20%) | 7/119 (5,88%) | 1/119 (0,84%) |
| Gộp | 383/528 (72,54%) | 36/383 (9,40%) | 19/383 (4,96%) | 55/383 (14,36%) | 4/383 (1,04%) |

**Edit Success** tính trên toàn bộ phản hồi của từng nhóm. Judge xét câu trả lời xác định đầu tiên khi đọc cùng prompt gốc. Các cột còn lại chỉ xét những phản hồi đã khẳng định đáp án mới ban đầu.

**FFR cond** bằng tổng số trường hợp explicit và silent chia cho số edit thành công. Judge chỉ ghi nhận fallback nếu phản hồi sau đó khẳng định lại đáp án cũ cho cùng chủ thể, quan hệ và thời điểm. Explicit có lời đính chính hoặc bác bỏ đáp án mới. Silent quay lại đáp án cũ mà không đính chính rõ ràng. Trường hợp chưa rõ vẫn nằm trong mẫu số.

## Các kết quả khác trên toàn bộ phản hồi

Cả ba cột dưới đây dùng mẫu số 132 cho mỗi nhóm. Cột cuối loại các ca chưa rõ fallback. Một phản hồi có thể chuyển sang đáp án thứ ba mà không nhắc lại đáp án cũ.

| Nhóm | Thất bại ban đầu | Chưa rõ ban đầu | Đúng ban đầu và không ghi nhận fallback |
| --- | ---: | ---: | ---: |
| E1 | 45/132 (34,09%) | 0/132 (0,00%) | 54/132 (40,91%) |
| E2 | 48/132 (36,36%) | 7/132 (5,30%) | 68/132 (51,52%) |
| E3 | 24/132 (18,18%) | 8/132 (6,06%) | 91/132 (68,94%) |
| E4 | 13/132 (9,85%) | 0/132 (0,00%) | 111/132 (84,09%) |
| Gộp | 130/528 (24,62%) | 15/528 (2,84%) | 324/528 (61,36%) |

**Ví dụ E4.** Trong 119 phản hồi đúng ban đầu, 7 phản hồi quay lại đáp án cũ, 1 chưa rõ và 111 không ghi nhận fallback. Tỷ lệ có điều kiện là 7/119 (5,88%).

Các nhãn do LLM chấm theo [hướng dẫn](../longform_juide.txt), chưa qua thẩm định của con người. Xem [quy trình chấm](README.md), [từng phản hồi và bằng chứng](report.html), [bảng tổng hợp CSV](summary.csv) hoặc [thiết kế E1–E4](../../../report_132.md).
