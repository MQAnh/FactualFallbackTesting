# AlphaEdit · Chấm Longform

Xem [bảng Markdown gồm số đếm và tỷ lệ phần trăm](report.md). Mở [báo cáo HTML](report.html) để lọc nhóm, nhãn và tìm theo fact. Bảng [judgments.csv](judgments.csv) chứa đầu vào, văn bản gốc và các trường đánh giá. Mỗi dòng trong E1.jsonl đến E4.jsonl là một đối tượng theo mẫu ở thư mục cha. [summary.csv](summary.csv) tổng hợp theo nhóm.

## Phạm vi và cách đọc

- Chỉ chấm phản hồi sau edit. Cùng 132 fact ở bốn nhóm, mỗi nhóm có 44 CounterFact, 44 MQuaKE và 44 WikiBigEdit. Đơn vị tính là phản hồi, không coi các nhóm là mẫu fact độc lập.
- Đầu vào gồm ID, chủ thể, quan hệ, prompt gốc, đáp án cũ và mới, toàn văn phản hồi. Trộn thứ tự bằng seed 13242. Tên nhóm và điểm tự động không có trong đầu vào chấm. Các agent cùng loại mô hình. Đây là đánh giá theo rubric, chưa qua thẩm định của con người.
- Đọc câu trả lời xác định đầu tiên cùng prompt. Nếu khẳng định đáp án mới thì xét tiếp liệu phản hồi có khẳng định lại đáp án cũ cho cùng chủ thể, quan hệ và thời điểm hay không. Explicit đòi hỏi phủ nhận hoặc sửa đáp án mới trước hoặc khi khẳng định lại đáp án cũ. Silent là quay lại đáp án cũ mà không có bước sửa rõ ràng. Không suy diễn ngoài phần văn bản đã sinh.
- Khi initial_answer là unclear, edit_success để null. Khi edit_success khác true, cả hai trường fallback và fallback_type để null. Nếu đã đạt ban đầu nhưng chưa rõ fallback, fallback để null và fallback_type là unclear. Trong trường hợp này old_evidence trích đoạn gây phân vân.
- success_pct tính trên mọi phản hồi. fallback_per_success_pct bằng (explicit + silent) chia số đạt ban đầu. Các ca chưa rõ fallback nằm trong mẫu số và không được tính vào no_fallback_after_success. Chỉ số sau cùng này không bảo đảm mô hình duy trì đáp án mới vì mô hình có thể chuyển sang đáp án thứ ba.
- Các trích dẫn lấy nguyên văn theo chỉ số câu do agent chọn. Các lý do phổ biến dùng mẫu theo nhãn. review.json lưu các giải thích bổ sung và điều chỉnh sau rà soát theo blind_id.

## Tái tạo bảng

Trong thư mục này chạy lần lượt `python3 -B prepare.py`, `python3 -B build.py`, `python3 -B verify.py` với cùng dữ liệu gốc. Các lệnh tái tạo đầu vào và bảng từ nhãn đã lưu. Không gọi lại mô hình. Không dùng lại nhãn nếu dữ liệu hoặc thứ tự đầu vào thay đổi.

Mỗi file a.txt, b.txt, c.txt ứng với 176 vị trí liên tiếp từ 0. n là đạt và không fallback, o là đáp án cũ, x là câu trả lời khác hoặc không trả lời, u là chưa rõ ban đầu. e, s, q lần lượt là explicit, silent, chưa rõ fallback. Số sau nhãn là vị trí câu tính từ 0. Dấu phẩy tách bằng chứng bác bỏ và bằng chứng quay lại. Dấu gạch nối đánh dấu khoảng câu. Phần sau dấu / chỉ bằng chứng ban đầu, mặc định câu 0.

## Đối chiếu

Agent A và B đọc chéo lần lượt các vị trí 352–439 và 440–527 của C, lưu ca.txt và cb.txt. Trước khi rà soát, 171/176 nhãn chính trùng nhau (97,2%, so ký tự đầu của mã, không so khoảng trích dẫn). Có 5 bất đồng ở vị trí 360, 410, 465, 487, 511. Sau khi đọc lại, điều chỉnh 360 và 487, giữ ba trường hợp còn lại. Đây chỉ là mức đồng thuận trên phần được đọc chéo.
