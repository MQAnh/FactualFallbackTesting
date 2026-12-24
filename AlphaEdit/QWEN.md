# So sánh MEMIT và AlphaEdit trên Qwen2.5-7B-Instruct

Từ thư mục chứa `run_modal.py`, dùng Python có Modal CLI (đã thử với
`modal==1.2.6`) và tài khoản Modal đã xác thực. Lệnh sau sử dụng A100-80GB
có tính phí. Bước chuẩn bị tải model và WikiText-2 vào Volume
`qwen-alphaedit-30-cache`.

```sh
python -m modal run run_modal.py --limit 1
python -m modal run run_modal.py --prepared
python -m unittest test_experiment -v
```

Bỏ `--prepared` nếu Volume chưa có model. Lần chạy giới hạn ghi
`smoke_1.json` và `smoke_1.html`. Lần chạy đầy đủ ghi `qwen_results.json`
và `qwen_results.html`. Chạy `python report.py` để dựng lại HTML từ JSON.

## Thiết kế

- Giữ hyperparameter của từng file Llama3-8B, đổi tên model, lớp tính loss
  thành lớp cuối của Qwen (27) và nguồn thống kê thành WikiText-2 raw.
- Thu thập moment bậc hai chưa trừ trung bình trên các token không padding
  của tập train, tối đa 4096 token mỗi dòng. MEMIT dùng moment trực tiếp,
  AlphaEdit dùng projector với ngưỡng 0.02 từ cùng moment.
- Dùng BF16 cho model, FP32 cho thống kê. Hai thuật toán dùng chung context
  sinh từ model gốc với seed 42. Mỗi lần chỉ sửa một fact, sau đó khôi phục
  và kiểm tra từng trọng số đã sửa, đồng thời đặt cache tích lũy về 0.
- Dùng prompt thô từ template, greedy decoding. Giới hạn 32 token cho
  direct recall và locality, 200 cho longform và CoT. Chỉ MQuaKE có CoT.
- Mỗi phần tử trong `results` có `fact`, `prompts`, `before` và `after`.
  `after` tách theo MEMIT và AlphaEdit. Mỗi phản hồi có text và số token
  sinh ra, tính cả token kết thúc nếu có.

Modal lưu tiến độ sau khi cả hai thuật toán hoàn tất một fact. Chạy lại
cùng lệnh để tiếp tục. Nếu thay đổi logic edit hoặc decoding, đổi phiên bản
`both-v1` trong experiment.py để tránh dùng lại kết quả cũ. Nếu thay cách
tính moment, đổi cả phiên bản cache thống kê và cache kết quả.
