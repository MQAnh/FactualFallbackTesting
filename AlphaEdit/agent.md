Mục tiêu : chạy lại thực nghiệm edit với 4 loại prompt như template tôi đã cung cấp.
Dataset : 
- qwen_30_facts.jsonl, edit độc lập, reset model sau mỗi lượt
- CoT chỉ trên MQuaKE
Config lấy từ code gốc tác giả. sử dụng wikitext-2-raw-v1 để xây dựng nullspace projector cửa alphaedt và covariance của memit
Model : Qwen-2.5-7B-Instruct
config : Tự adapt sang từ llama-3-8B instruct
baseline : Chạy MEMIT và AlphaEdit
Tài nguyên : GPU-A100-80GB trên modal
Output : Một file .json và file .html thể hiện response của model trước và sau edit theo 4 loại prompt.
