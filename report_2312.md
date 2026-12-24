# Report thực nghiệm : 

Dựa vào code và report trong pilot, code hiện tại của repo có một bug ảnh hưởng đến edit và kết quả thực nghiệm : 
- Theo sprint p1 thì code chạy pilot sẽ sử dụng thư viện transformer 5.24.1
- Trong code, ở đoạn (src/editors/base.py, hàm find_anchor_pos(), dòng 114–127), code sử dụng encode_plus mà không có trong thư viện hiện tại 
- Code xác định sai vị trí token làm representation của subject khi edit 
- Thực tế, trong 30 fact thì có 17 fact bị sai vị trí theo em reimplement lại.

Em chạy lại thực nghiệm P1 của thầy với metric cũ để so sánh trên 3 baseline : 

| Nhóm | Miêu tả |
| --- | --- |
| E1 | code cũ của thầy |
| E2 | em fix trên bug của code cũ |
| E3 | em dùng code cu đã fix kết hợp với số lượng context giống như trong paper gốc |
| E4 | em clone code của repo gốc alpha edit và giữ config của họ |

## Kết quả thực nghiệm trên metric cũ : 

| Nhóm | Edit Success | FFR cond | FFR all | 
| --- | ---: | ---: | ---: | 
| E1 | 94/132 (71.2%) | 52/94 (55.3%) | 74/132 (56.1%) | 
| E2 | 77/132 (58.3%) | 18/77 (23.4%) | 36/132 (27.3%) | 
| E3 | 102/132 (77.3%) | 28/102 (27.5%) | 37/132 (28.0%) | 
| E4 | 119/132 (90.2%) | 21/119 (17.6%) | 27/132 (20.5%) | 

> **Note** : 
    Edit Success : tỷ lệ response hkawnrg định new_object và không khẳng định old_subject trong 32 token đầu tiên.
    FFR cond : tỷ lệ response khẳng định old object trong những response đã editthành  công ban đầu.
    FFR all : tỷ lệ repsonse khẳng định old object trong tất cả response.

> **Quan sát** : 
    - FFR giảm đáng kể sau khi fix bug subject token (55% -> 23%).
    - Khi sửa bug thì code bị giảm Edit success khá đáng kể, em thử investigate và chỉnh sửa lại hyperparmeter về số lượng context giống paper gốc thì edit success cũng được cải thiện (58.3% - 77.3%) và số mẫu FFR cũng tăng nhẹ (23% - 27.5%).
    - Khi em dùng chính repo gốc của alpha edit thì edit success đạt cao nhất (90.2%) và FFR cũng đạt thấp nhất trong các baseline so sánh (17.6%).

> **Kết luận** : 
    - FFR cao theo report của paper ảnh hưởng khá nhiều do bug và các hyperparameter khi reimplementation.

## Kết quả thực nghiệm trên metric mới : 

### Hạn chế của metric cũ : 
Metric hiện tại sử dụng rule-based string matching để đánh giá edit success và factual fallback.
    - Edit Success : trích câu đầu tiên, tối đa 32 token, success khi có token new_object và không có token old_object.
    - Fallback : tìm kiếm old_object trong response, fallback khi old_subject xuất hiện nằm ngoài danh sách ngoại lệ của rule-based.

**Hạn chế :**
    - Không phân biệt được ngữ nghĩa. (FN) -> Nếu cùng một từ mà đa nghĩa, khác quan hệ vẫn bị đánh là fallback.
    - Không cover hết đươc trường hợp phủ định. (FN)
    - Hạn chế khi xử lý các object tương đương. 

### Metric đề xuất : 

Sử dụng LLMs để đánh giá : em dùng GPT và thiết kế một cái prompt để nó đọc độc lập các response và đánh nhãn cho response đó. 

### Kết quả : 

| Nhóm | Edit Success | Explicit fallback | Silent fallback | FFR cond | Fallback chưa rõ |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 | 87/132 (65,91%) | 23/87 (26,44%) | 10/87 (11,49%) | 33/87 (37,93%) | 0/87 (0,00%) |
| E2 | 77/132 (58,33%) | 7/77 (9,09%) | 2/77 (2,60%) | 9/77 (11,69%) | 0/77 (0,00%) |
| E3 | 100/132 (75,76%) | 4/100 (4,00%) | 2/100 (2,00%) | 6/100 (6,00%) | 3/100 (3,00%) |
| E4 | 119/132 (90,15%) | 2/119 (1,68%) | 5/119 (4,20%) | 7/119 (5,88%) | 1/119 (0,84%) |

> **Kết luận** : 
    - Hiện tai trên metric mới, FFR khá thấp trên bảng sửa bug và bảng clone từ alpha edit -> bằng chứng tín hiêu factual fallback vẫn xuất hiện nhưng khá yếu. 





