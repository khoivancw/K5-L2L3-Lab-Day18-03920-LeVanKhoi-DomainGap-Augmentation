# Báo cáo Day 18

Mã số: 03920
Link fork GitHub: https://github.com/khoivancw/K5-L2L3-Lab-Day18-03920-LeVanKhoi-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (GPU T4)

Thông tin T4 được ghi theo runtime người thực hiện xác nhận đã chọn. Trường `device` trong JSON kết quả hiện ghi `cpu`; chưa xác minh nguyên nhân khác biệt này, nên không dùng thời gian chạy để kết luận về tốc độ GPU và giữ nguyên các JSON gốc.

## 1. Dữ liệu và rà nhãn

Bài dùng 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh mô phỏng để chọn dữ liệu train và 24 ảnh mô phỏng để đo domain gap. Hai lớp là car và person. Hai XML đã rà được xuất sang YOLO bằng lệnh `labels`; các thống kê dưới đây lấy từ lệnh này sau khi lọc box diện tích dưới 144 pixel vuông.

| Tập ảnh | Số ảnh | Giữ nguyên | Chỉnh | Thêm | Xóa | Car sau lọc | Person sau lọc |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_real | 24 | 119 | 3 | 4 | 21 | 91 | 35 |
| real_train | 30 | 141 | 0 | 1 | 36 | 132 | 10 |

Trong `r064.jpg`, hai box car cũ sát mép dưới ảnh bao phần capo của xe chụp ảnh đã được bỏ. Trong `r027.jpg`, XML đã thêm hai box person ở vỉa hè bên phải, nơi người ở xa và tương phản thấp dễ bị bỏ sót. Trường hợp khó là vật nhỏ, bị bóng cây che hoặc chỉ còn một phần nhìn thấy: cần phân biệt người đứng với người đang đi xe và chỉ bao phần nhìn thấy, không đoán toàn bộ cơ thể. Kiểm tra cấu trúc XML không thay thế được rà nhãn bằng mắt.

Bốn box car nhỏ ở `r029.jpg`, `r034.jpg`, `r060.jpg` và `r067.jpg` vẫn có trong XML nhưng được script loại theo ngưỡng diện tích. Các lượt chạy dùng cùng bộ nhãn mã `4d6756895beb`. Có thể đối chiếu [test_labels.jpg](results/test_labels.jpg) và [train_labels.jpg](results/train_labels.jpg). Tập train chỉ có 10 person so với 132 car sau lọc, nên ít ví dụ người là một giới hạn quan trọng.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 59.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 53.1 | 68.6 | 37.6 | 86.5 |
| synth_only | 40.0 | 55.1 | 24.9 | 99.8 |

AP50 đo chất lượng phát hiện tại ngưỡng chồng khung IoU 0,5; bảng dùng thang 0–100. Domain gap của synth_only là 99,8 − 40,0 = 59,8 điểm. Model chỉ học ảnh mô phỏng đạt điểm rất cao trên ảnh mô phỏng nhưng thấp hơn real_only 13,1 điểm trên ảnh thật. Vì vậy, nhiều ảnh mô phỏng chưa đủ thay thế dữ liệu thật.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), `r028.jpg` có nhiều box đỏ quanh người và xe ở xa, trong khi xe lớn ở tiền cảnh được phát hiện. Ảnh thật có bóng cây, che khuất và ánh sáng không đồng đều; cách thể hiện bề mặt, màu và ánh sáng của mô phỏng khác thực tế. Đây là những nguyên nhân có thể góp phần gây sai khác, chưa phải kết luận nhân quả đã kiểm chứng riêng. Recall của synth_only trên ảnh thật chỉ 34,1%, phù hợp với hiện tượng bỏ sót nhiều vật.

## 3. Quá trình thử nghiệm

Các lượt chính dùng YOLO26n, seed 0, 400 bước mục tiêu, kích thước ảnh 480 và freeze 10, tức giữ nguyên trọng số mười tầng đầu khi train. Các giả thuyết dưới đây được đối chiếu với kết quả JSON. Quyết định lựa chọn được rút ra sau khi so kết quả, không coi đó là bằng chứng đã có trước mỗi lượt chạy. Không dùng ảnh test_real để train hay làm ảnh tham chiếu màu; phép đổi phong cách của lab lấy tham chiếu từ real_train.

| Lượt | Giả thuyết và thay đổi | AP50 thật | Nhận xét và quyết định sau so sánh |
|---|---|---:|---|
| thu1_mix200 | Thêm 200 ảnh mô phỏng không lọc vào 30 ảnh thật để kiểm tra lợi ích của dữ liệu mô phỏng; chưa bật augmentation. | 55.0 | Tăng 1,9 điểm so với real_only; mức tăng nhỏ, xem tiếp cách giảm số lượng và lọc ảnh. |
| thu2_loc100 | Giữ 30 ảnh thật, dùng 100 ảnh mô phỏng ban ngày và danh sách loại ảnh để giảm dữ liệu không phù hợp. | 58.5 | Tăng 3,5 điểm so với thu1_mix200; dùng tập 100 ảnh này làm mốc so augmentation. |
| thu3_aug_don_gian | Giữ dữ liệu của thu2; bật lật ngang, HSV nhẹ, dịch và thu phóng để tăng đa dạng màu, vị trí, kích thước. | 69.5 | Tăng 11,0 điểm so với thu2; ưu tiên cấu hình này sau khi so các lượt. |
| thu4_aug_nang_cao | Giữ 30 ảnh thật và 100 ảnh mô phỏng gốc; thêm 100 bản sao với FDA, dán car/person, JPEG; bật lật ngang và mosaic. | 67.1 | Tăng 8,6 điểm so với thu2 nhưng thấp hơn thu3 2,4 điểm; chưa chọn tổ hợp nâng cao cho kết quả cuối. |

File `experiments/synth_exclude.txt` chứa 39 mã ảnh bị loại. Thu2, thu3 và thu4 kết hợp điều kiện `night: 0` với danh sách này rồi chọn 100 ảnh bằng seed 0; thu1 lấy 200 ảnh không áp dụng bộ lọc. Thu1 sang thu2 đổi cả số lượng, ngày/đêm và danh sách loại, nên chưa thể quy mức tăng riêng cho giảm số ảnh. Thu3 bật nhiều phép đơn giản cùng lúc, còn thu4 kết hợp nhiều phép nâng cao. Các kết quả đánh giá tổ hợp, chưa đáp ứng đầy đủ cách thử mỗi lượt chỉ đổi một yếu tố. Muốn tách nguyên nhân cần thêm các lượt đối chứng riêng.

Trong [thu3_aug_don_gian_batch.jpg](results/thu3_aug_don_gian_batch.jpg), `r059.jpg` và `r046.jpg` thay đổi màu, độ sáng và tỷ lệ nhưng xe còn nhận ra được, box đi theo đối tượng. Các ô mô phỏng còn box person/car; xe buýt không được gán car, phù hợp quy tắc lớp. Phép thu phóng cũng làm một số vật nhỏ hơn, có thể khiến chúng khó học hơn dù điểm tổng tăng.

[thu4_aug_nang_cao_augmented.jpg](results/thu4_aug_nang_cao_augmented.jpg) cho thấy bản bên phải đổi màu mạnh, có vùng sáng tối loang, vật dán đôi khi thiếu tự nhiên về tỷ lệ hoặc vị trí. FDA là phép mượn đặc trưng màu từ ảnh thật; mosaic là ghép nhiều ảnh vào một ảnh train. Các phép này tăng đa dạng nhưng có thể tạo cảnh khác thực tế. Tổ hợp nâng cao hiện tại thấp hơn thu3, nên chưa có bằng chứng rằng thêm độ phức tạp giúp tăng điểm. Box thực sự vào model được lưu trong [thu4_aug_nang_cao_batch.jpg](results/thu4_aug_nang_cao_batch.jpg).

Gói kết quả còn có `thu1`, cùng cách trộn và AP50 với `thu1_mix200`; không tính là một ý tưởng độc lập. `thu5_ket_hop_640.json` mới là cấu hình dự kiến, chưa có kết quả nên không đưa vào kết luận. Không sửa `scripts/augment.py` so với mã có sẵn trong repo.

## 4. Kết quả và kết luận

Bảng dưới lấy từ `python scripts/lab.py compare`. Thật+Synth+Aug lần lượt là số ảnh thật, ảnh mô phỏng gốc và bản sao biến đổi ngoại tuyến; augmentation lúc train không được cộng vào Aug. AP50, Recall và Precision dùng thang 0–100; Recall và Precision của lab dùng ngưỡng tin cậy 0,25.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 53.1 | 68.6 | 37.6 | 55.6 | 76.9 | 86.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 40.0 | 55.1 | 24.9 | 34.1 | 89.6 | 99.8 |
| thu3_aug_don_gian | 30+100+0 | 400 | 480 | 10 | 69.5 | 73.9 | 65.1 | 62.7 | 85.9 | 99.8 |
| thu4_aug_nang_cao | 30+100+100 | 400 | 480 | 10 | 67.1 | 72.6 | 61.6 | 57.9 | 80.2 | 99.8 |
| thu2_loc100 | 30+100+0 | 400 | 480 | 10 | 58.5 | 73.8 | 43.3 | 54.8 | 80.2 | 99.4 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 55.0 | 70.2 | 39.7 | 55.6 | 72.9 | 99.8 |
| thu1_mix200 | 30+200+0 | 400 | 480 | 10 | 55.0 | 70.2 | 39.7 | 55.6 | 72.9 | 99.8 |

Cấu hình được chọn: **thu3_aug_don_gian**. AP50 ảnh thật đạt 69,5, tăng **16,4 điểm** so với real_only. AP50 person tăng từ 37,6 lên 65,1; car tăng từ 68,6 lên 73,9. Trên tập so sánh hiện tại, trộn một lượng ảnh mô phỏng đã lọc với augmentation đơn giản hiệu quả hơn chỉ dùng ảnh thật hoặc tổ hợp nâng cao đã thử.

Giới hạn chính là chỉ có 24 ảnh thật và dùng lại cùng tập này để so nhiều cấu hình, dễ chọn cấu hình hợp riêng với tập so sánh. Mỗi lượt chỉ có seed 0 nên chưa đo độ dao động; các thay đổi theo nhóm cũng chưa chỉ ra riêng phép nào có ích. Mức tăng 16,4 điểm trên test_real không bảo đảm cùng mức tăng trên tập chấm riêng của Coach. Cần đánh giá cấu hình đã chọn trên tập độc lập và thử thêm seed; để giải thích nguyên nhân, cần tách từng phép biến đổi thành lượt đối chứng riêng.
