# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

Tôi dùng YOLO26n với weight khởi tạo `yolo26n.pt` đã học trên COCO. Baseline được đo trước khi huấn luyện trên dữ liệu của bài. Mỗi vòng khởi tạo lại từ cùng weight COCO và học trên toàn bộ nhãn tích lũy đến vòng đó.

Dữ liệu gồm 288 ảnh gốc 480 × 300 px: 258 ảnh pool và 30 ảnh test. Test gồm ba đoạn ghi R04, R05, R06, mỗi đoạn 10 ảnh; pool thuộc bảy đoạn ghi khác. Tôi đã duyệt đủ 30 ảnh test, gán 90 box gồm 75 `car`, 8 `truck` và 7 `pedestrian`. Bốn ảnh `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg` không có box đạt tiêu chí trong bản nhãn đã chốt.

Tôi chốt test tại commit `4f918cc`, trước baseline và mọi vòng train. SHA-256 của test là `e63105d7694a2022a62d3d9eda4f0976f35a605886218a85869181380bf5d825`; cả bốn phase dùng đúng mã băm này. Không có ảnh test trong tập train.

Tôi chọn 20 ảnh vòng 0 bằng seed 42, giữ nguyên danh sách do công cụ tạo. Thuật toán xáo trộn ảnh trong từng đoạn ghi rồi lấy luân phiên, bảo đảm các ảnh cùng đoạn cách nhau ít nhất ba giây. R01, R02, R03, R07, R08, R09 có ba ảnh mỗi đoạn; R10 có hai ảnh. Cách chọn này bao phủ cả đường ít xe, giao lộ, xe đỗ, bóng râm và ngược sáng, đồng thời tái lập được danh sách. Đây là cách phân bổ đều theo đoạn ghi, không phải lấy mẫu đều trên toàn bộ 258 ảnh pool.

| Lô nhãn | Ảnh đã duyệt | Box car | Box truck | Box pedestrian | Ảnh không có box |
|---|---:|---:|---:|---:|---:|
| test | 30 | 75 | 8 | 7 | 4 |
| round0 | 20 | 31 | 5 | 5 | 4 |
| round1 | 15 | 56 | 5 | 1 | 0 |
| round2 | 15 | 45 | 3 | 4 | 1 |
| Train tích lũy đến round2 | 50 | 132 | 13 | 10 | 5 |

Tôi không bổ sung quy ước ngoài `docs/GUIDELINE.md`. Pickup thùng thấp được gán `car`, chẳng hạn `d19_037.jpg`; rơ-moóc phía sau pickup ở `d19_220.jpg` không được gán. Xe buýt ở `d19_084.jpg` và `d19_093.jpg` được bỏ qua. Box chỉ ôm phần nhìn thấy, không tính bóng đổ hoặc phản chiếu và phải cao ít nhất 16 px. Người ngồi trên xe đạp ở mép phải `d19_253.jpg` không thuộc `pedestrian`.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.710 | 0.776 | 0.844 | 0.809 | 0.912 | 0.407 | 0.810 |
| round0 | 20 | 0.758 | 0.816 | 0.789 | 0.802 | 0.905 | 0.561 | 0.810 |
| round1 | 35 | 0.791 | 0.764 | 0.900 | 0.827 | 0.930 | 0.624 | 0.820 |
| round2 | 50 | 0.837 | 0.786 | 0.900 | 0.839 | 0.931 | 0.704 | 0.877 |

Bảng trên lấy nguyên từ `results/summary.md`. AP50 được tính tại IoU 0,50, dùng dự đoán có confidence từ 0,001; Precision, Recall và F1 dùng ngưỡng confidence 0,25. Cả ba lớp đều có nhãn test nên mAP50 là trung bình AP50 của đủ ba lớp. CSV dự đoán và ảnh preview chỉ hiển thị các dự đoán từ 0,25.

Ba vòng đều chạy 50 epoch, ảnh 640 px, batch 8, `freeze=23`, AdamW, learning rate ban đầu 0,001 và seed huấn luyện 19. Tôi chạy tại máy với RTX 4060 8 GB, Python 3.12.10, PyTorch 2.11.0+cu128 và Ultralytics 8.4.215. Các tham số còn lại được giữ nguyên trong `tools/train.py` và lưu trong `metrics.json` của từng vòng.

`models/final.pt` là bản sao model của round2, lấy từ checkpoint cuối vòng. SHA-256 là `2f05da778fa689c2fdc82a6d3b21da3caa03827c29afd3ccaa76e0e149e0dcf2`. Tôi chạy lại toàn bộ phép đo trên 30 ảnh test bằng chính tệp này; AP50 từng lớp, mAP50, Precision, Recall, F1 và TP/FP/FN trùng hoàn toàn với `results/round2/metrics.json`.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và nhận xét |
|---|---:|---|---|
| round1 | 15/15 | 49 / 2 / 2 / 9 / 5 | `d19_093.jpg`: điểm bất định 0,8341; model gợi ý xe buýt là `truck` và thêm một box `truck` chồng lên xe bên trái. Tôi xóa hai box sai. Hình dáng lớn của xe buýt và phần xe sát mép ảnh là những yếu tố có thể gây nhầm. |
| round2 | 15/15 | 46 / 0 / 1 / 5 / 4 | `d19_133.jpg`: điểm bất định 0,5221; có hai box khi chấm điểm nhưng không có gợi ý cho xe tải thùng phía trước. Tôi thêm box `truck`; ngược sáng và bóng râm có thể làm giảm khả năng nhận diện. `d19_048.jpg` không có dự đoán, nhận điểm mặc định 0,5000 và được duyệt với 0 box. |

Các số box lấy từ `labels/round1.edits.json` và `labels/round2.edits.json`. Tôi duyệt hết cả hai danh sách, không dùng chế độ nộp một phần. Vòng 1 bổ sung pickup bị bỏ sót ở `d19_030.jpg`, xóa box trên rơ-moóc ở `d19_230.jpg` và đổi lớp van chở hàng ở `d19_086.jpg`. Vòng 2 bổ sung người bị bỏ sót ở `d19_008.jpg`, đổi van thân kín tại ảnh này sang `truck`, đồng thời xóa box trùng trên cùng một xe ở `d19_193.jpg`.

Model chấm điểm box bằng `1 − |2c − 1|`; điểm ảnh là tổng ba điểm box lớn nhất chia ba, thiếu box tính bằng 0. Ảnh không có box nhận 0,5. Danh sách được lọc khoảng cách thời gian dưới ba giây và ảnh gần trùng; tối đa hai ảnh không có dự đoán mỗi vòng. Tôi giữ nguyên danh sách model chọn và lưu cả `selections/round3.txt`, `prelabels/round3.xml` do round2 sinh ra.

## 4. Phân tích

So với baseline, round2 tăng mAP50 từ 0,7096 lên 0,8371, tương đương 12,75 điểm phần trăm. Hai bước bổ sung active learning tăng lần lượt 3,28 điểm từ round0 sang round1 và 4,59 điểm từ round1 sang round2.

| Lớp | AP50 baseline | AP50 round2 | Chênh lệch, điểm phần trăm | TP / FP / FN baseline | TP / FP / FN round2 |
|---|---:|---:|---:|---|---|
| car | 0,9119 | 0,9311 | +1,91 | 65 / 10 / 10 | 70 / 18 / 5 |
| truck | 0,4072 | 0,7036 | +29,63 | 6 / 9 / 2 | 6 / 2 / 2 |
| pedestrian | 0,8095 | 0,8766 | +6,71 | 5 / 3 / 2 | 5 / 2 / 2 |

`truck` cải thiện nhiều nhất, tăng 29,63 điểm AP50 và giảm FP từ 9 xuống 2 tại confidence 0,25. Việc sửa nhầm van, xe buýt và box chồng trong các vòng bổ sung phù hợp với mức giảm nhận nhầm này, nhưng thí nghiệm không tách riêng tác động của từng ảnh. `truck` vẫn có AP50 thấp nhất ở vòng cuối: 0,7036. Tập train chỉ có 13 box `truck`, còn test có 8 box; số mẫu ít và ranh giới hình dáng với pickup, van là các nguyên nhân có thể góp phần gây khó khăn.

`car` tăng ít nhất về AP50 vì baseline đã đạt 0,9119. Số FN giảm một nửa, từ 10 xuống 5, nhưng FP tăng từ 10 lên 18; precision riêng lớp này giảm từ 0,8667 xuống 0,7955. `pedestrian` tăng AP50 nhưng số TP vẫn là 5 và FN vẫn là 2 tại ngưỡng 0,25, nên chưa có bằng chứng về cải thiện recall tại ngưỡng đang xét.

Kết quả không tăng đồng đều ở mọi chỉ số. Round0 tăng mAP50 nhưng recall chung giảm từ 0,8444 xuống 0,7889. Round1 đưa recall lên 0,9000, đồng thời precision giảm xuống 0,7642. Round2 giữ recall 0,9000 và tăng precision lên 0,7864. Tổng TP/FP/FN ở round2 là 81/22/9, so với 76/22/14 của baseline: số bỏ sót giảm 5, tổng số nhận nhầm không đổi.

| Loại lỗi ở round2 | ID ảnh và bằng chứng | Giả thuyết từ ảnh |
|---|---|---|
| Bỏ sót | `d19_037.jpg`: pickup có nhãn `car` tại `(155, 125, 404, 210)` nhưng không có dự đoán khớp tại confidence ≥ 0,25 và IoU ≥ 0,50. | Xe xuất hiện ngang thân, kéo rơ-moóc; hình dáng và ngữ cảnh khác nhiều xe nhìn từ phía sau trong tập train. |
| Nhận nhầm đối tượng ngoài lớp | `d19_253.jpg`: box `pedestrian` confidence 0,6870 tại `(439,1; 123,9; 465,9; 182,4)` nằm trên người đang ngồi trên xe đạp ở mép phải. Đối tượng này bị loại theo quy tắc gán nhãn. | Kiến thức lớp `person` từ COCO có thể khiến model tiếp tục nhận diện người đi xe đạp là `pedestrian`. |
| Nhầm lớp | `d19_024.jpg`: xe có nhãn `truck` tại `(39, 145, 83, 173)` được dự đoán `car`, confidence 0,5666, box gần trùng vị trí. | Góc nhìn phía trước làm khó phân biệt van chở hàng thân kín với xe chở người. Lỗi này đồng thời tạo một FP của `car` và một FN của `truck`. |

Các ví dụ được đối chiếu với ảnh gốc, `labels/test.xml` và `results/round2/test_predictions.csv`. Bỏ sót ở ngưỡng 0,25 không đồng nghĩa model hoàn toàn không có dự đoán yếu hơn; AP50 vẫn sử dụng các dự đoán dưới ngưỡng này.

Ảnh vòng 0 được chọn theo đoạn ghi và có 4/20 ảnh không có box. Vòng 1 chọn theo bất định, có 0/15 ảnh không có box sau duyệt và tập trung hơn vào xe đỗ, giao lộ, vật che nhau, nhầm lớp. Vòng 2 có 1/15 ảnh không có box sau duyệt, bổ sung cả trường hợp model không đưa ra dự đoán. Số box trung bình trên ảnh lần lượt là 2,05 ở round0, 4,13 ở round1 và 3,47 ở round2. Chọn theo bất định đã đưa thêm các ảnh cần sửa nhãn vào tập train; tuy nhiên chưa có nhóm chọn ngẫu nhiên với cùng ngân sách 50 ảnh để xác định mức lợi ích riêng của cách chọn này.

## 5. Giới hạn

Test chỉ có 30 ảnh từ ba đoạn ghi. Các ảnh cùng đoạn có chung đường phố, ánh sáng và bối cảnh nên không thể coi là 30 quan sát hoàn toàn độc lập. Pool và test tách theo đoạn ghi giúp tránh dùng cùng ảnh để train và đánh giá, nhưng chưa chứng minh model hoạt động tương đương ở đô thị khác, ban đêm, trời mưa hoặc góc camera khác.

Test lệch lớp: `car` chiếm 75/90 box, trong khi `truck` chỉ có 8 và `pedestrian` có 7. Một TP thay đổi làm recall của `truck` biến động 12,5 điểm phần trăm và của `pedestrian` biến động khoảng 14,29 điểm. mAP50 cho ba lớp trọng số ngang nhau, còn precision và recall chung tính theo tổng số box; vì vậy các chỉ số có thể biến động khác chiều.

Nhãn được kiểm trực tiếp nhưng chưa có một người gán nhãn độc lập để đo độ đồng thuận. Các vật sát ngưỡng 16 px, bị che hoặc ở vùng tối có thể gây sai khác khi gán box và phân lớp. Những FP được thống kê là không khớp với bản nhãn test đã chốt, không đủ để khẳng định mọi trường hợp đều là một vật không tồn tại trong ảnh. Tôi giữ nguyên test sau khi xem kết quả để bảo toàn phép so sánh.

Mỗi cấu hình chỉ chạy một seed huấn luyện, không có khoảng tin cậy hoặc thử nghiệm lặp. Dữ liệu tăng đồng thời với việc sửa nhãn và chọn ảnh bất định, nên chưa tách được tác động của từng yếu tố. Tôi dùng cùng cấu hình ở cả ba vòng và không tối ưu tham số theo điểm test.

Tôi dừng sau round2 vì đã hoàn thành hai vòng active learning bắt buộc, duyệt đủ 50 ảnh train và lưu model của vòng cuối. Model vẫn chọn được 15 ảnh cho round3; việc dừng không phải do hết ảnh có thể chọn. Nếu có thêm hai giờ, tôi sẽ ưu tiên thực hiện nhánh đối chứng chọn ngẫu nhiên với cùng ngân sách nhãn, cùng weight và cấu hình; đồng thời bổ sung kiểm tra độc lập cho các trường hợp van/pickup và người bị che. Bản test đã chốt của thí nghiệm này vẫn được giữ nguyên.
