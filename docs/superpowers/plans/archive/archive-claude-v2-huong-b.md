# PoseBalance v2 — Design Doc (Hướng B)

Slug: posebalance-v2-hump-cascade · Trạng thái: draft, chờ duyệt · Ngày: 2026-12-09 · Nhóm: 3 sinh viên, 10 tuần

> Mọi con số hiệu năng của hệ thống chưa được đo. Mục nào chưa kiểm chứng trực tiếp được ghi UNVERIFIED.

## 1. Câu hỏi nghiên cứu

**RQ chính (có thể bị bác bỏ).** Từ video webcam RGB đơn, một chỉ số bất đối xứng mặt lưng khi cúi gập (BHD-proxy, đại lượng thay thế cho góc xoay thân ATR) có (a) độ lặp lại giữa hai lần chụp đạt ICC ≥ 0,75 và (b) độ đồng thuận chấp nhận được với ATR đo bằng inclinometer smartphone (phân tích Bland–Altman) trên nhóm khoảng 13 người (3 thành viên + khoảng 10 bạn bè) hay không? Vì cỡ mẫu nhỏ, ICC và Bland–Altman được báo cáo kèm khoảng tin cậy 95%. Nếu không đạt tại Gate D (tuần 4), hệ thống tụt về Hướng A (dáng đi + tư thế tĩnh) và không báo cáo khả năng đo gù sườn.

**RQ phụ**

- RQ1: Lệch miền từ ViTPose (lúc huấn luyện) sang extractor webcam (lúc triển khai) làm giảm Macro-F1 của bộ phân loại dáng đi bao nhiêu, và huấn luyện với nhiễu/dropout keypoint bù lại được bao nhiêu?
- RQ2: Cơ chế từ chối trả lời (selective prediction) có cải thiện Macro-F1 (Tab 1), MAE Cobb (Tab 2) và F1 phân loại rep đúng/sai (Tab 3) theo độ phủ không (đường risk–coverage)?
- RQ3 (kỹ thuật): Thẻ đối chiếu Tab 1 ↔ Tab 2 có ghi nhận và hiển thị đúng sự đồng thuận/mâu thuẫn cho người có cả hai kết quả không? Chỉ báo hoạt động đúng, không báo độ chính xác lâm sàng.

## 2. Bối cảnh (ngắn)

- Gù sườn khi cúi gập (rib hump) là dấu hiệu xoay đốt sống. Scoliometer đo góc xoay thân (ATR); ngưỡng chuyển chụp X-quang thường là 5–7°. Theo AAFP 2020, ở 7° độ nhạy khoảng 83% và độ đặc hiệu khoảng 87% cho Cobb > 10°; ở 5° độ nhạy 100% nhưng độ đặc hiệu 47%.
- Tài liệu USPSTF 2018: ghép 3 phép thử (cúi gập, scoliometer, Moiré) đạt độ nhạy 93,8% và độ đặc hiệu 99,2% (số liệu từ các chương trình sàng lọc cũ; chỉ dùng làm động lực).
- Đo bề mặt lưng 3D (Kinect, camera time-of-flight, quét smartphone 3D) đã có nghiên cứu lâm sàng; webcam RGB đơn chưa thấy bằng chứng tương đương (UNVERIFIED).
- Khoảng trống: không có dữ liệu cặp (lưng + X-quang) công khai; các bộ dữ liệu thường khác thời điểm và tư thế (PLOS ONE 2026).
- Dáng đi: Scoliosis1K-Pose + DRF (MICCAI 2025) là baseline pose có số liệu công bố (Acc 86,0; Macro-F1 80,8). ScoliGaitX (WACV 2026) dùng silhouette + optical flow nên chỉ trích dẫn ở Related Work.

## 3. Phương pháp

**M0 — Lõi thị giác.** MediaPipe vs RTMPose-t/s (COCO-17) + One-Euro Filter. Chạy hai lượt: lượt 1 trực tiếp (mục tiêu < 35 ms/khung, UNVERIFIED cho tới khi đo trên laptop 4 nhân thật) để vẽ khung xương và đếm rep; lượt 2 sau khi quay xong (chính xác hơn, cho phép vài giây) để chấm điểm và đo gù sườn.

**M1 — Tab 1: Kiểm tra tư thế và sàng lọc dáng đi**

- a) Tư thế tĩnh (hình học, đơn vị tỉ lệ/độ, không dùng cm): chênh lệch vai, chênh lệch hông, nghiêng thân; căn chỉnh tai–vai–hông từ bên hông thay cho bài thử tường.
- b) Gù sườn (lõi Hướng B): quay lưng, cúi gập. Ở lượt 2, ước lượng độ sâu tương đối của lưng bằng một mô hình depth nhỏ dạng ONNX (ứng viên: Depth Anything V2-small, giấy phép UNVERIFIED), chuẩn hóa tỉ lệ theo độ rộng vai từ pose, rồi tính chênh lệch độ cao trái–phải hai bên đường giữa lưng → BHD-proxy. Cúi gập tư thế ngồi được đo cùng phép đo để so sánh với tư thế đứng (lọc trường hợp lệch chân). Mô hình depth là mô-đun tiền huấn luyện sẵn, không tính vào 3 mô hình tự huấn luyện, nhưng phải đo RAM/độ trễ.
- c) Dáng đi (DL #1): DRF vs CTR-GCN-lite vs ST-GCN-lite trên Scoliosis1K-Pose (Gate A).

**M2 — Tab 2: X-quang (DL #2).** HRNet-W18 vs RTMPose-s/m, YOLO11n-Pose chỉ làm baseline (Gate C). Cobb tính từ 68 landmark bằng công thức hình học, không hồi quy trực tiếp. Che viền ảnh và cổng chặn phim ngực làm bằng rule (confidence/số landmark), không thêm mô hình. Đường chính là tải tệp ảnh gốc (cùng miền dữ liệu huấn luyện); chụp lại màn hình là đường phụ và mô hình phải từ chối khi chất lượng kém.

**M3 — Tab 3: Huấn luyện bài tập (DL #3).** Calibrator nhân quả nhỏ (Residual MLP / 1D-CNN / TCN / GRU nhỏ, không Transformer) học phần dư góc 2D → 3D mocap trên REHAB24-6. Đầu vào 2D lấy từ chính extractor đã chọn ở Gate B chạy trên video MP4 (không dùng 2d\_joints có sẵn) để huấn luyện và triển khai cùng miền. Đánh giá LOSO + cross-view, kèm chỉ số hạ nguồn: F1 phân loại rep đúng/sai có và không có calibrator. Giao diện: 4 bài đứng làm demo (Arm V-W, Arm Abduction, Squat, Leg Lunge); avatar 3D dựng từ mocap REHAB24-6.

**M4 — Đối chiếu và từ chối.** Hồ sơ SpineProfile lưu cục bộ. Thẻ đối chiếu Tab 1 ↔ Tab 2 cho người có cả hai kết quả, giải thích nguyên nhân khả dĩ khi mâu thuẫn. Lớp chất lượng dùng chung: ảnh/pose kém thì trả 'Hãy chụp lại' kèm hướng dẫn cụ thể thay vì đoán. Báo cáo PDF tiếng Việt bằng template xác định, không dùng LLM.

**Các cổng quyết định (chốt tiêu chí trước khi thấy kết quả)**

| Gate | So sánh / câu hỏi | Quy tắc quyết định |
| --- | --- | --- |
| A | DRF vs CTR-GCN-lite vs ST-GCN-lite | Cùng split, cùng seed. Macro-F1, recall lớp Neutral, độ trễ ONNX. Chỉ đổi khỏi DRF nếu thắng rõ rệt và nhẹ hơn |
| B | MediaPipe vs RTMPose-t/s | FPS đầu–cuối trên laptop thật, độ lệch PAV trên tình nguyện viên, mức sụt Macro-F1 khi nhiễu |
| C | HRNet-W18 vs RTMPose-s/m (+ YOLO11n baseline) | NME 68 điểm, MAE Cobb, SMAPE trên holdout nội bộ, độ trễ ONNX CPU |
| D | Đo gù sườn bằng webcam | ICC ≥ 0,75 giữa 2 lần chụp và Bland–Altman với inclinometer (n ≈ 13, báo kèm khoảng tin cậy 95%); không đạt → bỏ mô-đun, chạy Hướng A |

## 4. Dữ liệu

- **Scoliosis1K-Pose (trên đĩa):** 1.493 chuỗi, mỗi chuỗi 300 khung COCO-17 từ ViTPose; thư mục 493 positive / 200 neutral / 800 negative. Chưa có file split 745/748, phải lấy từ OpenGait và kiểm tra subject-disjointness. Chỉ có silhouette và pose, không có RGB. Thỏa thuận cấm phân phối lại; trích hơn 10 khung hay một đoạn clip trong ấn phẩm cần duyệt bằng văn bản.
- **AASCE 2019 (trên đĩa):** 481 ảnh có nhãn 68 landmark + 3 góc Cobb. Không có 128 ảnh val có nhãn, nên dùng holdout nội bộ (\~96 ảnh, gom theo mã bệnh nhân); kết quả không so sánh trực tiếp với benchmark công bố. 1 điểm vượt biên (landmark 65). Zenodo 4413665 dùng audit nhãn (giấy phép UNVERIFIED).
- **REHAB24-6 (trên đĩa):** 65 bản ghi, 2 camera RGB + mocap; Segmentation.csv 1.072 rep (568 đúng / 504 sai); 15 rep mocap\_erroneous phải mask; cần xác minh hướng Camera18-transposed và ánh xạ 26 khớp → COCO-17. Số người (10) và giấy phép: UNVERIFIED.
- **Nhóm địa phương:** khoảng 13 người (3 thành viên + khoảng 10 bạn bè), có phiếu thông tin và đồng ý ngắn, ẩn danh khuôn mặt, không X-quang. Hai phiên × ba lần chụp mỗi người; tham chiếu ATR bằng ứng dụng inclinometer smartphone.
- **Cần kiểm tra thêm (UNVERIFIED):** PCdare (mã công khai ước lượng Cobb từ hình dạng lưng), kho dữ liệu HKU cho nghiên cứu máy quét bề mặt cột sống, Scoliosis5K (có RGB nếu công bố), bộ X-quang Fraiwan (nhãn phân loại, không có landmark). Roboflow (X-quang Sconet, ảnh lưng đứng, ảnh nhìn nghiêng): nguồn và sự đồng ý của người trong ảnh chưa rõ, chỉ dùng cục bộ làm tập thử độ bền hoặc khám phá, không trộn vào đánh giá, không đăng ảnh trong luận văn; phải kiểm tra sơ đồ điểm và trùng lặp với AASCE trước.

## 5. Đầu ra

☒ Luận văn tốt nghiệp + sản phẩm demo · ☐ Bài báo hội thảo (chỉ nếu Gate D đạt) · ☐ Khác

## 6. Kết quả kỳ vọng

**Dương:** Gate D đạt → có đóng góp: đo gù sườn từ webcam RGB đơn kèm độ lặp lại và độ đồng thuận có báo cáo; Gate A/B định lượng được lệch miền pose và cách bù; đường risk–coverage cho thấy lợi ích của việc từ chối.

**Null:** Gate D không đạt → báo cáo âm tính nêu rõ điều kiện webcam không đo được; hệ thống vẫn hoàn chỉnh ở Hướng A. Mỗi tab chỉ được báo cáo độ chính xác theo nhãn của chính nó (Tab 1 theo Scoliosis1K, Tab 2 theo AASCE, Tab 3 theo REHAB24-6).

## 7. Rủi ro đạo đức và phương pháp

- Scoliosis1K gồm dữ liệu thanh thiếu niên; tuân thủ điều khoản thỏa thuận, không công bố khung hình gốc.
- Dữ liệu tình nguyện viên là dữ liệu sức khỏe: cần xác nhận quy định bảo vệ dữ liệu và phê duyệt đạo đức với trường (UNVERIFIED).
- Nhóm khoảng 13 người khỏe mạnh có khoảng tin cậy rộng và chỉ cho thấy độ chính xác ở vùng góc nhỏ, không chứng minh độ nhạy với người bị vẹo. Không tuyên bố hiệu lực lâm sàng.
- Độ sâu đơn mắt chỉ là tương đối; quần áo, ánh sáng, khoảng cách và tư thế cúi ảnh hưởng đo lường. Phải cố định giao thức quay.
- Chưa có dữ liệu cặp lưng + X-quang: không thể báo độ chính xác của đối chiếu Tab 1 ↔ Tab 2.
- Ảnh X-quang chụp lại từ màn hình chưa được kiểm chứng; AASCE là ảnh EOS nên có lệch miền.
- Nhãn Neutral ở vùng biên (\~10°) nhiễu; keypoint là pseudo-label của ViTPose. Tỉ lệ lớp 1:1:8 của paper không khớp số trên đĩa, phải tính lại từ file split chính thức trước khi chọn class weight.
- Giới hạn tài nguyên: laptop 4 nhân logic, 7,71 GB RAM; độ trễ theo khung (extractor) và thời gian theo clip (phân loại dáng đi) phải đo riêng.

## 8. Khả thi

Mỗi thành viên phụ trách một mô hình: A — Tab 1 dáng đi, B — Tab 2 X-quang, C — Tab 3 calibrator; mô-đun gù sườn và lõi thị giác chia sẻ, giao theo kế hoạch. Huấn luyện trên Colab/Kaggle T4, suy luận cục bộ qua ONNX Runtime. Rủi ro chính là Gate D; đã có kill rule và đường lui sang Hướng A.

## 9. Ngoài phạm vi (không nghiên cứu)

Chẩn đoán và điều trị; dự báo tiến triển; ước lượng Cobb từ hình dạng lưng (không có dữ liệu cặp); biến dạng mặt phẳng dọc; LLM sinh lời khuyên; OCR xóa thông tin cá nhân; các bài cat-cow, bird-dog, wall angel (REHAB24-6 không có nhãn); đo bằng cm.

## 10. Nguyên tắc sản phẩm đã chốt

- AI-first: không có ô tự khai; mọi phép kiểm tra là phép đo tự động hoặc bị bỏ.
- Tối giản: một màu nhấn, trạng thái bằng kiểu chữ chứ không bằng màu đỏ/vàng; mỗi kết quả có một dòng chứng cứ có số liệu đã kiểm chứng, bấm để mở rộng.
- Tự tin nhưng trung thực: không dùng chữ 'thăm dò'; thay bằng con số kiểm thử thật. Giữ một dòng nhỏ cố định: 'Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng'.
- Ngưỡng Cobb chỉ để gợi ý chuyển khám (khoảng 20° và 40° theo AAFP, nguồn cần dẫn trong báo cáo), không khóa cứng bài tập; Tab 3 tự chọn bộ bài đối xứng khi có kết quả Tab 2.
- Khi chất lượng ảnh/pose kém: 'Hãy chụp lại' kèm hướng dẫn cụ thể, không đoán.

## 11. Việc tiếp theo

Sau khi duyệt: chuyển sang writing-research-plan để lập kế hoạch 10 tuần kèm phân công và tiêu chí đo cho từng gate. Việc cần làm ngay: lấy split 745/748 từ OpenGait; đo Gate B trên laptop thật; xin ý kiến giảng viên về phê duyệt đạo đức; chốt giao thức quay Gate D; soạn phiếu thông tin và đồng ý ngắn cho khoảng 10 bạn tham gia.
