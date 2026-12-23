"""Curated Vietnamese spine health knowledge & research briefs for PoseBalance Portal."""
from __future__ import annotations

from typing import Any, Literal, TypedDict

CURATED_ARTICLES: list[dict[str, Any]] = [
    {
        "id": "tam-quan-trong-cot-song",
        "category": "Kiến thức nền",
        "title": "Một ngày ngồi giảng đường 8 tiếng: Cột sống đang nâng đỡ hơi thở bạn thế nào?",
        "summary": (
            "Từ chiếc ba lô đeo lệch một quai đến cảm giác hụt hơi cuối buổi học: câu chuyện về cách trục cột sống cân bằng "
            "giữ lồng ngực thông thoáng và độ tỉnh táo bền bỉ cho học sinh – sinh viên."
        ),
        "read_time_min": 6,
        "updated_at": "2026-12-15",
        "source_label": "MedlinePlus (NIH Hoa Kỳ)",
        "source_url": "https://medlineplus.gov/scoliosis.html",
        "source_url_label": "Nguồn tham khảo chính thống: MedlinePlus (NIH Hoa Kỳ) ↗",
        "image_url": "/assets/photo_student_posture_standing.webp?v=hud12",
        "key_takeaways": [
            "Cột sống nâng đỡ hộp sọ, mở khung sườn cho phổi giãn nở và bảo vệ tủy sống suốt 8–12 giờ học mỗi ngày.",
            "Đa số cong vẹo cột sống tự phát ở tuổi dậy thì (AIS) diễn tiến âm thầm không đau, nên quan sát sớm rất quan trọng.",
            "Cân bằng vai – hông khi đứng, chia đều tải trọng ba lô và nghỉ đổi tư thế mỗi 45 phút giúp giảm quá tải cơ cạnh sống.",
            "Theo dõi bằng tỷ lệ cân đối thân mình hoặc góc nghiêng (độ), kết hợp khám chuyên khoa khi có dấu hiệu lệch trục.",
        ],
        "sections": [
            {
                "heading": "1. Câu chuyện 4 giờ chiều ở thư viện: Vì sao vai nặng và hơi thở ngắn dần?",
                "body": (
                    "Minh — sinh viên năm hai ngành công nghệ — từng nghĩ cảm giác uể oải mỗi cuối buổi học nhóm chỉ do thiếu ngủ. "
                    "Cho tới một buổi chiều, khi ngồi gù lưng hơn ba tiếng liên tục trước laptop với chiếc ba lô đeo một quai vẫn đặt cạnh ghế, "
                    "cậu nhận ra hai bả vai mình mỏi rã rời và lồng ngực bị bó hẹp khiến nhịp thở nông hẳn lại. Khi đường cong sinh lý của cột sống được giữ cân đối, "
                    "khung sườn có không gian giãn nở tự nhiên để hít thở sâu, giúp máu giàu oxy lên não ổn định hơn và giữ sức bền suốt cả ngày dài."
                ),
            },
            {
                "heading": "2. Vì sao tuổi học sinh – sinh viên là giai đoạn cần để tâm nhất?",
                "body": (
                    "Giai đoạn dậy thì và những năm đầu đại học chứng kiến sự thay đổi nhanh về chiều cao lẫn khối lượng ngồi học tĩnh tại. "
                    "Vẹo cột sống tự phát ở thanh thiếu niên thường không gây cơn đau rõ rệt ở mức độ nhẹ, khiến nhiều bạn chủ quan bỏ qua "
                    "cho đến khi thấy rõ một bên vai cao hơn, nếp eo hai bên không đều hoặc áo mặc hay bị xô lệch về một phía."
                ),
            },
            {
                "heading": "3. Bốn thói quen nhỏ hằng ngày giúp nâng niu cột sống tự nhiên",
                "image_url": "/assets/photo_park_stretch_break.webp",
                "image_caption": "Vươn vai mở ngực nhẹ nhàng giữa giờ học ngoài trời giúp giải tỏa căng cơ vai – gáy và giữ nhịp thở sâu.",
                "body": (
                    "Thứ nhất, luôn đeo ba lô bằng cả hai quai với dây ôm sát lưng thay vì khoác lệch một bên vai. Thứ hai, kê màn hình laptop ngang tầm mắt "
                    "để cổ không phải gập về trước kéo dài. Thứ ba, đứng lên vươn vai nhẹ nhàng sau mỗi tiết học 45–50 phút. Thứ tư, ưu tiên vận động toàn thân cân đối hai tay hai chân "
                    "để nhóm cơ dựng sống hai bên phát triển đồng đều."
                ),
            },
            {
                "heading": "4. Khi nào nên chủ động kiểm tra và gặp bác sĩ chuyên khoa?",
                "body": (
                    "Nếu bạn hoặc gia đình nhận thấy hai xương bả vai nhô lệch khi đứng thẳng, nếp hông một bên hõm sâu hơn hoặc lưng gồ lệch một phía khi cúi gập người, "
                    "hãy đặt lịch khám tại Chuyên khoa Chấn thương Chỉnh hình hoặc Phục hồi chức năng. Việc kiểm tra sớm giúp phân biệt rõ thói quen tư thế xấu có thể tự điều chỉnh "
                    "với tình trạng cong vẹo cấu trúc cần theo dõi y khoa."
                ),
            },
        ],
    },
    {
        "id": "5-sai-lam-cong-dong-viet-nam",
        "category": "Khảo sát cộng đồng",
        "title": "5 sai lầm phổ biến khi tự kiểm tra cột sống và tập theo video trên mạng",
        "summary": (
            "Xem video tự vặn lưng ở nhà, nhờ cộng đồng đoán ảnh lưng qua mắt thường hay đăng nguyên phim X-Quang lên mạng "
            "đều tiềm ẩn nhiều rủi ro sức khỏe và quyền riêng tư."
        ),
        "read_time_min": 6,
        "updated_at": "2026-12-14",
        "source_label": "Scoliosis Support & Research (SSR)",
        "source_url": "https://ssr.org.uk/",
        "source_url_label": "Nguồn tham khảo cộng đồng: Scoliosis Support & Research (SSR) ↗",
        "image_url": "/assets/photo_student_phone_twist.webp",
        "key_takeaways": [
            "Nhìn ảnh chụp lưng bằng mắt thường dễ bị đánh lừa bởi góc cầm điện thoại và khoảng cách đứng lệch.",
            "Tự bẻ lưng hay tập các động tác Yoga vặn xoắn sâu theo video ngắn trên mạng có thể làm căng đau khớp đốt sống.",
            "Đăng phim X-Quang chưa che 4 viền dễ làm lộ họ tên, ngày sinh và mã hồ sơ bệnh án cá nhân.",
            "Không dùng phim chụp phổi (CHEST) thay cho phim toàn trục và luôn kiểm tra đúng chiều Trái – Phải giải phẫu.",
        ],
        "sections": [
            {
                "heading": "1. 11 giờ đêm trong phòng trọ: Mở video ngắn rồi tự vặn lưng mong nghe tiếng 'rắc'",
                "body": (
                    "Sau buổi học tối, Nam nhìn vào gương phòng trọ thấy cổ áo lệch nhẹ sang một bên liền tìm video hướng dẫn kéo giãn trên điện thoại. "
                    "Ngồi ngay xuống tấm thảm mỏng, cậu vừa liếc màn hình vừa cố dùng tay kéo vặn mạnh eo về phía sau với hy vọng 'nắn cho thẳng ngay tại chỗ'. "
                    "Đây là phản xạ cực kỳ phổ biến qua khảo sát cộng đồng người trẻ: thực tế, nếu cột sống đang có độ cong cấu trúc, "
                    "lực xoắn cưỡng bức rất dễ gây quá tải dây chằng, chèn ép vùng thắt lưng và làm mất cân bằng nhóm cơ nâng đỡ."
                ),
            },
            {
                "heading": "2. Chụp ảnh sau lưng đăng diễn đàn nhờ 'nhìn hộ bằng mắt thường'",
                "body": (
                    "Chỉ cần người chụp đặt điện thoại hơi chếch góc hoặc người đứng dồn trọng tâm sang một chân, bức ảnh sẽ tạo cảm giác vai hoặc hông lệch hơn thực tế. "
                    "Ngoài ra, ảnh tĩnh từ phía sau dễ bị áo rộng che khuất nếp eo. Khi đánh giá trực quan, cần giữ tư thế đứng tự nhiên cân bằng hai bàn chân "
                    "và dùng tỷ lệ chuẩn hóa theo thân mình hoặc góc nghiêng (độ), tuyệt đối không ước lượng bằng mắt hay suy diễn đơn vị vật lý qua ảnh."
                ),
            },
            {
                "heading": "3. Quên che thông tin cá nhân (PII) trên ảnh phim X-Quang",
                "body": (
                    "Ở bốn góc phim X-Quang thường in rõ họ tên đầy đủ, năm sinh, giới tính và mã bệnh viện. Việc đăng nguyên ảnh chưa che viền lên hội nhóm công khai "
                    "khiến dữ liệu y tế nhạy cảm tồn tại lâu dài trên internet. Trước khi lưu giữ hoặc trao đổi chuyên môn, bạn luôn phải che kín các dải thông tin nhận diện ở viền phim."
                ),
            },
            {
                "heading": "4. Dùng nhầm phim chụp phổi (CHEST) và đọc ngược bên Lồi Trái – Phải",
                "body": (
                    "Nhiều bạn mang phim chụp phổi định kỳ ở trường để nhờ đo góc Cobb dù phim này cắt mất phần thắt lưng dưới (L1–L5), dẫn đến nhận định thiếu chính xác. "
                    "Bên cạnh đó, ký hiệu chữ L trên phim chụp thẳng AP nằm phía tay phải người nhìn khiến nhiều người hiểu ngược hoàn toàn bên lồi và bên lõm. "
                    "Nếu nghi ngờ bất thường, bước an toàn nhất luôn là gặp trực tiếp bác sĩ Chấn thương Chỉnh hình."
                ),
            },
        ],
    },
    {
        "id": "pickleball-the-thao-cot-song",
        "category": "Thể thao & Cột sống",
        "title": "Những tư thế không ngờ tới dễ gây hại cột sống khi chơi Pickleball",
        "summary": (
            "Cúi gập người với bóng thấp kết hợp xoay hông đột ngột trên sân Pickleball có thể tạo lực xé lớn lên vùng thắt lưng "
            "nếu học sinh – sinh viên bỏ qua bước khởi động và hạ trọng tâm đúng kỹ thuật."
        ),
        "read_time_min": 6,
        "updated_at": "2026-12-12",
        "source_label": "Harvard Health & Chỉnh hình Thể thao",
        "source_url": "https://www.health.harvard.edu/staying-healthy/preserving-your-back-while-playing-sports",
        "source_url_label": "Nguồn tham khảo bảo vệ lưng khi chơi thể thao (Harvard Health) ↗",
        "image_url": "/assets/photo_pickleball_posture.webp",
        "key_takeaways": [
            "Tư thế nguy cơ cao nhất là khóa cứng đầu gối rồi gập tròn lưng vươn vợt cứu bóng thấp kết hợp xoay vặn gấp.",
            "Cầm vợt thuận một tay liên tục suốt 2–3 giờ dễ tạo chênh lệch mỏi cơ lưng và vai nếu không thả lỏng đều hai bên.",
            "Luôn khuỵu gối hạ thấp hông (split-step + squat nhẹ) để chân chịu tải thay cho thắt lưng khi đỡ bóng gần lưới.",
            "Dành 8–10 phút khởi động khớp hông, vai và cơ cốt lõi trước trận; ngưng chơi nếu thấy đau nhói thắt lưng hoặc tê chân.",
        ],
        "sections": [
            {
                "heading": "1. Pha cứu bóng 5 giờ chiều: Khi thắt lưng gánh thay cho đôi chân",
                "body": (
                    "Cuối giờ học chiều thứ Năm, trận Pickleball cùng nhóm bạn khoa kinh tế bước vào điểm quyết định. Thấy đối thủ bỏ nhỏ sát lưới, "
                    "Linh theo phản xạ lao bước dài chân trước, khóa thẳng gối sau rồi gập tròn lưng hết cỡ kèm động tác vặn hông gấp để vớt trái bóng sát mặt sân. "
                    "Khoảnh khắc tưởng như vô hại ấy lại dồn một lực xé lớn bất ngờ lên đĩa đệm thắt lưng, nhất là khi cơ hông chưa kịp hạ trọng tâm hỗ trợ."
                ),
            },
            {
                "heading": "2. Giao bóng ngửa lưng quá mức và đập bóng trên đầu mất trụ",
                "body": (
                    "Trong các cú smash hoặc cố với bóng bổng qua đầu khi chân chưa kịp di chuyển lùi, nhiều bạn trẻ có xu hướng ưỡn thắt lưng quá đà và ngả người sang một bên. "
                    "Lặp lại nhiều lần trong buổi chơi dễ gây kích ứng khớp nhỏ cạnh cột sống (facet joints) và căng cơ thắt lưng một bên rõ rệt vào sáng hôm sau."
                ),
            },
            {
                "heading": "3. Lệch tải cơ thể khi chơi thể thao một tay cường độ cao",
                "body": (
                    "Pickleball, cầu lông hay tennis đều là môn vận động ưu thế một tay cầm vợt. Với học sinh đang ở độ tuổi phát triển hoặc sinh viên vốn đã ngồi lệch nhiều giờ trên lớp, "
                    "việc đánh bóng liên tục một bên mà thiếu bài tập bổ trợ đối xứng cho tay không thuận và cơ bụng ngang (core) sẽ làm tình trạng mỏi lệch vai hông dễ nhận thấy hơn."
                ),
            },
            {
                "heading": "4. Bốn nguyên tắc vàng giúp học sinh – sinh viên chơi Pickleball an toàn",
                "body": (
                    "Thứ nhất, di chuyển bước chân nhỏ (footwork) áp sát bóng rồi gập hông – khuỵu gối nhẹ giữ lưng thẳng thay vì gù lưng với tay. "
                    "Thứ hai, dùng lực xoay từ khớp hông và bước chân trụ khi đánh thuận tay/trái tay, hạn chế chỉ vặn mỗi đoạn thắt lưng. "
                    "Thứ ba, khởi động đủ khớp hông, vai, cổ tay 8–10 phút trước khi vào sân và giãn cơ cân đối cả hai bên sau trận. "
                    "Thứ tư, nếu bạn đang theo dõi cong vẹo cột sống hoặc có đau lưng lan xuống mông đùi, hãy hỏi ý kiến bác sĩ về cường độ vận động phù hợp."
                ),
            },
        ],
    },
    {
        "id": "cobb-angle-and-film-scope",
        "category": "Hình ảnh học X-Quang",
        "title": "Góc Cobb là gì? Vì sao phim chụp phổi (CHEST) không thay thế phim toàn trục",
        "summary": (
            "Hiểu rõ các mốc tham khảo chuyển khám AAFP (<10°, 20°, >=40°), lý do bác sĩ cần nhìn đủ 17 đốt sống T1–L5 "
            "và giới hạn của phim chụp thiếu đoạn."
        ),
        "read_time_min": 5,
        "updated_at": "2026-12-10",
        "source_label": "Medical Image Analysis · AASCE",
        "source_url": "https://doi.org/10.1016/j.media.2019.101542",
        "source_url_label": "Kiểm chứng nghiên cứu chuẩn hóa góc Cobb (DOI [5]) ↗",
        "image_url": "/assets/visual_xray.webp",
        "key_takeaways": [
            "Góc Cobb đo độ nghiêng giữa đốt sống giới hạn trên và giới hạn dưới của đoạn cột sống cong trên phim chụp thẳng toàn trục.",
            "Phim toàn trục chuẩn cần thấy trọn 17 đốt sống ngực – thắt lưng từ T1 đến L5, không bị cắt mất đoạn dưới.",
            "Mốc 25–40 độ cần theo dõi chặt chẽ và có thể cân nhắc nẹp chỉnh hình; từ 40 độ trở lên cần can thiệp chuyên khoa sâu.",
            "Ảnh chụp lại phim qua màn hình điện thoại dễ lóa và biến dạng hình học, không thay thế việc bác sĩ đọc phim gốc.",
        ],
        "sections": [
            {
                "heading": "1. Bác sĩ đo góc Cobb trên phim X-Quang như thế nào?",
                "body": (
                    "Khi đánh giá phim chụp thẳng toàn trục (AP view), bác sĩ sẽ tìm ra hai đốt sống nghiêng nhiều nhất ở đầu trên và đầu dưới của đường cong, "
                    "kẻ đường song song với bờ trên của đốt trên và bờ dưới của đốt dưới rồi đo góc giao nhau giữa hai đường thẳng đó — gọi là góc Cobb. "
                    "Thường có ba vùng cần theo dõi tương ứng: ngực trên (PT), ngực chính (MT) và ngực – thắt lưng (TL/L)."
                ),
            },
            {
                "heading": "2. Ý nghĩa tham khảo của các ngưỡng góc Cobb trong theo dõi bảo tồn",
                "body": (
                    "Trong y văn chỉnh hình, độ cong dưới 10 độ thường chưa được xếp vào cong vẹo cột sống bệnh lý mà xem như biến thiên sinh lý nhẹ. "
                    "Khoảng 10–25 độ đa phần được theo dõi định kỳ kết hợp giữ tư thế sinh hoạt và vận động phù hợp. Khoảng 25–40 độ đòi hỏi thận trọng cao hơn rất nhiều "
                    "(đặc biệt ở học sinh còn tuổi tăng trưởng có thể được chỉ định nẹp chỉnh hình), còn mức từ 40 độ trở lên tuyệt đối không tự ý tập bẻ nắn tại nhà."
                ),
            },
            {
                "heading": "3. Vì sao phim chụp phổi (CHEST) hoặc phim tách rời từng đoạn dễ gây hiểu lầm?",
                "body": (
                    "Phim X-Quang tim phổi thông thường chỉ tập trung vào vùng lồng ngực phía trên nên thường cắt bỏ hoàn toàn đoạn cột sống thắt lưng từ L1 đến L5. "
                    "Nếu cố đo góc trên một đoạn phim bị cắt cụt, người xem có thể bỏ sót đường cong bù trừ chính nằm ở vùng thắt lưng hoặc nhầm một phần đường cong nhỏ thành toàn cảnh."
                ),
            },
            {
                "heading": "4. Chuẩn bị đúng khi đi chụp và đọc phim cùng bác sĩ",
                "body": (
                    "Nếu được bác sĩ chỉ định chụp kiểm tra cột sống, bạn hãy hỏi rõ về phim chụp thẳng toàn trục cột sống đứng tự nhiên. "
                    "Hãy lưu giữ bản phim kỹ thuật số gốc (hoặc phim in sạch) mang theo trong các lần tái khám để bác sĩ đối chiếu diễn tiến chính xác theo thời gian, "
                    "thay vì chỉ dựa vào ảnh chụp lại qua màn hình điện thoại vốn hay bị chói sáng và méo góc."
                ),
            },
        ],
    },
    {
        "id": "xray-privacy-pii-convexity",
        "category": "Quyền riêng tư X-Quang",
        "title": "Bảo vệ danh tính trên phim X-Quang và cách đọc đúng hướng Lồi Trái – Phải",
        "summary": (
            "Giữ kín họ tên, mã bệnh nhân trên phim y khoa và tránh nhầm ngược chiều chữ L – R "
            "khi xem phim thẳng AP cùng người thân."
        ),
        "read_time_min": 5,
        "updated_at": "2026-12-08",
        "source_label": "BoostNet · Chuẩn phim X-Quang AP",
        "source_url": "https://doi.org/10.1007/978-3-319-66182-7_15",
        "source_url_label": "Kiểm chứng chuẩn 68 mốc đốt sống (DOI [4]) ↗",
        "image_url": "/assets/visual_privacy_xray.webp",
        "key_takeaways": [
            "Thông tin cá nhân (họ tên, năm sinh, mã hồ sơ, bệnh viện) thường nằm ở 4 góc ngoài phim X-Quang.",
            "Luôn che kín mọi dải thông tin nhận diện trước khi lưu trữ trên máy chung hoặc hỏi ý kiến từ xa.",
            "Quy ước phim thẳng AP nhìn như bạn đang đứng đối diện người chụp: chữ L là bên trái cơ thể bệnh nhân (bên phải màn hình).",
            "Hướng lồi (Lồi Trái / Lồi Phải) được xác định theo chiều đỉnh đường cong vươn về bên nào so với trục trọng tâm CSVL.",
        ],
        "sections": [
            {
                "heading": "1. Rủi ro lộ thông tin bệnh án khi chụp ảnh phim gửi lên mạng",
                "body": (
                    "Không ít học sinh và phụ huynh khi vừa nhận phim X-Quang từ bệnh viện đã vội chụp nguyên tấm phim sáng bóng gửi thẳng vào các nhóm cộng đồng. "
                    "Ở góc trên bên trái hoặc bên phải tấm phim thường hiển thị rất rõ họ tên đầy đủ, ngày tháng năm sinh, mã bệnh án điện tử và tên cơ sở y tế. "
                    "Đây là dữ liệu riêng tư cá nhân cần được bảo mật tuyệt đối để tránh bị thu thập hoặc làm phiền về sau."
                ),
            },
            {
                "heading": "2. Thói quen che viền an toàn trước khi lưu trữ hoặc chia sẻ",
                "body": (
                    "Trước khi đưa bất kỳ tấm phim nào vào thư mục học tập hay trao đổi từ xa, bạn hãy chủ động cắt hoặc phủ đen toàn bộ dải chữ trắng ở cả 4 mép trên, dưới, trái, phải. "
                    "Chú ý kiểm tra thêm vùng gần xương sườn hoặc góc dưới xem bệnh viện có dán tem nhãn hay đóng dấu tên phụ hay không, đồng thời không giữ ảnh gốc chứa thông tin cá nhân trên thiết bị công cộng."
                ),
            },
            {
                "heading": "3. Giải mã quy ước L / R trên phim chụp thẳng AP để không đọc ngược",
                "body": (
                    "Khi cầm một tấm phim thẳng AP (tia đi từ trước ra sau), hãy tưởng tượng người chụp phim đang đứng đối diện thẳng với mắt bạn. "
                    "Vì thế, tay trái của người bệnh (được ký hiệu chữ L trên phim) sẽ nằm ở phía bên tay phải màn hình của người xem. "
                    "Nếu đường cong cột sống phình hướng về phía ký hiệu chữ L, đó là Lồi Trái; ngược lại nếu phình về phía đối diện (bên R), đó là Lồi Phải."
                ),
            },
            {
                "heading": "4. Vai trò của đường trục trọng tâm cột sống (CSVL)",
                "body": (
                    "Để không bị cảm giác thị giác đánh lừa trên phim hơi nghiêng, các nhà chuyên môn vẽ một đường thẳng đứng từ chính giữa xương cùng (giữa chậu) kéo thẳng lên trên gọi là đường CSVL. "
                    "Đốt sống nằm xa đường thẳng đứng này nhất chính là đốt sống đỉnh (apex), giúp xác định chính xác hướng lồi giải phẫu và vị trí vùng cong chủ đạo."
                ),
            },
        ],
    },
    {
        "id": "safe-movement-no-deep-twists",
        "category": "An toàn vận động",
        "title": "Nguyên tắc vận động đối xứng an toàn và khi nào cần gặp bác sĩ chuyên khoa",
        "summary": (
            "Phân biệt vận động đối xứng lành mạnh cho học sinh – sinh viên với các bài tập vặn xoắn rủi ro, "
            "cùng danh sách dấu hiệu cần ưu tiên thăm khám y khoa."
        ),
        "read_time_min": 6,
        "updated_at": "2026-12-05",
        "source_label": "REHAB24-6 · Phục hồi chức năng",
        "source_url": "https://doi.org/10.5281/zenodo.13305826",
        "source_url_label": "Kiểm chứng danh mục bài tập đối xứng REHAB24-6 (DOI [6]) ↗",
        "image_url": "/assets/photo_rehab_arm_vw.webp?v=hud13",
        "key_takeaways": [
            "Tập luyện nền tảng tại nhà nên ưu tiên chuyển động đối xứng chậm rãi, giữ trục thân ổn định và hít thở đều.",
            "Tuyệt đối tránh tự ý ép uốn cong một bên hoặc tập Yoga vặn xoắn sâu chưa qua đánh giá chỉnh hình.",
            "Cảm giác mỏi cơ cân đối nhẹ là bình thường; nhưng đau nhói cột sống, tê lan hoặc chóng mặt là tín hiệu phải dừng ngay.",
            "Chuyên khoa Chấn thương Chỉnh hình và Bệnh viện Phục hồi chức năng là nơi duy nhất đưa ra phác đồ điều trị chuẩn.",
        ],
        "sections": [
            {
                "heading": "1. Vì sao bài tập đối xứng, nhịp độ chậm luôn an toàn hơn cho người tự tập?",
                "image_url": "/assets/photo_park_arm_abduction.webp",
                "image_caption": "Bài tập dang tay ngang vai đối xứng (Arm Abduction) giữ trục cột sống trung lập, an toàn hơn các động tác vặn xoắn sâu.",
                "body": (
                    "Phần lớn người trẻ muốn cải thiện dáng đứng và sức bền lưng không cần những động tác uốn dẻo phức tạp. "
                    "Các bài tập nền tảng đối xứng hai bên — như giơ tay chữ V-W mở ngực, dang tay ngang vai cân bằng, đứng tấn Squat giữ lưng trung lập hay bước chân Lunge kiểm soát — "
                    "giúp đánh thức nhóm cơ giữ ổn định bả vai và khung chậu mà không tạo lực xé bất đối xứng lên đốt sống."
                ),
            },
            {
                "heading": "2. Tránh hai cạm bẫy: Yoga vặn xoắn sâu và nắn chỉnh truyền miệng",
                "body": (
                    "Không ít bạn trẻ tìm đến các lớp kéo giãn mạnh hoặc dịch vụ nắn bẻ khớp thiếu giấy phép chuyên môn với kỳ vọng cải thiện nhanh độ lệch vai sau vài buổi. "
                    "Khi chưa biết rõ mức góc Cobb hay tình trạng xoay đốt sống của bản thân, các lực vặn xoắn quá biên độ hoặc nắn kéo thô bạo có thể gây tổn thương phần mềm cạnh sống và làm tăng cơn đau."
                ),
            },
            {
                "heading": "3. Cách tự lắng nghe cơ thể theo ngưỡng an toàn trong buổi tập",
                "body": (
                    "Khi tập đúng kỹ thuật, nhịp độ cần chậm rãi và có kiểm soát thay vì dùng đà giật cục. "
                    "Nếu một bên vai luôn bị kéo cao hơn bên kia khi đưa tay lên, hãy giảm biên độ xuống mức hai tay vẫn giữ ngang bằng nhau. "
                    "Đặc biệt với người đã có hồ sơ xác nhận góc Cobb chạm mốc chuyển khám AAFP (từ 20° hoặc từ 40° cần khám sớm) cần tuân thủ sát dặn dò bác sĩ và tránh tự tập động tác vặn xoắn mạnh."
                ),
            },
            {
                "heading": "4. Dấu hiệu cờ đỏ cần đi khám Chấn thương Chỉnh hình sớm",
                "body": (
                    "Hãy sắp xếp đi khám trực tiếp tại bệnh viện có Chuyên khoa Chấn thương Chỉnh hình hoặc Phục hồi chức năng nếu bạn gặp bất kỳ dấu hiệu nào sau đây: "
                    "đau lưng kéo dài hơn 2 tuần, đau lan xuống mông hoặc tê chân, tức ngực khó thở khi gắng sức, hoặc hai bờ vai và đường eo lệch thấy rõ khi soi gương mỗi ngày."
                ),
            },
        ],
    },
]

CURATED_NEWS_FALLBACK: list[dict[str, Any]] = [
    {
        "id": "news-gait-biomarkers",
        "category": "Tin tức Cột sống · Dáng đi",
        "title": "Dấu ấn dáng đi (Gait Biomarkers) hỗ trợ sàng lọc vẹo cột sống không xâm lấn",
        "source": "Tạp chí MICCAI 2024–2025 (Tổng hợp tiếng Việt)",
        "published": "2026-12-15",
        "read_time_min": 3,
        "summary": "Nghiên cứu cho thấy chuyển động khung xương 2D khi đi bộ tự nhiên giúp phát hiện sớm bất đối xứng thân mình mà không cần chụp chiếu lặp lại.",
        "url": "https://doi.org/10.1007/978-3-031-72086-4_27",
        "source_url_label": "Xem bài báo khoa học gốc MICCAI (DOI [1]) ↗",
        "key_takeaways": [
            "Cách đi bộ hằng ngày mang nhiều tín hiệu về độ cân bằng hai vai, khung chậu và độ nghiêng thân mình.",
            "Sàng lọc bằng video khung xương 2D hoàn toàn không bức xạ, phù hợp để theo dõi định kỳ trước khi khám chuyên khoa.",
        ],
        "sections": [
            {
                "heading": "Tóm tắt dễ hiểu cho người đọc",
                "body": (
                    "Thay vì chỉ nhìn một tấm ảnh đứng yên, việc quan sát dáng đi 5–10 giây giúp nhận diện sự bù trừ động của vai và hông khi bước. "
                    "Hướng tiếp cận này được trình bày tại hội nghị MICCAI [1][2] như một kênh hỗ trợ sàng lọc sớm an toàn, hoàn toàn không thay thế khám bác sĩ."
                ),
            }
        ],
    },
    {
        "id": "news-xray-landmark-safety",
        "category": "Tin tức Cột sống · Hình ảnh học",
        "title": "Định vị 68 điểm mốc đốt sống và minh bạch hóa hướng lồi cột sống trên phim AP",
        "source": "Medical Image Analysis & MICCAI (Tổng hợp tiếng Việt)",
        "published": "2026-12-12",
        "read_time_min": 3,
        "summary": "Thay vì đưa ra một con số dự đoán đen, việc xác định rõ 68 góc đốt sống (17 đốt T1–L5) giúp bác sĩ đối chiếu trực tiếp hai đường đo góc Cobb.",
        "url": "https://doi.org/10.1016/j.media.2019.101542",
        "source_url_label": "Xem bài báo khoa học gốc Medical Image Analysis (DOI [5]) ↗",
        "key_takeaways": [
            "Giữ bước trung gian 68 điểm mốc trên 17 đốt sống giúp bác sĩ kiểm chứng lại được độ nghiêng từng thân đốt sống.",
            "Phim phải chụp toàn trục từ T1 đến L5 mới đủ cơ sở ước lượng góc Cobb đầy đủ và xác định Lồi Trái – Phải.",
        ],
        "sections": [
            {
                "heading": "Vì sao không nên tin vào một con số đo hộp đen?",
                "body": (
                    "Trong y khoa, bác sĩ luôn cần thấy rõ hai đường thẳng qua bờ trên đốt sống giới hạn trên và bờ dưới đốt sống giới hạn dưới. "
                    "Việc dựng lại 68 góc của 17 đốt sống theo chuẩn AASCE [4][5] đảm bảo mọi kết quả ước lượng đều hiển thị minh bạch trên phim để bác sĩ kiểm tra."
                ),
            }
        ],
    },
    {
        "id": "news-rehab-telemetry",
        "category": "Tin tức Cột sống · Phục hồi",
        "title": "Chuẩn hóa theo dõi bài tập phục hồi cột sống đối xứng từ dữ liệu chuẩn 3D",
        "source": "SISAP 2024 · REHAB24-6 (Tổng hợp tiếng Việt)",
        "published": "2026-12-09",
        "read_time_min": 3,
        "summary": "Bộ dữ liệu đa góc quay kết hợp chuẩn chuyển động 3D giúp đánh giá khách quan độ mở vai, khuỷu, hông và tốc độ từng nhịp khi tập tại nhà.",
        "url": "https://doi.org/10.5281/zenodo.13305826",
        "source_url_label": "Xem tài liệu gốc REHAB24-6 tại Zenodo (DOI [6]) ↗",
        "key_takeaways": [
            "6 bài tập nền tảng trong REHAB24-6 ưu tiên vận động đối xứng có kiểm soát, không yêu cầu động tác vặn xoắn cực đại.",
            "Camera 2D chỉ đo các góc quan sát được trong mặt phẳng, không suy đoán độ xoay trục 3D sâu.",
        ],
        "sections": [
            {
                "heading": "Ý nghĩa với việc tự tập luyện an toàn tại nhà",
                "body": (
                    "Nhờ đối chiếu góc 2D từ webcam với chuẩn đo phòng lab 3D MoCap [6], người tập nhận được phản hồi trực quan khi vai bị lệch cao hoặc tập quá nhanh dùng đà. "
                    "Với góc Cobb ước lượng chạm mốc chuyển khám AAFP (≥ 20° hoặc ≥ 40°), hệ thống hiển thị phân vị lỗi p90 |AE| (lưu ý có thể lệch một bậc AAFP, lệch ≥ 2 bậc 2/97 ca) để người dùng chủ động khám chuyên khoa Chấn thương Chỉnh hình thay vì tự khóa bằng AI."
                ),
            }
        ],
    },
    {
        "id": "news-patient-education",
        "category": "Tin tức Cột sống · Cộng đồng",
        "title": "Chăm sóc tâm lý & thói quen cho người trẻ: Phân biệt tư thế xấu và vẹo cấu trúc",
        "source": "Biên tập y khoa phổ thông PoseBalance",
        "published": "2026-12-06",
        "read_time_min": 4,
        "summary": "Giảm lo âu bằng cách giải thích rõ sự khác biệt giữa tư thế ngồi lệch tạm thời, vẹo cột sống thực sự và thời điểm cần khám chuyên khoa.",
        "url": "https://ssr.org.uk/",
        "source_url_label": "Tham khảo cổng giáo dục cộng đồng SSR (Anh) ↗",
        "key_takeaways": [
            "Vai cao thấp nhẹ khi đứng mỏi có thể do thói quen sinh hoạt (tư thế chức năng) chứ chưa hẳn là vẹo cột sống cấu trúc.",
            "Không tự ý mua đai nắn, tập Yoga vặn xoắn mạnh hoặc tin theo quảng cáo chỉnh cột sống không có chứng nhận y tế.",
        ],
        "sections": [
            {
                "heading": "Bình tĩnh theo dõi đúng cách thay vì hoang mang trên mạng",
                "body": (
                    "Nhiều bạn trẻ khi thấy vai lệch lập tức lo sợ và làm theo các video tự bẻ khớp hoặc uốn dẻo trên mạng xã hội. "
                    "Hướng dẫn chuẩn luôn khuyên duy trì thói quen ngồi học cân bằng, vận động nhẹ nhàng đều hai bên và đặt lịch khám Chấn thương Chỉnh hình để xác nhận chính xác."
                ),
            }
        ],
    },
]

VERIFIED_RESEARCH: list[dict[str, Any]] = [
    {
        "ref_id": "[1]",
        "authors": "Zhou, Z., Liang, J., Peng, Z., Jin, D., Fan, C., An, F., & Yu, S.",
        "year": "2024",
        "venue": "MICCAI 2024, Springer",
        "title": "Gait Patterns as Biomarkers: A Video-Based Approach for Classifying Scoliosis",
        "doi": "https://doi.org/10.1007/978-3-031-72086-4_27",
        "role_in_posebalance": "Cơ sở phương pháp sàng lọc vẹo cột sống qua chuỗi khung xương dáng đi ở Tab 1.",
    },
    {
        "ref_id": "[2]",
        "authors": "Zhou, Z., Peng, Z., Jin, D., Fan, C., An, F., & Yu, S.",
        "year": "2025",
        "venue": "MICCAI 2025, Springer",
        "title": "Pose as Clinical Prior: Learning Dual Representations for Scoliosis Screening",
        "doi": "https://doi.org/10.1007/978-3-032-05169-1_45",
        "role_in_posebalance": "Giới thiệu bộ dữ liệu Scoliosis1K-Pose và đặc trưng lâm sàng PAV (SHD, PHD, Trunk Tilt).",
    },
    {
        "ref_id": "[3]",
        "authors": "Li, H., Guo, Y., Jiang, F., Dang, T. M., Ma, H., Zhou, Q., Gao, J., & Huang, J.",
        "year": "2025",
        "venue": "MICCAI 2025, Springer",
        "title": "Text-Guided Multi-Instance Learning for Scoliosis Screening via Gait Video Analysis",
        "doi": "https://doi.org/10.1007/978-3-032-04978-0_62",
        "role_in_posebalance": "Tài liệu đối chiếu nâng cao cho mô hình sàng lọc dáng đi đa khung hình.",
    },
    {
        "ref_id": "[4]",
        "authors": "Wu, H., Bailey, C., Rasoulinejad, P., & Li, S.",
        "year": "2017",
        "venue": "MICCAI 2017, Springer, 127–135",
        "title": "Automatic Landmark Estimation for Adolescent Idiopathic Scoliosis Assessment Using BoostNet",
        "doi": "https://doi.org/10.1007/978-3-319-66182-7_15",
        "role_in_posebalance": "Nền tảng chuẩn hóa 68 điểm mốc góc đốt sống (17 đốt T1–L5) cho bài toán X-Quang Tab 2.",
    },
    {
        "ref_id": "[5]",
        "authors": "Wang, L., Xu, Q., Leung, S., Chung, J., Chen, B., & Li, S.",
        "year": "2019",
        "venue": "Medical Image Analysis, Vol. 58, 101542",
        "title": "Accurate Automated Cobb Angles Estimation using Multi-View Extrapolation Net",
        "doi": "https://doi.org/10.1016/j.media.2019.101542",
        "role_in_posebalance": "Cơ sở chuẩn hóa công thức tính 3 góc Cobb (PT, MT, TL) từ tọa độ 68 điểm mốc.",
    },
    {
        "ref_id": "[6]",
        "authors": "Černek, A., Sedmidubsky, J., & Budíková, P.",
        "year": "2024",
        "venue": "SISAP 2024, Springer; Zenodo",
        "title": "REHAB24-6: Physical Therapy Dataset for Analyzing Pose Estimation Methods",
        "doi": "https://doi.org/10.5281/zenodo.13305826",
        "role_in_posebalance": "Cung cấp 6 bài tập phục hồi, 130 video 2 góc nhìn và chuẩn 3D MoCap cho Tab 3.",
    },
]

SCOLIOSIS_FAQS: list[dict[str, str]] = [
    {
        "question": "Đo qua camera hay xem phim trên PoseBalance có thay thế bác sĩ chẩn đoán không?",
        "answer": (
            "Không. PoseBalance chỉ hỗ trợ sàng lọc ban đầu và theo dõi kỹ thuật tập luyện trên camera hoặc phim X-Quang. "
            "Mọi kết luận y khoa cuối cùng đều cần bác sĩ Chuyên khoa Chấn thương Chỉnh hình hoặc Phục hồi chức năng thăm khám trực tiếp."
        ),
    },
    {
        "question": "Tôi có cần tạo tài khoản hay tự khai triệu chứng cá nhân mới dùng được không?",
        "answer": (
            "Không bắt buộc. Bạn có thể trải nghiệm ngay ở phiên khách tự động, không có ô tự khai triệu chứng chủ quan. "
            "Khi phân tích X-Quang, lớp Auto-PII tự động che 4 viền và hệ thống tuyệt đối không lưu ảnh phim gốc xuống cơ sở dữ liệu."
        ),
    },
    {
        "question": "Góc Cobb là gì và vì sao phim chụp phổi (CHEST) không đo thay phim toàn trục?",
        "answer": (
            "Góc Cobb đo độ nghiêng giữa hai đốt sống giới hạn trên và dưới của đường cong, yêu cầu nhìn trọn 17 đốt sống T1–L5. "
            "Phim chụp phổi hoặc phim tách vùng thường bị cắt mất đoạn thắt lưng nên hệ thống chỉ hiển thị cảnh báo phạm vi cục bộ và chặn chuyển tiếp dữ liệu phim chưa đủ toàn trục sang Tab 3."
        ),
    },
    {
        "question": "Làm sao đọc đúng chiều Lồi Trái – Phải trên phim chụp thẳng AP?",
        "answer": (
            "Phim thẳng AP được đặt như bạn đang đứng đối diện người chụp: ký hiệu chữ L (Left) nằm phía tay phải màn hình. "
            "Đường cong phình hướng về phía chữ L so với trục trọng tâm cột sống (CSVL) là Lồi Trái, ngược lại hướng về bên đối diện là Lồi Phải."
        ),
    },
    {
        "question": "Chơi Pickleball hoặc tập Yoga vặn xoắn sâu tại nhà cần lưu ý gì cho cột sống?",
        "answer": (
            "Không tự tập Yoga vặn xoắn sâu hay bẻ khớp tại nhà vì lực xoay cưỡng bức dễ làm quá tải đốt sống. "
            "Khi chơi Pickleball, hãy khuỵu gối hạ thấp trọng tâm bằng chân thay vì khóa gối rồi gập tròn thắt lưng cứu bóng sát sân."
        ),
    },
    {
        "question": "Ứng dụng xử lý như thế nào khi góc Cobb ước lượng chạm mốc chuyển khám?",
        "answer": (
            "Vì ước lượng góc Cobb từ AI có phân vị lỗi p90 |AE| khoảng 14,2° trên 97 ảnh holdout (có thể lệch một bậc AAFP, lệch ≥ 2 bậc ở 2/97 ca), ứng dụng không hiển thị cảnh báo đỏ hay tự khóa bài tập chỉ dựa trên số đo AI. "
            "Khi đạt mốc tham khảo chuyển khám AAFP (từ 20°, đặc biệt lưu ý khám sớm từ 40°), hệ thống hiện khuyến nghị khám trung tính kèm lưu ý phân vị lỗi và yêu cầu xác nhận đã đọc trước khi mở gương tập."
        ),
    },
]


class AcademyMediaSlot(TypedDict):
    media_url: str
    poster_url: str
    media_type: Literal["webm_loop", "webp_anim", "ai_video_slot"]
    media_status: Literal["BUILT_IN_VERIFIED", "EXTERNAL_AI_SLOT_OPTIONAL"]
    alt_vi: str


def _loop(stem: str, alt: str, folder: str = "anatomy_loops") -> AcademyMediaSlot:
    return {
        "media_url": f"/assets/{folder}/{stem}.webm",
        "poster_url": f"/assets/academy_loops/{stem}.webp",
        "media_type": "webm_loop", "media_status": "BUILT_IN_VERIFIED", "alt_vi": alt,
    }


ACADEMY = {
    "observation": _loop("posture_levels", "So sánh đường nối hai vai và hai bên hông với đường ngang.", "academy_loops"),
    "screening": [
        {"title": "Đứng chính diện", **_loop("tab1_step1_frontal", "Đứng thả lỏng, hai tay dọc thân.")},
        {"title": "Đứng nghiêng", **_loop("tab1_step2_sagittal", "Quan sát đầu và thân từ bên cạnh.")},
        {"title": "Cúi người", **_loop("tab1_step3_bend90", "Gập người ở hông khi nhìn từ bên cạnh.")},
        {"title": "Đi tự nhiên", **_loop("tab1_step4_gait", "Quan sát chuyển động tay chân khi bước đi.")},
    ],
    "spine": [
        {"title": "Khi nào nên đi khám?",
         "body": "Ở tuổi đang lớn, thay đổi ở lưng có thể xuất hiện ngay cả khi không đau. Khi đứng thoải mái, hãy để ý hai vai lệch, một bên hông nhô hoặc một bên sườn nổi rõ. Nếu thấy bất đối xứng lặp lại, tăng dần hoặc bạn lo lắng, hãy gặp bác sĩ Chấn thương Chỉnh hình để được đánh giá sớm."},
        {"title": "Ba tầng sàng lọc cho biết điều gì?",
         "body": "Ảnh 2D giúp quan sát vai và hông. ST-GCN-lite xem chuyển động khi đi để gợi ý nguy cơ. Khi bác sĩ chỉ định chụp X-quang, HRNet-W18 tìm 68 mốc trên phim để tính góc Cobb bằng hình học. Đo Cobb từ webcam vẫn chưa được kiểm chứng (UNVERIFIED). PoseBalance hỗ trợ giáo dục và sàng lọc, không thay thế chẩn đoán của bác sĩ."},
        {"title": "Vì sao chú ý cả hai bên sườn?",
         "body": "Khi hít vào, cơ hoành hạ xuống. Đặt tay lên hai bên sườn dưới để cảm nhận vùng này nở nhẹ cả sang bên và ra sau. Cơ hoành phối hợp với thành bụng và sàn chậu để điều hòa áp lực trong ổ bụng (IAP), giúp ổn định thân mình."},
    ],
    "breathing": {
        **_loop("breath_360", "Sườn dưới nở khi hít vào, giữ ổn định rồi thu lại khi thở ra.", "academy_loops"),
        "title": "Thở cơ hoành 360°",
        "phases": [
            {"label": "Hít vào", "seconds": 4, "cue": "Thả vai, để sườn dưới nở nhẹ sang hai bên và ra sau."},
            {"label": "Giữ ổn định", "seconds": 2, "cue": "Giữ thân mình ổn định, không gồng hay cố nín thở."},
            {"label": "Thở ra", "seconds": 6, "cue": "Thở chậm, siết nhẹ cơ bụng khi sườn hạ xuống."},
        ],
        "note": "Chọn tư thế thoải mái. Nếu thấy chóng mặt hoặc khó chịu, hãy dừng và thở tự nhiên.",
    },
    "safety": "Tránh tư thế yoga vặn xoắn sâu và bài tập bất đối xứng. Với động tác từng bên, đổi bên đều nhau. Dừng nếu đau. Vì phân vị lỗi p90 |AE| ước lượng Cobb AI là 14,2° trên 97 ảnh holdout (có thể lệch một bậc, lệch ≥ 2 bậc 2/97 ca), khi đạt mốc chuyển khám AAFP (từ 20°, lưu ý khám sớm từ 40°), hệ thống chỉ hiện khuyến nghị khám trung tính kèm xác nhận đã đọc.",
    "exercises": [
        {**_loop("arm_abduction", "Hai tay dang ngang rồi hạ xuống."), "id": 1, "name": "Arm Abduction", "title": "Dang tay ngang",
         "focus": "Cơ bụng chéo giữ thân thẳng khi vai mở.", "breath": "Thở ra khi dang hai tay, hít vào khi hạ tay."},
        {**_loop("arm_v_w", "Hai tay chuyển giữa chữ V và chữ W."), "id": 2, "name": "Arm V-W", "title": "Nâng tay chữ V, hạ chữ W",
         "focus": "Cơ bụng giữ sườn ổn định khi bả vai di chuyển.", "breath": "Thở ra khi vươn lên chữ V, hít vào khi về chữ W."},
        {**_loop("elevated_push_ups", "Gập và duỗi khuỷu khi chống tay lên mặt tựa cao."), "id": 3, "name": "Elevated Push-ups", "title": "Chống đẩy trên mặt tựa cao",
         "focus": "Cơ bụng và cơ mông giữ vai, hông và chân thẳng hàng.", "breath": "Hít vào khi hạ ngực, thở ra khi đẩy lên."},
        {**_loop("leg_abduction", "Đứng thẳng, đưa một chân sang bên rồi thu về."), "id": 4, "name": "Leg Abduction", "title": "Dang chân sang bên",
         "focus": "Cơ mông bên và cơ bụng chéo giúp giữ khung chậu cân bằng.", "breath": "Thở ra khi dang chân, hít vào khi thu về. Đổi bên."},
        {**_loop("leg_lunge", "Bước chân ra trước, hạ hông rồi đứng lên."), "id": 5, "name": "Leg Lunge", "title": "Bước chùng chân",
         "focus": "Cơ bụng và cơ mông giữ thân không xoay khi chuyển trọng tâm.", "breath": "Hít vào khi hạ người, thở ra khi đứng lên. Đổi bên."},
        {**_loop("squats", "Gập hông và gối rồi đứng thẳng trở lại."), "id": 6, "name": "Squats", "title": "Ngồi xuống và đứng lên",
         "focus": "Cơ bụng và cơ lưng phối hợp giữ trục thân khi gập hông.", "breath": "Hít vào khi hạ hông, thở ra khi đứng lên."},
    ],
}


def get_portal_content(force_offline: bool = False) -> dict[str, Any]:
    """Return 100% curated Vietnamese articles sorted newest-to-oldest with strict 1:1 unique visuals."""
    _ = force_offline
    categories = ["Tất cả", "Kiến thức nền", "Phim X-Quang & Cobb", "An toàn vận động", "Nghiên cứu AI"]
    combined: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    used_images: set[str] = set()

    for item in CURATED_ARTICLES:
        key = str(item.get("title") or "").strip().lower()
        img = str(item.get("image_url") or "").strip()
        if not key or key in seen_titles or not img or img in used_images:
            continue
        seen_titles.add(key)
        used_images.add(img)
        entry = dict(item)
        entry["is_external"] = False
        combined.append(entry)

    sorted_articles = sorted(
        combined,
        key=lambda item: str(item.get("updated_at") or ""),
        reverse=True,
    )
    return {
        "schema": "PortalContentPayload",
        "academy": ACADEMY,
        "disclaimer_vi": "Hỗ trợ sàng lọc, bác sĩ xác nhận kết quả cuối cùng. Công cụ KHÔNG thay thế chẩn đoán y khoa.",
        "explore_source_type": "curated_offline_fallback",
        "explore_source_label": "Biên tập nội bộ PoseBalance",
        "categories": categories,
        "articles": sorted_articles,
        "research": VERIFIED_RESEARCH,
        "faqs": SCOLIOSIS_FAQS,
    }


def _strip_accents(text: str) -> str:
    import unicodedata

    norm = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn").lower()


def _tokenize_vi(text: str) -> set[str]:
    import re

    cleaned = _strip_accents(text)
    return {tok for tok in re.findall(r"[a-z0-9]+", cleaned) if len(tok) >= 2}


_KB_STOPWORDS = {
    "la", "gi", "co", "khong", "duoc", "cho", "nhu", "the", "nao", "sao",
    "khi", "voi", "cua", "va", "hay", "hoac", "de", "trong", "tren", "nhung",
    "nguoi", "toi", "minh", "ban", "ve", "can", "phai", "tai", "nha",
}


def retrieve_grounded_knowledge(question: str, top_k: int = 2) -> dict[str, Any]:
    """Pure-Python token-overlap retrieval over curated PoseBalance knowledge & [1]-[6] papers."""
    q_text = str(question or "").strip()
    q_norm = _strip_accents(q_text)
    q_tokens = _tokenize_vi(q_text) - _KB_STOPWORDS
    if not q_tokens:
        q_tokens = _tokenize_vi(q_text)

    docs: list[dict[str, str]] = []
    for art in CURATED_ARTICLES:
        takeaways = " ".join(art.get("key_takeaways") or [])
        sec_text = " ".join(s.get("body", "") for s in (art.get("sections") or [])[:2])
        docs.append({
            "title": str(art.get("title", "")),
            "source": str(art.get("source_label", "Cẩm nang PoseBalance")),
            "url": str(art.get("source_url", "")),
            "snippet": f"{art.get('summary', '')} {takeaways}".strip(),
            "search_text": f"{art.get('category', '')} {art.get('title', '')} {art.get('summary', '')} {takeaways} {sec_text}",
        })
    for faq in SCOLIOSIS_FAQS:
        docs.append({
            "title": str(faq.get("question", "")),
            "source": "Hỏi đáp An toàn PoseBalance",
            "url": "#secFaq",
            "snippet": str(faq.get("answer", "")),
            "search_text": f"{faq.get('question', '')} {faq.get('answer', '')}",
        })
    for news in CURATED_NEWS_FALLBACK:
        docs.append({
            "title": str(news.get("title", "")),
            "source": str(news.get("source", "Tin tức Cột sống")),
            "url": str(news.get("url", "")),
            "snippet": str(news.get("summary", "")),
            "search_text": f"{news.get('title', '')} {news.get('summary', '')} {' '.join(news.get('key_takeaways') or [])}",
        })
    for ref in VERIFIED_RESEARCH:
        docs.append({
            "title": str(ref.get("title", "")),
            "source": f"{ref.get('authors', '')} ({ref.get('year', '')}) · {ref.get('venue', '')}",
            "url": str(ref.get("doi", "")),
            "snippet": str(ref.get("role_in_posebalance", "")),
            "search_text": f"{ref.get('title', '')} {ref.get('role_in_posebalance', '')}",
        })

    scored: list[tuple[float, dict[str, str]]] = []
    for doc in docs:
        d_norm = _strip_accents(doc["search_text"])
        d_tokens = _tokenize_vi(d_norm)
        title_tokens = _tokenize_vi(doc["title"])
        overlap = len(q_tokens & d_tokens)
        title_hit = len(q_tokens & title_tokens)
        phrase_bonus = 2.0 if (len(q_norm) >= 6 and q_norm in d_norm) else 0.0
        score = float(overlap + 1.5 * title_hit + phrase_bonus)
        if score > 0.0:
            scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    max_k = max(1, int(top_k))
    hits = [
        doc
        for idx, (sc, doc) in enumerate(scored[:max_k])
        if idx == 0 or sc >= 2.0
    ] if scored else []

    if not hits:
        return {
            "answer_vi": (
                "Kho tri thức PoseBalance hiện tập trung vào sàng lọc tư thế, đo góc Cobb trên phim X-Quang toàn trục, "
                "bảo mật danh tính phim và vận động đối xứng an toàn. Với triệu chứng cụ thể, bạn nên thăm khám trực tiếp "
                "tại Chuyên khoa Chấn thương Chỉnh hình hoặc Phục hồi chức năng."
            ),
            "citations": [],
            "grounded_context": [],
        }

    primary = hits[0]
    answer_vi = f"{primary['snippet']} Lưu ý: Nội dung chỉ hỗ trợ tham khảo, hãy trao đổi cùng bác sĩ Chuyên khoa Chấn thương Chỉnh hình khi cần đánh giá trực tiếp."
    citations = [
        {"title": h["title"], "source": h["source"], "url": h["url"], "snippet": h["snippet"]}
        for h in hits
    ]
    return {
        "answer_vi": answer_vi,
        "citations": citations,
        "grounded_context": [h["snippet"] for h in hits],
    }


def fetch_scoliosis_news(force_offline: bool = False) -> dict[str, Any]:
    """Return curated Vietnamese spine-health news briefs for instant in-app reading."""
    _ = force_offline
    return {
        "schema": "ScoliosisNewsPayload",
        "source_type": "curated_offline_fallback",
        "source_label": "Tin tức Cột sống",
        "disclaimer_vi": "Tổng hợp chứng cứ y khoa và phục hồi chức năng cập nhật — chọn bản tin để xem chi tiết.",
        "items": CURATED_NEWS_FALLBACK,
    }
