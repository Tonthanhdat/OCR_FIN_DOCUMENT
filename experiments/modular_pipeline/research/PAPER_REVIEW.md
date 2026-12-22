# Phân tích chi tiết các paper cho nghiên cứu OCR báo cáo tài chính

Tài liệu này phân tích 9 paper đã được đề xuất để nghiên cứu pipeline OCR modular. Mỗi mục nêu: bài toán, phương pháp, đóng góp, giới hạn và điều rút ra cho hệ thống đang thử nghiệm. Các kết quả benchmark do tác giả công bố không được xem là kết quả dự đoán trên báo cáo tài chính Việt Nam.

## 1. Global Table Extractor (GTE): A Framework for Joint Table Identification and Cell Structure Recognition Using Visual Context

**Xinyi Zheng et al., WACV 2021.** [Paper PDF](https://openaccess.thecvf.com/content/WACV2021/papers/Zheng_Global_Table_Extractor_GTE_A_Framework_for_Joint_Table_Identification_and_Cell_Structure_Recognition_Using_Visual_Context_WACV_2021_paper.pdf) · [IBM Research](https://research.ibm.com/publications/global-table-extractor-gte-a-framework-for-joint-table-identification-and-cell-structure-recognition-using-visual-context)

### Bài toán

Một bảng trong PDF hoặc ảnh không có cấu trúc logic máy đọc sẵn. Hệ thống phải tìm bảng, xác định kiểu trình bày, phát hiện các ô rồi suy ra hàng/cột và cell relations. Đặc biệt, model học trên bảng khoa học có thể suy giảm khi gặp bảng tài chính với ít đường kẻ, khoảng trắng lớn, nhiều kiểu header và spanning cells.

### Phương pháp

GTE tách việc suy luận thành các module có dùng ngữ cảnh toàn bảng. GTE-Table phát hiện vùng bảng và được hỗ trợ bởi thông tin từ cell locations. GTE-Cell phân loại kiểu bảng, chọn detector cell phù hợp, rồi gom các cell boxes thành cấu trúc thông qua quan hệ không gian. Bài cũng trình bày cách tự động tạo annotation cell để mở rộng PubTabNet và tạo FinTabNet, bộ bảng từ báo cáo doanh nghiệp/tài chính.

### Đóng góp và giới hạn

Điểm quan trọng là cấu trúc bảng không chỉ là tập các hộp độc lập: kiểu tổng thể của bảng và quan hệ cell hữu ích cho việc dựng hàng/cột. FinTabNet cung cấp dữ liệu chuyên tài chính và cell-level labels. Tuy nhiên, dữ liệu tài chính của paper không phải tiếng Việt; chuyển giao sang dấu tiếng Việt, quy ước số và layout trong nước vẫn cần đánh giá riêng.

### Liên hệ với pipeline

TableMagic cũng có classifier cho bảng có/không có đường kẻ, model cấu trúc và cell detector. GTE giúp hiểu lý do có các module này và gợi ý đánh giá theo tầng: table detection, table style, cell detection, cell topology, nội dung cell. Không nên chỉ nhìn ảnh HTML cuối cùng để quy mọi lỗi cho OCR.

## 2. Image-based Table Recognition: Data, Model, and Evaluation

**Xu Zhong, Elahe ShafieiBavani, Antonio Jimeno Yepes.** [Paper arXiv](https://arxiv.org/abs/1911.10683) · [PubTabNet](https://github.com/ibm-aur-nlp/PubTabNet)

### Bài toán

Ảnh bảng phải được chuyển thành cấu trúc có thể máy xử lý, ví dụ HTML. Đánh giá chỉ bằng OCR text không phát hiện được khi model bỏ hàng, nhầm ô gộp hoặc đặt đúng chữ vào sai ô.

### Phương pháp

Paper giới thiệu PubTabNet, tập ảnh bảng từ tài liệu khoa học được ghép với cấu trúc HTML. Mô hình EDD (encoder-dual-decoder) dùng một decoder để dự đoán cấu trúc HTML và một decoder để dự đoán nội dung cell, tức xử lý structure và cell text trong một mô hình image-to-markup. Tác giả đưa ra TEDS, so sánh cây HTML prediction và ground truth bằng tree edit distance; phép đo phản ánh cả cấu trúc và nội dung, bao gồm lỗi lệch cell kéo theo.

### Đóng góp và giới hạn

Paper thiết lập một benchmark lớn và một metric chuyên biệt cho bảng, thúc đẩy cách nhìn end-to-end. Tuy nhiên, PubTabNet chủ yếu là bảng khoa học; cách trình bày và nội dung có thể khác báo cáo tài chính. TEDS gộp text và structure, nên không đủ nếu nghiên cứu cần xác định riêng lỗi OCR hay lỗi topology.

### Liên hệ với pipeline

Dùng paper để hiểu HTML TableMagic biểu diễn điều gì và vì sao nên chấm TEDS bên cạnh CER. Nếu muốn tách cấu trúc khỏi text, bổ sung TEDS-Struct hoặc GriTS topology.

## 3. PubTables-1M: Towards Comprehensive Table Extraction From Unstructured Documents

**Brandon Smock, Rohith Pesala, Robin Abraham, CVPR 2022.** [Paper PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Smock_PubTables-1M_Towards_Comprehensive_Table_Extraction_From_Unstructured_Documents_CVPR_2022_paper.pdf) · [Code/data](https://github.com/microsoft/table-transformer)

### Bài toán

Các dataset trước có thể thiếu tọa độ bảng/hàng/cột, không đánh dấu ô trống hoặc có nhiều cách annotation cùng một cấu trúc. Hiện tượng over-segmentation khiến một ô logic bị gán thành nhiều ô; khi đó model bị học và đánh giá theo ground truth không nhất quán.

### Phương pháp

PubTables-1M được dựng bằng cách liên kết nội dung PDF với HTML/XML, căn chỉnh ký tự và tọa độ, hoàn thiện tọa độ table/row/column/cell, bao gồm cell trống. Tác giả đề xuất canonicalization: áp dụng quy tắc để gộp một số ô header bị chia nhỏ không cần thiết, tạo một cấu trúc chuẩn hơn. Paper sau đó dùng DETR làm baseline cho table detection, TSR và functional analysis.

### Đóng góp và giới hạn

Paper chỉ ra rằng chất lượng annotation ảnh hưởng lớn đến kết quả và cung cấp dataset giàu thông tin cho table detection/structure. Tuy nhiên, nguồn chính là bài báo khoa học; chính paper nêu mở rộng canonicalization sang miền tài chính là hướng tương lai. Quy tắc canonicalization không thể mặc định áp dụng nguyên xi cho bảng kế toán Việt Nam.

### Liên hệ với pipeline

Khi dùng XML VietFinTab làm ground truth, cần hiểu chính xác định nghĩa cell, spanning cell, row/column, blank cell và header. Trước khi tính metric, kiểm tra annotation bằng ảnh trực quan và chuẩn hóa prediction/GT về cùng một schema.

## 4. GriTS: Grid Table Similarity Metric for Table Structure Recognition

**Brandon Smock, Rohith Pesala, Robin Abraham.** [Paper arXiv](https://arxiv.org/abs/2203.12555) · [Reference implementation](https://github.com/microsoft/table-transformer)

### Bài toán

Một điểm exact-match duy nhất quá nghiêm: sai một ô có thể làm cả bảng bị tính sai, trong khi người nghiên cứu cần biết cấu trúc còn đúng đến mức nào và sai ở loại thông tin nào. Các metric cũ cũng không thống nhất cách xử lý topology, vị trí và cell content.

### Phương pháp

GriTS đưa bảng về dạng ma trận lưới và so sánh các substructure tương ứng. Paper tổng quát hóa bài toán common substructure hai chiều bằng một heuristic polynomial-time. Metric có thể đo topology (các cell bao phủ hàng/cột nào), content (text trong cell) và location (vị trí cell), trong các biến thể thường gọi GriTS-Top, GriTS-Con và GriTS-Loc.

### Đóng góp và giới hạn

GriTS cho điểm mềm và chẩn đoán được nhiều chiều của TSR thay vì chỉ pass/fail. Cần bảo đảm prediction và ground truth đã được chuyển thành grid/cell representation tương thích; metric không thay thế việc kiểm tra annotation và không tự giải thích nguyên nhân lỗi.

### Liên hệ với pipeline

Đối với HTML/XLSX TableMagic, GriTS-Top cho biết hàng/cột/cell topology đúng đến đâu; GriTS-Con phản ánh text trong cell; GriTS-Loc xét vị trí. Kết hợp với TEDS-Struct và Numeric Exact Match để vừa so sánh chuẩn với tài liệu TSR vừa đánh giá số liệu.

## 5. DocLayNet: A Large Human-Annotated Dataset for Document-Layout Analysis

**Birgit Pfitzmann et al., KDD 2022.** [Paper arXiv](https://arxiv.org/abs/2206.01062) · [Dataset/repository](https://github.com/DS4SD/DocLayNet)

### Bài toán

Layout model thường được huấn luyện trên một vài loại tài liệu, khiến nó không tổng quát tốt sang trang có cột, bảng, ảnh, tiêu đề và footer đa dạng. Dataset chỉ lấy từ bài báo khoa học không đại diện cho mọi tài liệu thực tế.

### Phương pháp

DocLayNet cung cấp hơn 80 nghìn trang được con người gán nhãn với 11 lớp layout, ảnh trang và annotation bounding box theo COCO. Paper đưa ra baseline mAP cho nhiều detector, so sánh dataset layout hiện có và có subset nhiều annotator để khảo sát độ nhất quán giữa người gán nhãn.

### Đóng góp và giới hạn

Paper thể hiện rõ ảnh hưởng của diversity và domain shift trong layout analysis. Đây là benchmark tổng quát, không chuyên riêng financial Vietnamese; dùng DocLayNet để so sánh/khởi tạo model, nhưng cần test trên báo cáo mục tiêu.

### Liên hệ với pipeline

Pipeline dùng PP-DocLayoutV4 ở bước 03. DocLayNet cung cấp ý tưởng về nhãn vùng và mAP; ảnh overlay/crop hiện tại nên được so với annotation người kiểm tra để đo precision/recall từng nhãn.

## 6. ICDAR 2023 Competition on Robust Layout Segmentation in Corporate Documents

**Christoph Auer et al.** [Paper arXiv](https://arxiv.org/abs/2305.14962) · [Challenge](https://ds4sd.github.io/icdar23-doclaynet/task/)

### Bài toán

Model layout phải hoạt động trên nhiều kiểu trang doanh nghiệp như báo cáo, tài liệu kỹ thuật và bằng sáng chế; đánh giá trên một bộ layout đồng nhất có thể che khuất lỗi tổng quát hóa.

### Phương pháp

Đây là báo cáo competition, không phải một detector duy nhất. Tác giả mô tả challenge/dataset kiểm tra khó và tổng hợp các giải pháp dự thi, trong đó có những tổ hợp detector, data augmentation và ensemble. Benchmark đánh giá khả năng phân vùng tài liệu ở nhiều nhóm domain.

### Đóng góp và giới hạn

Giá trị chính là cách đặt bài toán robustness và cách so sánh nhiều hệ thống trên corporate document. Kết quả của cuộc thi phụ thuộc vào dataset, nhãn và giao thức benchmark; không thể suy ra trực tiếp hiệu năng trên PDF FPT hoặc báo cáo Việt Nam.

### Liên hệ với pipeline

Vì PDF FPT hiện có nhiều nhãn layout không được route, benchmark này gợi ý xem riêng lỗi theo loại tài liệu/region, không chỉ báo một mAP trung bình. Có thể lấy nó làm tham khảo khi xây test set layout nội bộ.

## 7. Real-Time Scene Text Detection with Differentiable Binarization (DBNet)

**Minghui Liao et al., AAAI 2020.** [Paper arXiv](https://arxiv.org/abs/1911.08947) · [AAAI paper](https://ojs.aaai.org/index.php/AAAI/article/view/6812)

### Bài toán

Text detection cần tách vùng chữ khỏi nền và chia các từ/dòng gần nhau. Trong detector kiểu segmentation, thresholding hậu xử lý có thể nhạy với ngưỡng cố định, làm vùng chữ dính nhau hoặc bị tách sai.

### Phương pháp

DBNet thêm Differentiable Binarization vào segmentation network. Mạng dự đoán cả xác suất text và ngưỡng thích nghi; quá trình nhị phân hóa được đưa vào trong training thay vì chỉ làm hậu xử lý không khả vi. Kết quả là vùng chữ được chuyển thành boxes/polygons.

### Đóng góp và giới hạn

DBNet giải thích một hướng quan trọng của text detection và đạt hiệu năng tốt trong benchmark scene-text của paper. Nhưng đó không phải model nhận dạng nội dung; đồng thời benchmark ảnh chữ cảnh không đại diện hoàn toàn cho bảng in nhỏ và tài liệu tài chính.

### Liên hệ với pipeline

Trong PP-OCRv6, detector tạo vùng chữ trước khi recognizer đọc ký tự. Khi OCR thiếu dòng, sai bbox hoặc gộp nhiều dòng, cần điều tra detector riêng; không nên quy mọi lỗi cho recognizer.

## 8. SVTR: Scene Text Recognition with a Single Visual Model

**Yongkun Du et al., IJCAI 2022.** [Paper IJCAI](https://ijcai.org/proceedings/2022/124) · [arXiv](https://arxiv.org/abs/2205.00159)

### Bài toán

Text recognizer cần trích xuất đặc trưng ảnh rồi giải mã thành chuỗi ký tự. Các kiến trúc lai CNN/RNN hoặc encoder-decoder có thể tốn bước tuần tự và khó cân bằng tốc độ/chất lượng.

### Phương pháp

SVTR chia ảnh dòng chữ thành patch/token hình ảnh. Các khối local mixing nắm nét/kết cấu trong ký tự, global mixing học phụ thuộc xa giữa ký tự; feature được nén theo chiều cao và dự đoán transcript bằng linear prediction. Paper kiểm tra trên benchmark tiếng Anh và tiếng Trung.

### Đóng góp và giới hạn

SVTR cho thấy kiến trúc thị giác đơn có thể nhận dạng text hiệu quả mà không cần một sequence model truyền thống. Dù vậy, kết quả được báo cáo trên scene text tiếng Anh/Trung; không nên coi là bằng chứng cho số liệu và dấu tiếng Việt trong báo cáo.

### Liên hệ với pipeline

Giúp hiểu vai trò recognizer sau detection. Để đánh giá recognizer trên tài liệu tài chính, cần đo CER và exact string riêng trên các crop dòng chữ đã được ghép đúng với ground truth.

## 9. PP-OCRv6: From 1.5M to 34.5M Parameters, Surpassing Billion-Scale VLMs on OCR Tasks

**Yubo Zhang et al., 2026.** [Paper arXiv](https://arxiv.org/abs/2606.13108) · [PaddleOCR documentation](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html)

### Bài toán

OCR chuyên dụng cần chạy nhanh/gọn và định vị chữ chính xác, trong khi VLM lớn có chi phí tính toán cao và có thể không ổn định ở tác vụ OCR chính xác. Một hệ thống OCR cũng cần thiết kế được nhiều kích cỡ model cho server tới thiết bị hạn chế.

### Phương pháp

Paper trình bày PP-OCRv6 với backbone và detection/recognition neck được thiết kế lại quanh khối kiểu MetaFormer, structural re-parameterization và tối ưu dữ liệu. Các mức tiny/small/medium chia sẻ primitive kiến trúc nhưng phục vụ các ràng buộc triển khai khác nhau.

### Đóng góp và giới hạn

Paper mô tả model OCR đang được pipeline sử dụng ở nhánh text phẳng. Các con số benchmark trong paper là kết quả do tác giả báo cáo trên bộ benchmark của họ; cần kiểm tra protocol, ngôn ngữ và domain trước khi so sánh với nghiên cứu riêng. Model hỗ trợ ngôn ngữ không đồng nghĩa đã được tối ưu cho số tài chính hoặc bố cục VietFinTab.

### Liên hệ với pipeline

Dùng paper và docs để ghi đúng model/version/config của PP-OCRv6; sau đó đánh giá detector và recognizer tách biệt. Thử nghiệm hiện tại nên ghi CER, exact string, Numeric Exact Match và runtime trên cùng test split.

## Tổng hợp: paper nào giúp cải tiến khâu nào?

| Khâu trong hệ thống | Paper phù hợp | Câu hỏi nghiên cứu gợi ý |
|---|---|---|
| Phát hiện layout trang | DocLayNet; ICDAR 2023 | Vì sao vùng bị thiếu/sai nhãn? Recall bảng và mAP thay đổi theo loại trang thế nào? |
| Phát hiện bảng và cell | GTE; PubTables-1M | Table/cell detector có bỏ ô trống, cell gộp hoặc cắt thiếu biên không? |
| Nhận dạng cấu trúc bảng | PubTabNet; GriTS; PubTables-1M | Bảng sai topology hay chỉ sai text? Ground truth đã nhất quán chưa? |
| OCR text | DBNet; SVTR; PP-OCRv6 | Lỗi đến từ text detection hay character recognition? Model có đọc đúng dấu và số không? |
| Đánh giá tài chính | GTE/FinTabNet; TEDS/GriTS và metric thiết kế | Numeric Exact Match có giảm dù CER thấp không? Có cần test theo loại số liệu? |

## Thứ tự đọc gợi ý

1. Đọc GTE để hiểu động lực và cấu trúc của FinTabNet.
2. Đọc PubTabNet để hiểu image-to-table và TEDS.
3. Đọc PubTables-1M rồi GriTS để thiết kế annotation/evaluation tách chiều.
4. Đọc DocLayNet và ICDAR 2023 để đánh giá PDF layout.
5. Đọc DBNet, SVTR và PP-OCRv6 để phân tích text detector/recognizer đang dùng.

Đối với workspace hiện tại, ưu tiên áp dụng đầu tiên là **đo layout/routing**, vì kết quả PDF có 40/106 regions chưa được xử lý bởi hai nhánh OCR; kế đến là đo riêng table structure và nội dung OCR trên VietFinTab.
