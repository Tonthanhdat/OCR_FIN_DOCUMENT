# Nghiên cứu OCR và trích xuất bảng trong báo cáo tài chính

README này ghi lại phạm vi nghiên cứu, bộ dữ liệu/metric tham khảo và tình trạng các dữ liệu hiện có trong workspace. Cần tách riêng bốn bài toán: phát hiện chữ, nhận dạng chữ (OCR), phân tích bố cục trang và nhận dạng cấu trúc bảng (TSR). Một điểm số tổng hợp không thể thay thế đánh giá theo từng bài toán.

## Hướng dẫn cho AI: mục tiêu và trạng thái cần giữ

Đây là workspace nghiên cứu OCR/parsing báo cáo tài chính tiếng Việt, gồm hai nhánh thử nghiệm độc lập: pipeline OCR modular và VLM end-to-end. Khi tiếp tục công việc, hãy đọc README này cùng README của nhánh liên quan trước khi sửa code; giữ nguyên phạm vi nghiên cứu, dữ liệu và kết quả hiện có trừ khi người dùng yêu cầu rõ thay đổi.

### Trạng thái workspace hiện tại

- `data/` là dữ liệu local dùng chung cho hai nhánh và bị loại khỏi Git bởi `.gitignore` (dữ liệu lớn/có thể cần quyền truy cập riêng). Mỗi nhánh có symlink `data` trỏ về `../../data`. Không tạo bản sao dữ liệu và không ghi đè annotation/ảnh nguồn.
- Có ba nguồn dữ liệu local: OCR text báo cáo thường niên, vnpdf (ảnh–text) và VietFinTab bản FPT (ảnh bảng, XML cấu trúc, một phần JSON OCR). Số lượng và giới hạn được mô tả ở mục [Dữ liệu hiện có trong workspace](#dữ-liệu-hiện-có-trong-workspace).
- `experiments/modular_pipeline/` có code pipeline và benchmark. Workspace đã có `.venv` cục bộ và `outputs/` chứa các lần chạy/diagnostic trước đây. Giữ các kết quả này; không xóa hoặc ghi đè khi chạy lại. Runtime Paddle trước đây chưa cài hoàn chỉnh, nên không giả định inference đang chạy được.
- `experiments/end_to_end_vlm/` hiện là scaffold nghiên cứu, chưa có runtime/model inference được cấu hình.
- `scripts/` chứa tiện ích xuất dữ liệu VietFinTab và OCR để xem. Các file trong `data/**/view/` chỉ phục vụ quan sát, không thay annotation gốc.
- `.gitignore` loại môi trường Python, cache, weights và output sinh mới khỏi Git. Quy tắc ignore không phải chỉ thị xóa các file đã có trong workspace.

### Khi được yêu cầu khôi phục hoặc tiếp tục dự án

1. Giữ cấu trúc hiện tại: `data/`, `experiments/modular_pipeline/`, `experiments/end_to_end_vlm/` và `scripts/`; giữ nguyên symlink `experiments/*/data -> ../../data`.
2. `data/` không được lưu trong Git. Khi dựng workspace mới, cần khôi phục ba bộ dữ liệu local (`ocr_annual_financials`, `vnpdf-financial-reports-dataset`, `VietFinTab_FPT`) vào `data/` từ bản sao được cấp hoặc tải theo hướng dẫn tương ứng; kiểm tra license/quyền truy cập trước khi tải hay phát hành. Sau đó tạo/kiểm tra symlink ở mỗi nhánh trỏ tới `../../data`. Nếu dữ liệu đã tồn tại thì giữ nguyên, không tải lại, di chuyển, đổi tên hay tái tạo. Không coi CSV/XLSX/ảnh trong `view/` là ground truth.
3. Không xóa `.venv`, model cache, `outputs/` hay kết quả chạy cũ trong thao tác dọn dẹp. Output mới phải vào thư mục run riêng, không ghi đè run cũ.
4. Chỉ cài dependency/chạy inference khi đó là một phần yêu cầu hiện tại. Trước khi chạy, xem hướng dẫn của nhánh tương ứng; bắt đầu bằng một mẫu và ghi rõ cấu hình, thiết bị cùng vị trí output.
5. Duy trì hai nhánh nghiên cứu riêng; dùng cùng manifest/test set khi có để so sánh công bằng. Không tuyên bố chất lượng OCR/TSR nếu chưa có ground truth phù hợp và protocol metric rõ ràng.
6. Sau mỗi thay đổi, cập nhật README của nhánh nếu luồng chạy, dependency, trạng thái runtime hoặc output thực tế thay đổi. Phân biệt rõ điều đã chạy với kế hoạch nghiên cứu.

## Hai hướng thử nghiệm

- [Modular OCR Pipeline](experiments/modular_pipeline/README.md) — pipeline nhiều module như PaddleOCR/PP-Structure và MinerU.
- [End-to-End VLM](experiments/end_to_end_vlm/README.md) — OCR/parsing bằng mô hình vision-language và output có cấu trúc.

Mỗi project có symlink `data` về cùng thư mục dữ liệu gốc để tránh nhân bản dữ liệu.

## Bộ dữ liệu và metric tham khảo

| Bài toán | Dataset tham khảo | Metric nên báo cáo | Diễn giải và giới hạn |
| --- | --- | --- | --- |
| Phát hiện vùng chữ | Một track ICDAR phù hợp với loại tài liệu; dữ liệu tổng hợp có thể bổ sung huấn luyện | Precision/Recall/Hmean theo IoU hoặc protocol của track | Hmean đo phát hiện vùng, không đo chất lượng ký tự được nhận dạng. ICDAR là chuỗi benchmark/challenge, cần ghi rõ track và phiên bản. |
| Nhận dạng chữ | ICDAR phù hợp; dữ liệu tổng hợp số/ký tự kế toán để bổ sung | CER; có thể thêm WER và Numeric Exact Match | CER đo tỷ lệ ký tự sai. Dữ liệu tổng hợp không thay thế tập kiểm thử thật, đặc biệt với scan, dấu tiếng Việt và định dạng số. |
| Phân tích bố cục trang | DocLayNet; DocBank | COCO mAP@0.5:0.95 theo protocol đã chọn | DocLayNet là bộ đa dạng tài liệu, có một phần tài liệu tài chính chứ không phải bộ chuyên tài chính. DocBank chủ yếu là tài liệu khoa học và có nhãn ở cấp token. |
| Nhận dạng cấu trúc bảng (TSR) | FinTabNet; PubTabNet; VietFinTab cho tiếng Việt | TEDS, TEDS-Struct và/hoặc các biến thể GriTS | FinTabNet tập trung bảng tài chính; PubTabNet chủ yếu là bảng trong bài báo khoa học. TEDS đánh giá cây HTML và thường tính cả nội dung; TEDS-Struct bỏ qua nội dung ô để cô lập cấu trúc. GriTS so sánh biểu diễn bảng dạng lưới; nên nêu rõ biến thể được dùng. |
| Phân tích tài liệu đầu-cuối | OmniDocBench và tập báo cáo tài chính thực tế được gán nhãn; Fox có thể tham khảo cho OCR tài liệu tổng quát | Edit distance/CER, TEDS, Numeric Exact Match; metric layout nếu có nhãn vùng | OmniDocBench là benchmark parsing tài liệu tổng quát, không riêng tài chính. Fox tập trung OCR tài liệu theo vùng/trang, không phải dataset TSR tài chính. Nên báo cáo từng thành phần thay vì chỉ một điểm end-to-end. |

### Lưu ý khi đo OCR tài chính

CER thấp chưa chắc có nghĩa số liệu tài chính được nhận đúng. Ví dụ `1.000` và `1000` chỉ khác một ký tự nhưng có thể mang ý nghĩa khác theo quy ước trình bày; sai dấu âm, dấu ngoặc, dấu thập phân, phần trăm hoặc đơn vị cũng có thể làm đổi giá trị.

Nên định nghĩa trước **Numeric Exact Match (Numeric EM)** ở cấp ô: tỷ lệ ô số mà chuỗi dự đoán khớp hoàn toàn với ground truth sau một quy tắc chuẩn hóa đã công bố. Báo cáo cả kết quả khớp chuỗi nghiêm ngặt và, nếu cần, kết quả sau chuẩn hóa; không tự ý đổi dấu phân cách hoặc dấu âm nếu chưa xác định quy ước. Tách riêng lỗi OCR nội dung và lỗi cấu trúc bảng bằng TEDS-Struct hoặc metric cấu trúc tương đương. Để tính TEDS/GriTS có ý nghĩa, cần ground truth ô, quan hệ hàng/cột và ô gộp phù hợp, không chỉ có văn bản OCR rời rạc.

## Dữ liệu hiện có trong workspace

| Thư mục | Nội dung đang có | Có thể dùng cho | Giới hạn hiện tại |
| --- | --- | --- | --- |
| `data/ocr_annual_financials/` | 18.231 tệp văn bản OCR `.txt` | Khảo sát văn bản đã trích xuất, tìm lỗi hậu xử lý hoặc xây dựng corpus văn bản | Không thấy PDF/ảnh gốc hay bản chép chuẩn đi kèm trong bản local đã kiểm tra; vì vậy chưa thể đo CER hoặc đánh giá OCR trực tiếp. |
| `data/vnpdf-financial-reports-dataset/` | Parquet có 401 mẫu ảnh–văn bản; có bản xuất để xem trong `view/` | Thử quy trình ảnh–văn bản và kiểm tra thủ công mẫu | Văn bản được cung cấp cùng ảnh nhưng cần kiểm tra chất lượng/nguồn gốc nhãn trước khi coi là ground truth. Không có nhãn ô bảng đầy đủ để đánh giá TSR. |
| `data/VietFinTab_FPT/` | 704 ảnh bảng `.jpg`, 704 XML cấu trúc; 62 JSON nội dung/OCR | Pilot TSR trên nhãn XML; khảo sát OCR trên các mẫu JSON có nội dung | Bản local hiện chỉ gồm FPT; OCR/text JSON có 62 mẫu, ít hơn nhiều so với 704 ảnh/XML. Các bảng tái dựng trong `view/` là kết quả xấp xỉ để dễ xem, không phải ground truth mới. |

Các tệp nguồn trong những thư mục dữ liệu được giữ nguyên. Các tệp CSV/XLSX trong thư mục `view/` là bản phục vụ quan sát; không nên dùng làm nhãn đánh giá thay cho annotation gốc nếu chưa xác minh.

## Còn thiếu gì để làm nghiên cứu đáng tin cậy?

1. **Chốt câu hỏi nghiên cứu và bài toán chính.** Chọn rõ OCR nhận dạng, phát hiện chữ, layout, TSR hay end-to-end. VietFinTab hiện tại phù hợp hơn để bắt đầu pilot TSR; tập `.txt` không đủ để nghiên cứu chất lượng OCR vì thiếu ảnh gốc.
2. **Tạo tập kiểm thử OCR có ảnh/PDF nguồn và bản chép người kiểm tra.** Cần ground truth cấp dòng hoặc từ; với bảng tài chính, cần thêm ground truth nội dung theo từng ô và cấu trúc hàng/cột.
3. **Cố định quy tắc chuẩn hóa và evaluator.** Quy định Unicode/dấu tiếng Việt, khoảng trắng, xuống dòng, dấu phân cách hàng nghìn/thập phân, dấu âm/ngoặc, phần trăm và đơn vị; báo cáo CER cùng Numeric EM. Công bố protocol của Hmean, TEDS/GriTS và cách xử lý ô gộp.
4. **Tạo chia train/validation/test tránh rò rỉ.** Nên chia theo doanh nghiệp hoặc báo cáo/năm, không chia ngẫu nhiên các trang/bảng gần nhau từ cùng một báo cáo sang cả train và test.
5. **Tăng độ phủ dữ liệu.** 62 mẫu VietFinTab có OCR nội dung là pilot nhỏ; cần nhiều doanh nghiệp, năm, mẫu scan và chất lượng ảnh khác nhau. Nếu mở rộng từ dataset công khai, kiểm tra license và điều kiện sử dụng trước khi huấn luyện/phát hành.
6. **Lập baseline và phân tích lỗi.** Lưu dự đoán của một baseline OCR/TSR, so sánh lỗi chữ, lỗi số, lỗi vùng và lỗi cấu trúc riêng; đánh giá thủ công một phần để phát hiện nhãn sai.

### Đánh giá nhanh về mức độ phù hợp

Với dữ liệu đang có, có thể bắt đầu khảo sát cấu trúc bảng bằng XML VietFinTab và thử nghiệm ảnh–văn bản trên 401 mẫu của vnpdf sau khi kiểm tra nhãn. Chưa đủ cơ sở để tuyên bố một benchmark OCR tài chính tiếng Việt đáng tin cậy: bộ 18.231 `.txt` thiếu ảnh gốc trong bản local, còn 62 JSON OCR của VietFinTab là quy mô nhỏ và chỉ thuộc FPT. Ưu tiên hợp lý là xây một test set nhỏ nhưng được người kiểm tra kỹ, gồm ảnh/PDF gốc, transcript chính xác và annotation từng ô số/bảng; sau đó mới mở rộng.

## Tài liệu tham khảo chính thức

- [FinTabNet](https://developer.ibm.com/data/fintabnet/) — bảng trong báo cáo tài chính.
- [PubTabNet repository và mô tả TEDS](https://github.com/ibm-aur-nlp/PubTabNet) — bảng trong tài liệu khoa học.
- [GriTS — Microsoft Research](https://www.microsoft.com/en-us/research/publication/grits-grid-table-similarity-metric-for-table-structure-recognition/) — metric so sánh bảng dạng lưới.
- [DocLayNet](https://github.com/DS4SD/DocLayNet) và [DocBank paper](https://arxiv.org/abs/2006.01038) — layout tài liệu tổng quát.
- [OmniDocBench](https://github.com/opendatalab/OmniDocBench) — benchmark parsing nhiều loại tài liệu.
- [Fox](https://github.com/ucaslcl/Fox) — OCR tài liệu tổng quát, không phải bộ TSR tài chính.
- [VietFinTab trên Hugging Face](https://huggingface.co/datasets/VietFinTabGroup/VietFinTab) — bảng tài chính tiếng Việt; xem license và cấu hình cụ thể trước khi dùng.
- [vnpdf-financial-reports-dataset](https://huggingface.co/datasets/kiethuynhanh/vnpdf-financial-reports-dataset) — dữ liệu ảnh–văn bản tài chính để khảo sát; cần tự kiểm tra chất lượng nhãn.
