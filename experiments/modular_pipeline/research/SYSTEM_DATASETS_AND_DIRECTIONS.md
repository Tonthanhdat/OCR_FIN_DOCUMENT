# Hệ thống hiện tại, dữ liệu và hướng nghiên cứu

Tài liệu này mô tả trạng thái của nhánh **Modular OCR Pipeline** trong workspace, các bộ dữ liệu đang có hoặc nên cân nhắc, và các hướng nghiên cứu có thể phát triển từ những paper trong [PAPER_REVIEW.md](PAPER_REVIEW.md). Trạng thái và số lượng file local được kiểm tra ngày 17-12-2026; dữ liệu trong thư mục data được giữ nguyên.

## 1. Mục tiêu nghiên cứu

Mục tiêu là khảo sát OCR và phân tích bảng trong báo cáo tài chính, đặc biệt là tài liệu tiếng Việt. Đây không chỉ là nhận dạng ký tự. Một hệ thống end-to-end phải tìm đúng trang và vùng bảng, cắt không mất nội dung, nhận ra hàng/cột/ô gộp, gắn text vào đúng ô, rồi bảo toàn chính xác các giá trị số.

Thiết kế hiện tại theo **modular pipeline**: chia công việc thành các bước độc lập, lưu đầu ra trung gian và dùng nhánh riêng cho vùng chữ và vùng bảng. Nhờ vậy có thể quy lỗi về một giai đoạn, nhưng lỗi layout/crop cũng có thể truyền xuống các giai đoạn sau.

## 2. Kiến trúc và trạng thái code

Code nằm trong experiments/modular_pipeline/. run_pipeline.py quản lý tham số dòng lệnh, kiểm tra input/output và chọn mode. Phần xử lý được chia trong pipeline/inputs.py, models.py, common.py, page.py và table.py.

### Mode page: PDF hoặc ảnh nguyên trang

```text
PDF → render từng trang → orientation preprocessing → layout detection
    → crop regions → định tuyến
       ├─ bảng → TableMagic: loại bảng → cấu trúc/cell → OCR → HTML/XLSX/JSON
       ├─ text → PP-OCRv6: text detection → text recognition → JSON/overlay
       └─ nhãn chưa hỗ trợ → lưu crop/nhãn, chưa chạy OCR
    → regions.csv + document.json + run_manifest.json
```

| Giai đoạn         | Input và xử lý                                                                                                                                                  | Model/công cụ                                                                                                                                 | Output                                            |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| Nạp PDF            | PyMuPDF duyệt từng trang và render PNG theo DPI; mặc định 200 DPI, alpha=False. PDF có text layer hiện cũng bị rasterize, chưa trích xuất text layer. | PyMuPDF, xử lý xác định chứ không phải model.                                                                                           | Một PNG mỗi trang.                              |
| Tiền xử lý trang | Phân loại hướng trang; lưu ảnh tiền xử lý để làm input layout.                                                                                         | DocPreprocessor, PP-LCNet_x1_0_doc_ori; UVDoc chỉ bật bằng --unwarp.                                                                         | Ảnh tiền xử lý và JSON cấu hình/góc xoay. |
| Layout              | Dự đoán nhãn region, confidence, tọa độ và reading order.                                                                                                  | LayoutDetection, PP-DocLayoutV4.                                                                                                                | JSON prediction và ảnh overlay.                 |
| Crop                | Quy đa giác về hình chữ nhật bao ngoài [xmin, ymin, xmax, ymax], clamp vào biên ảnh, crop bằng Pillow; hiện không padding.                            | Xử lý hình học ảnh truyền thống, không phải model.                                                                                     | Crop PNG và bbox region.                         |
| OCR vùng chữ      | Crop có nhãn phù hợp được nhận dạng độc lập; orientation/unwarp/textline orientation bị tắt trong OCR vùng.                                         | PP-OCRv6_medium_det + PP-OCRv6_medium_rec.                                                                                                      | JSON text/boxes/scores và overlay.               |
| Bảng               | Crop có nhãn table hoặc table rotated giả định đã là bảng; layout detection bên trong bị tắt.                                                         | PP-TableMagic / TableRecognitionPipelineV2: PP-LCNet_x1_0_table_cls; SLANeXt_wired/wireless; RT-DETR-L cell detectors; PP-OCRv5_server_det/rec. | JSON, ảnh cell/overlay, HTML và XLSX.           |
| Tổng hợp          | Ghi region, route, bbox và đường dẫn output theo trang.                                                                                                       | Python/CSV/JSON; chưa có model.                                                                                                               | regions.csv, document.json, manifest.             |

Tài liệu Paddle mô tả PP-DocLayoutV4 là model layout dự đoán lớp, biên vùng và thứ tự đọc. PP-OCRv6 được liệt kê hỗ trợ tiếng Việt; khả năng đó không thay thế việc đánh giá trên dữ liệu tài chính của nghiên cứu. [PP-DocLayoutV4](https://www.paddleocr.ai/latest/en/version3.x/module_usage/layout_analysis.html) · [PP-OCRv6](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html)

document.json hiện **không** nối toàn bộ text OCR thành một bản chép tài liệu, và regions.csv lưu đường dẫn tới output region thay vì nhúng nội dung nhận dạng. Vì thế 07_merged là danh mục kết quả theo region, chưa phải kết quả end-to-end đã chuẩn hóa/ghép theo thứ tự đọc. Các nhãn không khớp quy tắc route hiện được đánh dấu unprocessed.

### Mode table: ảnh crop một bảng

Mode này nhận một ảnh bảng riêng và chạy hai nhánh trên cùng ảnh: OCR phẳng PP-OCRv6 để xem text/boxes; TableMagic để dựng cấu trúc bảng. Hai nhánh không được hợp nhất hoặc deduplicate tự động. Output được lưu ở stages/02_ocr_flat/ và stages/03_table_structure/.

### Lần chạy PDF hiện có

Input 235b2876_1792976300.pdf có 5 trang. Đã chạy ở CPU, mặc định 200 DPI; ảnh render mỗi trang có kích thước 1654×2339 RGB. Tổng thời gian trong manifest khoảng 414.9 giây, với Python 3.12.3, PaddleOCR 3.8.0, PaddlePaddle 3.2.0. Các trang đều có góc xoay dự đoán 0 và unwarping của DocPreprocessor tắt.

| Trang           | Layout regions |        Bảng | Route OCR chữ | Chưa định tuyến |
| --------------- | -------------: | -----------: | -------------: | ------------------: |
| 1               |             19 |            3 |              9 |                   7 |
| 2               |              5 |            3 |              1 |                   1 |
| 3               |             21 |            3 |              9 |                   9 |
| 4               |             37 |            3 |             23 |                  11 |
| 5               |             24 |            3 |              9 |                  12 |
| **Tổng** |  **106** | **15** |   **51** |        **40** |

Đây là số lượng prediction/route, không phải độ chính xác. Lần chạy chưa được chấm với ground truth layout và nội dung cho PDF này. Cần kiểm tra overlay và crop, nhất là 40 vùng chưa được route.

Một điểm cấu hình cần lưu ý: --unwarp điều khiển DocPreprocessor, còn hàm tạo TableMagic hiện không truyền rõ use_doc_unwarping; TableMagic vì vậy có thể dùng mặc định nội bộ. Khi so sánh cần khóa cấu hình này và ghi nhận tọa độ crop/table. Mode page đã chạy trên PDF ví dụ, nhưng hiện vẫn là prototype, chưa được đánh giá định lượng end-to-end.

## 3. Dataset đang có và đề xuất sử dụng

| Dataset                                         | Hiện trạng local / nội dung                                                                                                                                                                                                                                                                                                                                                   | Vai trò nên dùng                                                                                                                                                                                | Hạn chế cần ghi rõ                                                                                                                                                                                                      |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **VietFinTab**                            | Local tại data/VietFinTab_FPT/: 705 ảnh bảng, 704 XML cấu trúc, 62 JSON nội dung OCR. Dataset card hiện công bố 10,383 ảnh và XML, 1,000 JSON content labels, 13 doanh nghiệp Việt Nam giai đoạn 2023–2025; local là bản tải một phần và hiện thiếu một XML so với số ảnh. [Dataset card](https://huggingface.co/datasets/VietFinTabGroup/VietFinTab) | Bộ chính cho TSR/OCR bảng Việt ngữ. Dùng XML cho cấu trúc; JSON cho OCR trên subset có text. Chọn split theo công ty/báo cáo/năm để hạn chế leakage.                            | Content label chỉ có subset; cần xác minh mapping ID và annotation trước khi chấm. License CC BY-NC 4.0: phù hợp nghiên cứu phi thương mại theo điều khoản; kiểm tra thêm quyền của báo cáo nguồn. |
| **OCR Annual Financials**                 | data/ocr_annual_financials/, khoảng 2.8 GB và 54,714 file local. Chủ yếu là cây thư mục theo mã doanh nghiệp/năm/báo cáo với text OCR trích xuất; local hiện không có cặp PDF/ảnh gốc tương ứng được xác nhận cho toàn bộ text.                                                                                                                  | Có thể khảo sát corpus tiếng Việt, định dạng báo cáo và tạo từ vựng/synthetic text; không dùng làm ground truth image-to-text nếu thiếu ảnh gốc và kiểm chứng thủ công. | Văn bản trích xuất sẵn không cho biết lỗi OCR ban đầu hay căn chỉnh trang/đoạn.                                                                                                                               |
| **Financial Report Dataset Demo / vnpdf** | data/vnpdf-financial-reports-dataset/: dataset card khai báo 401 ví dụ trang, mỗi ví dụ gồm ảnh trang, text, report ID và page number; license ghi MIT. [Dataset card](https://huggingface.co/datasets/kiethuynhanh/financial-report-dataset-demo)                                                                                                                       | Có thể dùng thử page-level OCR hoặc phát triển tập kiểm tra PDF tiếng Việt sau khi kiểm tra chất lượng text và matching ảnh-text.                                                 | Card mô tả text đã được trích xuất và làm sạch, không bảo đảm là ground truth OCR được người hiệu đính. Cần audit trước khi tính CER.                                                          |
| **FinTabNet**                             | Dataset tài chính từ báo cáo thường niên doanh nghiệp Mỹ/S&P 500, có chú thích cấu trúc và cell; được giới thiệu trong GTE. [Paper](https://openaccess.thecvf.com/content/WACV2021/papers/Zheng_Global_Table_Extractor_GTE_A_Framework_for_Joint_Table_Identification_and_Cell_Structure_Recognition_Using_Visual_Context_WACV_2021_paper.pdf)               | Benchmark/so sánh transfer cho TSR tài chính; nghiên cứu lỗi trên bảng tài chính dù khác ngôn ngữ.                                                                                   | Không phải tài chính Việt ngữ; không thay thế VietFinTab.                                                                                                                                                           |
| **PubTabNet**                             | 568K ảnh bảng khoa học với biểu diễn HTML; paper đề xuất TEDS. [Paper](https://arxiv.org/abs/1911.10683)                                                                                                                                                                                                                                                                 | So sánh TSR end-to-end và kiểm tra metric TEDS.                                                                                                                                                 | Phần lớn là bảng khoa học, không phải báo cáo tài chính; transfer domain có thể kém.                                                                                                                          |
| **PubTables-1M**                          | Gần một triệu bảng khoa học, có annotation bảng/hàng/cột/cell và bước chuẩn hóa cấu trúc. [Paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Smock_PubTables-1M_Towards_Comprehensive_Table_Extraction_From_Unstructured_Documents_CVPR_2022_paper.pdf)                                                                                                | Học cách thiết kế annotation/quality control; tham khảo detection và TSR; dùng cùng GriTS.                                                                                                 | Nguồn chính là bài khoa học, không chuyên tài chính Việt.                                                                                                                                                         |
| **DocLayNet**                             | 80,863 trang tài liệu với 11 lớp layout; repository cung cấp ảnh PNG và PDF trang tương ứng. [Paper](https://arxiv.org/abs/2206.01062), [repository/dữ liệu](https://github.com/DS4SD/DocLayNet)                                                                                                                                                                       | Benchmark/fine-tuning layout tổng quát; học quy trình tính mAP và kiểm tra domain shift.                                                                                                    | Không chuyên riêng báo cáo tài chính Việt.                                                                                                                                                                          |
| **ICDAR 2023 Robust Layout Segmentation** | Competition test cho corporate documents, reports, manuals, patents và các tài liệu khác. [Paper](https://arxiv.org/abs/2305.14962), [thông tin challenge](https://ds4sd.github.io/icdar23-doclaynet/task/)                                                                                                                                                                  | Đánh giá robustness/layout trên trang nguyên vẹn, bổ sung cho DocLayNet.                                                                                                                    | Cần kiểm tra điều khoản tải và định dạng annotations theo nhu cầu.                                                                                                                                               |

**Khuyến nghị dataset:** dùng VietFinTab làm dataset chính cho bảng tiếng Việt; dùng FinTabNet/PubTabNet/PubTables-1M để so sánh benchmark và phương pháp; dùng DocLayNet/ICDAR cho layout trang. Với OCR toàn trang, audit VNPDF rồi mới dùng. OCR Annual Financials phù hợp làm corpus phụ trợ chứ chưa phải gold OCR benchmark.

## 4. Hướng nghiên cứu đề xuất

### Hướng A — Xây benchmark lỗi và baseline đáng tin cậy

1. Khóa phiên bản code, model, DPI, device, unwarp và config; lưu manifest cho từng run.
2. Tạo split theo report/company/year, không chia ngẫu nhiên các bảng cùng báo cáo giữa train và test.
3. Trên PDF: gán nhãn một tập nhỏ nhưng kiểm tra kỹ gồm table/text/heading/footer/seal, để đo layout mAP@0.5:0.95 và recall phát hiện bảng.
4. Trên VietFinTab: dùng XML để đánh giá cấu trúc; dùng JSON subset để đánh giá text/boxes.
5. Báo cáo metric riêng: OCR detection Hmean/box recall, CER, exact string; Numeric Exact Match cho số liệu; TEDS và TEDS-Struct/GriTS cho TSR; runtime và tỷ lệ vùng bị bỏ qua.

### Hướng B — Phân tích lỗi dây chuyền

Lập bảng lỗi theo các tầng: PDF render → orientation → layout → crop → OCR detection → recognition → table structure → routing/output. Với từng lỗi, phân biệt lỗi model và lỗi code/hậu xử lý. Kiểm tra trước vùng chưa định tuyến, crop sát biên, bbox, confidence, sai số dấu tiếng Việt và số có dấu phân cách hàng nghìn/thập phân.

### Hướng C — Ablation có kiểm soát

Mỗi thí nghiệm chỉ đổi một yếu tố: DPI 150/200/300; padding crop; ngưỡng layout; bật/tắt unwarping trong từng module; model OCR; hoặc quy tắc route cho footnote/header. Dùng cùng tập test và giữ ảnh overlay/crop để giải thích thay đổi metric. Đặc biệt thống nhất use_doc_unwarping giữa preprocessing trang và TableMagic.

### Hướng D — Điều chỉnh cho tiếng Việt và số liệu tài chính

Sau khi xác định lỗi nằm ở recognition, thử fine-tune recognizer bằng dữ liệu được kiểm chứng hoặc synthetic text có dấu tiếng Việt, ký hiệu kế toán và số liệu dài. Tạo test riêng cho số âm trong ngoặc, dấu chấm/phẩy, phần trăm, ngày tháng và đơn vị. Giữ cả raw OCR lẫn giá trị chuẩn hóa; không tự động “sửa” số chỉ dựa vào ngữ cảnh nếu chưa đánh giá riêng.

### Hướng E — So sánh PDF text layer với OCR ảnh

Với PDF sinh từ phần mềm, thử trích text/vector coordinates trực tiếp và so với OCR ảnh render. Với PDF scan, dùng nhánh OCR. Một hệ thống hybrid có thể chọn nguồn theo trang hoặc vùng, nhưng cần benchmark riêng trên PDF sinh số và PDF scan để tránh trộn sai tọa độ hoặc thứ tự đọc.

## 5. Thứ tự thực hiện thực tế

1. Hoàn tất kiểm kê/mapping VietFinTab local và xác minh annotation.
2. Chấm baseline mode table trên một tập mẫu đủ đa dạng; chưa fine-tune.
3. Tạo gold subset cho PDF và đo layout/crop/routing.
4. Sửa các lỗi pipeline có bằng chứng, rồi chạy ablation.
5. Chỉ fine-tune model ở module có metric cho thấy là nút thắt.
6. So sánh modular với một VLM/parser end-to-end trên cùng test set, cùng DPI và cùng quy tắc hậu xử lý.

## Tài liệu tham khảo

- [PAPER_REVIEW.md](PAPER_REVIEW.md) — phân tích 9 paper theo vấn đề, phương pháp, đóng góp, giới hạn và ứng dụng.
- [README của modular pipeline](../README.md) — hướng dẫn code, cài đặt và chạy.
