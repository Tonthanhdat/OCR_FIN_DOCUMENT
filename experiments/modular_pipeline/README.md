# Project A — Modular OCR Pipeline

## Benchmark VietFinTab

Code tải ảnh/nhãn OCR, chạy baseline pipeline và chấm CER/WER, line exact, numeric-line exact cùng bbox Hmean được mô tả trong [benchmark/README.md](benchmark/README.md). Smoke test 1 mẫu hiện có lưu tại `outputs/benchmark/vietfintab-smoke/`.

## Cấu trúc code

`run_pipeline.py` chỉ giữ CLI, kiểm tra đường dẫn/output và điều phối chế độ chạy. Phần xử lý được chia theo trách nhiệm:

```text
run_pipeline.py          # tham số lệnh và điều phối table/page
pipeline/
  constants.py           # định dạng ảnh, nhãn layout và nhóm vùng chữ
  inputs.py              # nạp ảnh, render từng trang PDF
  models.py              # nạp PaddleOCR và cấu hình model
  common.py              # lưu JSON, đọc output Paddle, xử lý bbox/crop
  table.py               # luồng ảnh crop bảng: OCR phẳng và TableMagic
  page.py                # luồng tài liệu: preprocess, layout, crop, OCR/TSR, ghép CSV/JSON
```

Các module chỉ import PaddleOCR khi thực sự chạy inference; vì vậy `--help` và kiểm tra cú pháp hoạt động cả trước khi cài thư viện.

Hai script chẩn đoán cho mẫu VietFinTab:

- `check_outputs.py`: đọc output và annotation, đối chiếu OCR text/bbox, báo CER/exact match, số liệu và danh sách text; không chạy model, không sửa file. Khi kiểm tra TableMagic mặc định có unwarping, script không so IoU với ảnh gốc vì tọa độ có thể ở hệ ảnh đã biến đổi.
- `run_tablemagic_ablation.py`: chạy lại cùng cấu hình TableMagic nhưng tắt riêng unwarping để kiểm tra hiện tượng cắt mép. Kết quả lưu ở thư mục mới, không ghi đè output cũ.

## Mục tiêu và kiến trúc

Dự án này thử hướng OCR phân rã thành các bước có thể quan sát và thay thế độc lập. Luồng chuẩn:

```text
PDF/ảnh → kiểm tra & render trang → tiền xử lý → layout/table detection
       → crop vùng → text detection/recognition + table structure recognition
       → ghép thứ tự đọc/cấu trúc → xuất JSON/HTML/CSV → đánh giá
```

Mỗi bước cần lưu output trung gian (ảnh đã render, hộp tọa độ, confidence, text, cấu trúc bảng) để biết lỗi bắt đầu ở đâu. Điểm mạnh là dễ debug, đo tốc độ và thay một model riêng lẻ. Rủi ro chính là lỗi dây chuyền: vùng bị cắt sai hoặc bảng bị bỏ sót làm hỏng kết quả nhận dạng sau đó.

## Sơ đồ pipeline được chốt cho nhánh Paddle

```mermaid
flowchart TD
    A[PDF / ảnh báo cáo] --> B[Đọc PDF, render từng trang<br/>hoặc nạp ảnh]
    B --> C[Tiền xử lý trang<br/>PP-LCNet doc orientation<br/>UVDoc chỉ khi cong / méo]
    C --> D[Phát hiện layout + reading order<br/>PP-DocLayoutV4]
    D --> E{Phân loại vùng}
    E -->|Văn bản thường| F[Text detection<br/>PP-OCRv6_medium_det]
    F --> G[Text recognition<br/>PP-OCRv6_medium_rec]
    E -->|Bảng| H[Crop bảng + giữ tọa độ gốc]
    H --> I[PP-TableMagic / TableRecognitionPipelineV2]
    I --> J[Phân loại bảng<br/>PP-LCNet table_cls]
    J --> K[TSR + phát hiện cell<br/>SLANeXt wired / wireless<br/>RT-DETR-L cell detector]
    K --> L[Text detect + recognize bên trong bảng<br/>PP-OCRv5 server det + rec]
    L --> M[Ghép cell ↔ text, xuất HTML / XLSX / JSON]
    G --> N[Ghép reading order<br/>đổi tọa độ crop về trang]
    M --> N
    N --> O[Kiểm tra số liệu + chuẩn hóa output<br/>giữ raw prediction]
    O --> P[Đánh giá: mAP, CER, TEDS / GriTS,<br/>Numeric Exact Match]
```

Luồng trên gồm **6 khâu chính**: nạp/render, tiền xử lý, layout, OCR/TSR theo nhánh, hợp nhất/hậu xử lý, đánh giá. OCR văn bản và bảng dùng nhánh riêng vì OCR trong bảng phải gắn text vào cell; chạy OCR toàn trang một lần rồi xuất text phẳng sẽ làm mất vị trí số theo hàng/cột.

| Khâu                          | Input                                          | Output                                                                                     | Model/công cụ được chọn                                                                                                                                                                                                  |
| ------------------------------ | ---------------------------------------------- | ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1. Nạp và render             | PDF hoặc ảnh trang                           | Ảnh mỗi trang, page ID, kích thước và DPI                                            | PyMuPDF cho PDF có text layer; render trang scan bằng PyMuPDF ở DPI cố định                                                                                                                                              |
| 2. Tiền xử lý               | Ảnh trang                                     | Ảnh đã xoay đúng; ảnh unwarp tùy chọn; ma trận biến đổi tọa độ              | `PP-LCNet_x1_0_doc_ori`; `UVDoc` chỉ bật cho trang cong/méo                                                                                                                                                             |
| 3. Layout và thứ tự đọc   | Ảnh trang đã hiệu chỉnh                   | Polygon/bbox, nhãn region, confidence, thứ tự đọc                                     | `PP-DocLayoutV4` qua module `LayoutDetection` độc lập                                                                                                                                                                   |
| 4a. OCR vùng chữ             | Crop vùng text                                | Text, polygon, confidence                                                                  | `PP-OCRv6_medium_det` + `PP-OCRv6_medium_rec`; model v6 hiện liệt kê tiếng Việt (`vi`) trong danh sách ngôn ngữ                                                                                                  |
| 4b. Nhận dạng bảng          | Crop bảng                                     | Kiểu bảng, cấu trúc hàng/cột, cell boxes, text gắn cell, HTML/XLSX/JSON             | PP-TableMagic / `TableRecognitionPipelineV2`: `PP-LCNet_x1_0_table_cls`, `SLANeXt_wired` và `SLANeXt_wireless`, RT-DETR-L cell detectors, OCR nội bộ `PP-OCRv5_server_det/rec` theo config tài liệu hiện hành |
| 5. Hợp nhất và hậu xử lý | Kết quả vùng text/bảng, mapping crop→page | Bản ghi theo trang giữ layout, cell và source coordinates; cảnh báo số bất thường | Code hậu xử lý có log; không tự sửa số dự đoán                                                                                                                                                                      |
| 6. Đánh giá                 | Prediction và ground truth khớp ID           | Metric riêng từng khâu và end-to-end                                                   | Layout mAP; OCR CER; TSR TEDS/GriTS; Numeric Exact Match                                                                                                                                                                       |

### Vì sao chốt các model này

- **Layout:** dùng `PP-DocLayoutV4` qua module độc lập `LayoutDetection`. Tài liệu Paddle hiện liệt kê V4/V3/V2 và V4 trả nhãn, bbox, confidence cùng thứ tự đọc; do đó V4 vẫn phù hợp với pipeline modular.
- **OCR vùng chữ:** chọn `PP-OCRv6_medium` thay vì mobile/tiny để ưu tiên chất lượng. Tài liệu Paddle liệt kê model v6 hỗ trợ 50 ngôn ngữ, bao gồm Vietnamese (`vi`). Đánh giá thực tế trên dấu tiếng Việt trong báo cáo vẫn là bắt buộc.
- **Bảng:** chọn PP-TableMagic (General Table Recognition v2). Dùng classifier để định tuyến bảng kẻ/không kẻ sang `SLANeXt_wired` hoặc `SLANeXt_wireless`; bảng kẻ có kết quả structure được công bố tốt hơn SLANet/SLANet_plus trên benchmark nội bộ khó của Paddle. Table pipeline hiện mô tả OCR cấu hình `PP-OCRv5_server`, nên giữ v5 ở nhánh này để chạy đúng cấu hình được hỗ trợ; v6 dùng cho vùng văn bản thường.
- **“SOTA” cần hiểu theo benchmark:** release PaddleOCR 3.8.0 (03-12-2026) dùng PaddleOCR-VL-1.8 mặc định và công bố 97.44 trên OmniDocBench v1.6. Đó là mốc VLM/parser tổng quát, không phải bằng chứng rằng modular stack này đứng đầu trên báo cáo tài chính tiếng Việt. Ta chọn model mạnh nhất phù hợp theo từng module, rồi đo trên dữ liệu của mình.

Tham khảo: [PP-StructureV3 modules](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/PP-StructureV3.html), [General OCR / PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/OCR.en.md), [TableRecognitionPipelineV2 / PP-TableMagic](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/table_recognition_v2.en.md), [PaddleOCR-VL-1.8 architecture and benchmark](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.8.en.md).

### Công cụ tham khảo

- **PaddleOCR / PP-StructureV3**: pipeline layout parsing, OCR, nhận dạng bảng và công thức. Đây là lựa chọn khởi đầu phù hợp để có baseline modular thống nhất; ghi rõ phiên bản và cấu hình model vì các phiên bản thay đổi.
- **MinerU**: parser PDF/tài liệu có thể dùng pipeline backend hoặc VLM backend. Có thể đánh giá như một hệ thống parser hoàn chỉnh; nếu nghiên cứu lỗi từng công đoạn, cần xuất/lưu các kết quả trung gian mà backend cung cấp.
- Có thể thay riêng detector/recognizer/table recognizer, nhưng trong thí nghiệm đầu tiên chỉ nên cố định một cấu hình để so sánh công bằng.

## Thử nghiệm đầu tiên trong workspace: PaddleOCR

Với dữ liệu local hiện tại, chọn **PP-TableMagic / `TableRecognitionPipelineV2`** làm điểm chạy đầu tiên vì VietFinTab cung cấp ảnh bảng đã crop, không phải ảnh nguyên trang. Pipeline này trả cấu trúc bảng và OCR theo cell, đồng thời có thể lưu XLSX/HTML/JSON và ảnh visualization. `PP-StructureV3` vẫn là hướng chạy khi có PDF/ảnh nguyên trang; kết quả mặc định của nó không được xem là cùng cấu hình model đã chốt ở sơ đồ nếu chưa khóa cấu hình từng module.

### Cần chuẩn bị gì

- **Runtime**: PaddlePaddle và PaddleOCR bản tương thích; Python hiện có là 3.12, được tài liệu PaddleOCR hỗ trợ. Tạo virtualenv riêng để tránh ảnh hưởng môi trường khác.
- **Thiết bị**: hiện chưa phát hiện NVIDIA GPU; bắt đầu CPU trên 1–5 ảnh để xác nhận pipeline. PP-StructureV3 có thể chạy local trên CPU, nhưng tốc độ có thể thấp. Máy báo khoảng 4 GiB RAM khả dụng ở thời điểm kiểm tra, nên không nên chạy batch lớn đồng thời.
- **Input**: dùng ảnh bảng VietFinTab cho smoke test, ví dụ `data/VietFinTab_FPT/images/FPT/FPT_CN_2023_5.jpg`; JSON tương ứng có OCR text/bbox. Với đánh giá full-page layout cần PDF/ảnh trang gốc, hiện các bộ local không cung cấp cặp nguồn tương ứng cho VietFinTab.
- **Ground truth**: XML của VietFinTab mô tả boxes của bảng/hàng/cột/ô gộp (tùy mẫu); JSON `contents` có OCR token và bbox nhưng chỉ có 62 mẫu hiện local. XML/JSON hiện tại không tự động tạo thành ground truth đầy đủ cho tất cả module của PP-StructureV3.
- **Output**: lưu prediction nguyên bản JSON, HTML, XLSX và ảnh visualization, cùng model/version/config, thời gian chạy và log vào `outputs/`, tách biệt khỏi `data/`.

### Cài và chạy CPU

Tài liệu PaddleOCR hiện hướng dẫn cài PaddlePaddle CPU và nhóm dependency `doc-parser` cho PP-StructureV3. Các lệnh mẫu trong môi trường project:

```bash
cd experiments/modular_pipeline
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install paddlepaddle==3.2.0 \
  -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.venv/bin/python -m pip install 'paddleocr[doc-parser]==3.8.0' pymupdf
```

Chạy mẫu có annotation OCR bằng pipeline lưu output từng bước:

```bash
.venv/bin/python run_pipeline.py \
  ../../data/VietFinTab_FPT/images/FPT/FPT_CN_2023_5.jpg \
  --mode table \
  --device cpu \
  --output-dir outputs/runs/FPT_CN_2023_5
```

Với PDF hoặc ảnh **nguyên trang**, dùng `--mode page`:

```bash
.venv/bin/python run_pipeline.py /path/to/bao-cao.pdf \
  --mode page --dpi 200 --device cpu \
  --output-dir outputs/runs/bao-cao
```

`--mode table` nhận một ảnh crop bảng và lưu riêng OCR văn bản phẳng bằng PP-OCRv6 medium cùng đầu ra TableMagic có cấu trúc ô. `--mode page` chạy render → preprocessing → PP-DocLayoutV4 → crop vùng → OCR vùng chữ/TableMagic vùng bảng → JSON/CSV ghép kết quả. Nhận dạng hướng trang được bật; thêm `--unwarp` để bật UVDoc chỉnh ảnh cong/méo (tốn thêm thời gian CPU). Script nạp các nhóm model lần lượt để hạn chế RAM và in tiến độ theo từng chặng. Model weights tải ở lần chạy đầu. Nếu dùng GPU, cài đúng wheel CUDA theo driver.

Script hiện tạo prediction và intermediate outputs đến bước ghép kết quả. Metric CER/TEDS/GriTS chưa tự chạy: cần đối chiếu ID ảnh và chuẩn hóa ground truth VietFinTab trước để không tính sai; mục “Cách đánh giá” bên dưới mô tả bước nghiên cứu tiếp theo.

### Input và output cụ thể

Input là một file ảnh (`.png`, `.jpg`, `.tif`, `.bmp`, `.webp`) hoặc PDF. PDF được render thành PNG ở DPI đã chọn (mặc định 200). Không truyền folder hoặc batch nhiều file trong một lệnh. Ảnh crop bảng dùng `--mode table`; PDF/ảnh trang đầy đủ dùng `--mode page`.

Ví dụ output cho `--mode table`:

```text
outputs/runs/FPT_CN_2023_5/
  run_manifest.json
  stages/
    01_input/                         # ảnh đầu vào được copy; data nguồn không đổi
    02_ocr_flat/                      # PP-OCRv6 text + boxes + confidence + OCR overlay
    03_table_structure/               # JSON + ảnh + HTML + XLSX TableMagic
```

Với PDF, từng `stages/pages/page_0001/` có `02_preprocess/` (ảnh và góc xoay), `03_layout/` (overlay + JSON boxes/nhãn/confidence), `04_regions/` (crop từng vùng), `05_tables/` (HTML/XLSX/JSON mỗi bảng), `06_text_ocr/` (text/boxes/confidence theo crop), và `07_merged/` (document.json + regions.csv). Ảnh render nằm trong `stages/01_input/rendered_pages/`; PDF nguồn được giữ nguyên tại chỗ.

Mở overlay trong `03_layout` để xem detector khoanh vùng ra sao; đối chiếu crop tại `04_regions`; xem OCR ở `06_text_ocr`; mở HTML/XLSX trong `05_tables` để xem bảng dựng lại. `run_manifest.json` ghi mode, nguồn, số trang/vùng, model, phiên bản thư viện và vị trí các bước. BBox trong CSV là `[xmin, ymin, xmax, ymax]` theo pixel của ảnh đã preprocessing; thứ tự region theo output reading order của PP-DocLayoutV4.

### Có cần API key không?

**Không cần API key, token Hugging Face hay HF CLI.** Script chạy inference local bằng PaddleOCR; cần Internet khi cài package và tải weights lần đầu, nhưng weights công khai được tải từ nguồn Paddle. Nếu máy offline, cần tải weights thủ công rồi cấu hình `model_dir` cho từng module; chưa cần làm việc này để thử pipeline. Paddle hosted/cloud API là phương thức triển khai khác và chỉ cần credentials nếu chọn dịch vụ đó. Không tạo key/API account cho lần thử local này.

**Trạng thái trên máy hiện tại:** virtualenv riêng đã tạo, nhưng chưa cài xong PaddlePaddle. Download CPU wheel (~189 MB) bị chậm/không hoàn chỉnh nên pip báo wheel không hợp lệ; vì vậy chưa có kết quả inference. Script và lệnh chạy đã sẵn sàng để chạy lại khi mạng tải ổn định hơn. Không clone source repo vì clone không giải quyết việc thiếu runtime/model weights.

Để sửa lỗi `ModuleNotFoundError: No module named 'paddleocr'`, chạy các lệnh cài đặt ở trên từ đúng thư mục project. Khi `.venv` đã tồn tại, không cần tạo lại môi trường:

```bash
cd experiments/modular_pipeline
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install paddlepaddle==3.2.0 \
  -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.venv/bin/python -m pip install 'paddleocr[doc-parser]==3.8.0' pymupdf
.venv/bin/python -c 'import paddle, paddleocr; print("paddle", paddle.__version__, "paddleocr", paddleocr.__version__)'
```

Nếu đã activate `.venv`, có thể dùng `python -m pip ...` thay cho `.venv/bin/python -m pip ...`; cần bảo đảm `which python` trỏ vào `experiments/modular_pipeline/.venv/bin/python`.

### Cách đánh giá trên dữ liệu đang có

1. **Smoke test (1–5 ảnh):** xác nhận import, tải model, chạy CPU và đọc được JSON/Markdown.
2. **Đánh giá recognition trên 62 mẫu JSON:** khớp prediction với `contents/*.json` theo bbox/token, tính CER và Numeric Exact Match. Trước đó cần đối chiếu tên ảnh–JSON và quy tắc text normalization.
3. **Đánh giá structure trên XML:** chuyển prediction sang cùng biểu diễn row/column/cell rồi so với annotation; trước hết kiểm tra định nghĩa nhãn XML và ô gộp. Không suy ra TEDS chỉ từ số lượng hàng/cột.
4. **Không dùng ảnh bảng crop để kết luận layout trang:** cần thêm ảnh/PDF trang đầy đủ có annotation vùng layout.
5. **Sau smoke test:** mở rộng toàn bộ ảnh phù hợp, chạy từng cấu hình đã khóa và báo cáo metric + runtime; giữ riêng test split theo báo cáo/năm.

Vì chưa phát hiện GPU, cài dependencies có thể tải nhiều gói và lần đầu chạy còn tải model weights. Không clone repo PaddleOCR là điều kiện bắt buộc cho inference; chỉ cần clone khi cần sửa code, huấn luyện/export model hoặc theo dõi source development.

## Các bước xây dựng thí nghiệm

1. **Chốt nhiệm vụ và mẫu đầu vào.** Bắt đầu bằng ảnh bảng VietFinTab có XML; sau đó mới thử PDF/ảnh trang. Phân biệt PDF có text layer với scan để không quy lỗi cho OCR khi dữ liệu vốn đã có text.
2. **Lập manifest và split cố định.** Mỗi mẫu lưu ID, đường dẫn ảnh/PDF, công ty, năm, báo cáo, trang/bảng và nguồn nhãn. Chia theo báo cáo hoặc công ty/năm để tránh cùng báo cáo lọt vào train lẫn test.
3. **Xây bộ nạp và chuẩn hóa ảnh.** Render PDF ở DPI cố định, ghi kích thước và transform tọa độ; thử xoay/deskew/denoise như các cấu hình riêng. Không ghi đè ảnh nguồn.
4. **Chạy baseline nguyên trạng.** Chạy PP-StructureV3 hoặc MinerU với mặc định đã khóa phiên bản; lưu JSON/HTML cùng log thời gian, RAM/VRAM, thiết bị và cấu hình.
5. **Lưu kết quả từng module.** Lưu layout boxes, crop ảnh, OCR tokens/boxes, table structure và bảng đầu ra. Kiểm tra thủ công một số lỗi như cắt thiếu viền, đọc nhầm cột, mất dấu âm và nhầm dấu thập phân.
6. **Đánh giá theo thành phần.** Layout/detection: mAP hoặc Hmean theo protocol rõ ràng; OCR: CER/WER; bảng: TEDS, TEDS-Struct và/hoặc GriTS; số liệu: Numeric Exact Match theo quy tắc chuẩn hóa đã công bố. Báo cáo cả end-to-end và chẩn đoán module nếu có ground truth tương ứng.
7. **Làm ablation có kiểm soát.** Thay một thành phần mỗi lần (ví dụ detector hoặc recognizer), chạy cùng split và cùng preprocessing; không sửa threshold dựa trên test set.
8. **Phân tích lỗi và tài nguyên.** Chia lỗi thành bỏ sót vùng, crop, thứ tự đọc, ký tự/dấu tiếng Việt, số/dấu phân cách, cấu trúc/ô gộp. Báo cáo throughput, latency và peak VRAM cùng chất lượng.

## Dataset trong workspace và khả năng dùng

`data` trong project là symlink tới `../../data` ở thư mục workspace, không phải bản sao. Annotation VietFinTab_FPT XML phù hợp thử cấu trúc bảng; JSON OCR chỉ có ở một phần nhỏ. `ocr_annual_financials` hiện là text OCR, thiếu ảnh/PDF nguồn trong bản local đã kiểm tra nên không dùng để tính CER. Bộ vnpdf có 401 mẫu ảnh–text, cần kiểm tra nhãn trước khi dùng làm ground truth.

Trước khi tuyên bố kết quả, tạo một test set tài chính tiếng Việt có ảnh nguồn và annotation người kiểm tra: vùng bảng, cell grid/ô gộp, nội dung từng ô, nhất là số liệu. Các benchmark công khai tổng quát không thay thế đánh giá này.

## Baseline/SOTA tham khảo

- **PaddleOCR 3.x, PP-StructureV3**: modular baseline có tài liệu sử dụng và pipeline rõ ràng. [Tài liệu PP-StructureV3](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PP-StructureV3.html).
- **MinerU**: parser tài liệu/PDF hỗ trợ pipeline và VLM backend; xem [repository](https://github.com/opendatalab/MinerU) và [technical report](https://arxiv.org/abs/2409.18839). MinerU 2.5 là mốc tham khảo mạnh, nhưng kết quả benchmark do nhóm phát hành công bố cần được xem là kết quả của họ, không mặc nhiên là kết quả trên báo cáo tiếng Việt.
- **PP-StructureV3 vs VLM parsing**: so sánh theo cùng tập test, độ phân giải và điều kiện phần cứng; dùng OmniDocBench để đối chiếu hệ thống tổng quát, nhưng cần test riêng trên tài liệu tài chính Việt Nam.

SOTA thay đổi nhanh. Tại thời điểm cập nhật README (08-12-2026), PaddleOCR thông báo bản 3.8.0 và PaddleOCR-VL-1.8; release notes nêu 97.44% trên OmniDocBench v1.6. Đây là benchmark tài liệu tổng quát và số liệu của nhà phát triển, không chứng minh tốt nhất cho bộ tài chính tiếng Việt. [Official releases](https://github.com/PaddlePaddle/PaddleOCR/releases).

## Cách chạy và quản lý kết quả

Thư mục hiện là scaffold nghiên cứu, chưa cài pipeline riêng và chưa chạy model. Khi triển khai, lưu cấu hình, phiên bản package/model, câu lệnh, logs và output mỗi run trong thư mục kết quả riêng; không ghi output đè lên `../data`.

Nên tạo cấu trúc như sau khi bắt đầu chạy:

```text
modular_pipeline/
  configs/       # cấu hình phiên bản/model
  manifests/     # split và metadata
  outputs/       # kết quả theo run (không phải ground truth)
  reports/       # metric và phân tích lỗi
```
