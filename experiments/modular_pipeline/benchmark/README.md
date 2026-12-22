# Benchmark OCR trên VietFinTab

Thư mục này tạo một vòng benchmark có thể lặp lại: tải đúng các cặp ảnh–nhãn OCR từ VietFinTab, chạy các nhánh OCR hiện có trong `experiments/modular_pipeline`, rồi chấm prediction và lưu báo cáo JSON/CSV.

## VietFinTab đo được gì?

[VietFinTab trên Hugging Face](https://huggingface.co/datasets/VietFinTabGroup/VietFinTab) là bộ dữ liệu bảng tài chính tiếng Việt, có 10.4k mẫu bảng trong split `train`. Mỗi mẫu có ảnh bảng đã crop và nhãn cấu trúc XML; khoảng 1,000 mẫu có thêm `contents/...json` với text và bbox cho từng dòng OCR. Bản local hiện kiểm tra được có 705 ảnh, 62 JSON OCR và 704 XML.

Benchmark ở đây chỉ lấy mẫu có đủ **ảnh + JSON `content_file`**. Do đó nó đo OCR trên ảnh bảng crop, không đo layout detection toàn trang, render PDF, hay chất lượng trên PDF nguồn. XML có thể dùng cho benchmark cấu trúc bảng riêng, nhưng không được đưa vào CER. Dataset card ghi license CC BY-NC 4.0; kiểm tra điều khoản này trước khi dùng thương mại.

## Metrics

- **CER**: Levenshtein character errors / số ký tự trong ground truth, trên dòng được ghép theo bbox. Báo cáo macro trung bình theo ảnh.
- **WER**: word edit distance / số từ GT, trên dòng ghép, macro theo ảnh. Dấu câu và tokenization chịu ảnh hưởng bởi quy tắc tách theo khoảng trắng.
- **Line exact match**: tỷ lệ dòng ghép có text bằng hoàn toàn sau Unicode NFC và gộp khoảng trắng.
- **Numeric-line exact**: line exact riêng cho dòng GT có ít nhất một chữ số; giữ nguyên dấu âm, dấu chấm/phẩy và ký hiệu. Không xóa ký tự số để “nới” tiêu chuẩn.
- **Detection Hmean/P/R @ IoU 0.5**: ghép một-một giữa bbox GT/prediction bằng Hungarian assignment, IoU của hình chữ nhật trục song song bao quanh polygon. Đây là Hmean bbox thực dụng, không phải polygon-IoU protocol chính thức của một benchmark detector.
- **End-to-end CER**: CER có tính lỗi detection; GT bị bỏ sót bị tính toàn bộ ký tự là lỗi, prediction thừa bị tính toàn bộ ký tự prediction là lỗi. Báo cáo macro theo ảnh.

TableMagic có thể unwarp ảnh; nếu vậy tọa độ prediction không cùng hệ tọa độ ảnh nguồn. Vì thế không diễn giải metric detection của nhánh `tablemagic` nếu chưa xác minh tọa độ. `flat` là baseline chính để chấm OCR và bbox trên ảnh gốc. TEDS/GriTS không được tính ở đây vì cần ground truth cấu trúc bảng và protocol tương ứng; OCR JSON không đủ.

## Cài đặt

Python 3.10–3.12 được khuyến nghị. PaddlePaddle phải khớp CPU/CUDA của máy; cài PaddlePaddle trước theo [hướng dẫn chính thức](https://www.paddlepaddle.org.cn/en/install/quick) rồi cài requirements:

```bash
cd experiments/modular_pipeline/benchmark
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Cài đúng PaddlePaddle CPU hoặc GPU trước; lệnh phụ thuộc phiên bản CUDA/OS.
python -m pip install -r requirements.txt
```

Nếu môi trường PaddleOCR hiện có nằm ở `experiments/modular_pipeline/.venv`, không cần tạo env thứ hai: dùng đường dẫn Python đó để gọi các script. Hungarian assignment được cài trực tiếp trong evaluator, không cần thư viện tối ưu hóa riêng. Inference và weights chạy local; không cần Hugging Face token/API key, nhưng cần Internet lần đầu tải dataset và model weights.

## 1. Tải data

Mặc định chỉ tải metadata, ảnh và JSON của những mẫu có nhãn OCR (xấp xỉ 1,000 ảnh, con số thực tế in ra khi chạy). Không tải XML vì metrics OCR không dùng XML:

```bash
python download_vietfintab.py \
  --output-dir ../../data/VietFinTab_benchmark
```

Lệnh tải toàn bộ ảnh, JSON OCR và XML (xấp xỉ 10,383 ảnh/XML; dung lượng tùy repo):

```bash
python download_vietfintab.py \
  --output-dir ../../data/VietFinTab_full \
  --all-images
```

Script chỉ thêm file vào destination; có thể chạy lại để tiếp tục. Nó không ghi vào hoặc xóa `data/VietFinTab_FPT` hiện có. Khi download hoàn tất, kiểm tra số cặp hợp lệ bằng runner; dataset card không cung cấp split test độc lập—hiện có một split `train`.

## 2. Chạy pipeline

Chạy trước 5 mẫu để kiểm tra tải model, output và resource:

```bash
python run_benchmark.py \
  --dataset ../../data/VietFinTab_benchmark \
  --output-dir outputs/benchmark/vietfintab-smoke \
  --device cpu --limit 5 --branches both
```

Chạy toàn bộ cặp ảnh–JSON đã tải:

```bash
python run_benchmark.py \
  --dataset ../../data/VietFinTab_benchmark \
  --output-dir outputs/benchmark/vietfintab-full \
  --device cpu --branches both
```

Các tham số chính:

- `--branches flat`: PP-OCRv6 medium detector + recognizer, nhánh OCR phẳng đang dùng trong `pipeline/table.py`.
- `--branches table`: `TableRecognitionPipelineV2` / PP-TableMagic, giữ HTML/XLSX/JSON/ảnh output.
- `--branches both`: chạy cả hai; mô hình được nạp một lần rồi tái sử dụng trong tiến trình.
- `--limit N` và `--start N`: chạy một đoạn nhỏ/tiếp tục thủ công. Mỗi run ghi `manifest.json`; output đã có thì cần thư mục mới hoặc `--overwrite`.
- `--device cpu` hoặc `--device gpu:0`, nếu PaddlePaddle GPU đã cài và nhận đúng CUDA.

Không nên lấy vài mẫu `--limit` làm kết quả nghiên cứu cuối. Đây chỉ là smoke test. Dataset không có test split chính thức, nên hãy ghi rõ protocol. Để so sánh model, dùng cùng danh sách mẫu, giữ test set cố định, và không tinh chỉnh threshold/tiền xử lý trên test.

Ví dụ cấu trúc output:

```text
outputs/benchmark/vietfintab-full/
  manifest.json
  flat/<sample-id>/result_01/prediction.json
  flat/<sample-id>/result_01/...
  tablemagic/<sample-id>/result_01/prediction.json
  tablemagic/<sample-id>/result_01/*.html|*.xlsx|...
```

## 3. Chấm điểm

Từ thư mục `experiments/modular_pipeline`:

```bash
python benchmark/evaluate_ocr.py \
  --run-dir outputs/benchmark/vietfintab-full \
  --iou 0.5
```

Kết quả:

- `metrics.json`: tổng hợp hai nhánh và kết quả theo mẫu.
- `metrics_per_sample.csv`: mở trong Excel/LibreOffice để lọc lỗi theo ảnh.

Đọc các metric như sau: CER/WER càng thấp càng tốt; exact match và Hmean càng cao càng tốt. CER matched chỉ đo chữ khi bbox prediction đã ghép được với GT; end-to-end CER phạt cả dòng thiếu và prediction dư. Numeric-line exact rất nghiêm, phù hợp số liệu tài chính. Hmean được tính từ box precision/recall tại IoU 0.5.

## Giới hạn và cách dùng kết quả

VietFinTab là lựa chọn tốt trong workspace này để benchmark OCR **trên bảng tài chính tiếng Việt**, vì nó cung cấp ảnh bảng và annotation OCR cho một subset. Nó không phải benchmark end-to-end cho PDF báo cáo: ảnh bảng đã được crop sẵn, không có trang PDF nguồn/ground truth layout tương ứng trong split này. Cũng không nên tuyên bố score của 62 mẫu local đại diện cho toàn bộ bộ dữ liệu.

PP-OCRv6 flat là baseline OCR phù hợp hơn để so CER/WER tiếng Việt. TableMagic là nhánh parsing bảng kèm OCR/structure và được lưu để xem định tính; OCR nội bộ cấu hình `PP-OCRv5_server_rec` có phạm vi ngôn ngữ khác với multilingual recognizer, nên score của nó cần được báo cáo như cấu hình nguyên bản, không gọi là baseline tối ưu tiếng Việt. Hãy ghi version PaddleOCR, thiết bị, commit/config, số mẫu và metric protocol cho mỗi lần chạy.
