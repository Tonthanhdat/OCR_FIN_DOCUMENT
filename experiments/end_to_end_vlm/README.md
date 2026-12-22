# Project B — End-to-End Vision-Language OCR

## Mục tiêu và kiến trúc

Dự án này đánh giá các mô hình nhìn ảnh và sinh trực tiếp nội dung có cấu trúc (Markdown/HTML/JSON), thay vì cố định một chuỗi detector → recognizer → table parser:

```text
PDF/ảnh trang hoặc crop bảng → chia trang/crop có kiểm soát → VLM + prompt/schema
                            → Markdown/HTML/JSON → kiểm tra định dạng → đánh giá
```

VLM có thể tận dụng ngữ cảnh trang và quan hệ hàng/cột, nhưng đầu ra tự sinh có thể bỏ sót, tự điền hoặc sửa số liệu. Bảng dài/độ phân giải cao có thể cần chia trang/crop; khi đó phải giữ tọa độ và mapping về trang gốc. Dùng schema và kiểm tra cấu trúc để phát hiện output lỗi, nhưng validator không thể chứng minh nội dung được nhận đúng.

## Các bước xây dựng thí nghiệm

1. **Định nghĩa bài toán và output chuẩn.** Chọn OCR toàn trang, chuyển bảng thành HTML/Markdown hay JSON từng cell. Với báo cáo tài chính, định nghĩa cách biểu diễn ô gộp, ô trống, nhiều dòng, dấu ngoặc âm và đơn vị.
2. **Chuẩn bị tập mẫu và split.** Dùng cùng manifest/test set với nhánh modular. Chia theo báo cáo/công ty/năm; giữ ảnh/PDF nguồn, transcript và annotation chuẩn độc lập với prediction.
3. **Tạo test harness cố định.** Ghi phiên bản model, processor, prompt, kích thước ảnh, độ phân giải/crop, sampling parameters, hardware, thời gian và peak VRAM. Không thay prompt theo từng mẫu test.
4. **Chạy prompt baseline.** Yêu cầu chép nguyên văn/giữ số, không suy luận hay tính lại; yêu cầu schema rõ ràng. Lưu raw output trước mọi hậu xử lý.
5. **Xử lý trang/bảng dài.** So sánh ảnh nguyên trang với crop bảng và tile overlap. Ghi cách nối các phần, loại bỏ vùng chồng lặp và giữ thứ tự đọc; kiểm tra các bảng nhiều trang riêng.
6. **Kiểm tra định dạng và độ tin cậy.** Parse HTML/JSON, kiểm tra số hàng/cột và cell bắt buộc; phát hiện output rỗng, lặp hoặc không hợp lệ. Mọi sửa tự động phải được ghi log, không âm thầm sửa giá trị.
7. **Đánh giá nội dung và cấu trúc.** CER/edit distance cho văn bản; TEDS và TEDS-Struct/GriTS cho bảng; Numeric Exact Match theo cell cho số liệu. Báo cáo cả tỷ lệ output parse được và lỗi hallucination/omission.
8. **So sánh công bằng với modular.** Cùng tập mẫu, ground truth, split, tiêu chí và điều kiện tài nguyên. Báo cáo latency/ảnh, throughput, peak VRAM và khả năng chạy ở độ phân giải tương ứng.
9. **Kiểm tra độ ổn định.** Chạy lại khi model có decoding không xác định; đánh giá consistency của số liệu lặp, bảng nhiều trang, scan lệch/mờ và prompt biến thể đã định trước.

## Dữ liệu trong workspace và khả năng dùng

`data` trong project là symlink tới `../../data`, dùng chung các bộ dữ liệu hiện tại. `VietFinTab_FPT` hữu ích cho thử nghiệm bảng nhưng chỉ 62 JSON có nội dung OCR; XML còn lại thiên về cấu trúc. vnpdf có 401 mẫu ảnh–text để khảo sát, cần audit nhãn. Các tệp `.txt` trong `ocr_annual_financials` không có ảnh gốc trong bản local nên không thể dùng làm test OCR hình ảnh.

Để đo được hallucination và Numeric EM cần một tập gold nhỏ nhưng được kiểm tra kỹ: ảnh gốc, bảng tham chiếu, text từng cell, quan hệ hàng/cột và dấu hiệu số quan trọng. VLM không nên được chấm chỉ bằng cách đọc câu trả lời có vẻ hợp lý.

## Mô hình và SOTA tham khảo

Chọn các mốc theo mục tiêu, không coi mọi VLM là cùng một loại mô hình:

- **GOT-OCR 2.0**: mô hình OCR end-to-end tổng quát, hữu ích làm mốc nghiên cứu; [repository](https://github.com/Ucas-HaoranWei/GOT-OCR2.0), [paper](https://arxiv.org/abs/2409.01704).
- **Qwen2.5-VL**: VLM đa dụng có khả năng OCR và hiểu tài liệu; dùng như baseline VLM tổng quát, không phải chuyên gia tài chính. [Thông báo chính thức](https://qwenlm.github.io/blog/qwen2.5-vl/).
- **SmolDocling-256M**: mô hình nhỏ chuyên chuyển đổi tài liệu đa phương thức, đáng thử khi tài nguyên hạn chế; [paper ICCV 2025](https://arxiv.org/abs/2503.11576).
- **MinerU 2.5**: parser chuyên tài liệu, có backend VLM; hữu ích làm đối chứng chuyên biệt cho parsing PDF, dù cách tổ chức dự án này xếp nó vào hệ thống parser lai chứ không phải VLM thuần.
- **PaddleOCR-VL**: mô hình parsing tài liệu chuyên biệt; theo release chính thức mới nhất lúc cập nhật README, PaddleOCR-VL-1.8 được công bố đạt 97.44% OmniDocBench v1.6. Cần coi đây là mốc benchmark tổng quát do nhóm phát hành báo cáo, sau đó tự đo trên test tài chính Việt Nam. [PaddleOCR releases](https://github.com/PaddlePaddle/PaddleOCR/releases).

Các điểm benchmark không thể so trực tiếp nếu khác phiên bản, split, prompt, độ phân giải hoặc protocol. Kết quả trên OmniDocBench chỉ là chỉ báo chọn mô hình; kết luận cho bài toán này phải dựa trên test set tài chính tiếng Việt đã kiểm chứng.

## Cách chạy và quản lý kết quả

Đây hiện là scaffold nghiên cứu, chưa cài model hoặc chạy inference. Tạo output theo từng model/prompt/config; giữ raw output và bản hậu xử lý riêng. Không để model ghi lên dữ liệu nguồn.

```text
end_to_end_vlm/
  configs/       # model, prompt, schema và decoding
  manifests/     # split và metadata
  outputs/       # raw + validated outputs theo run
  reports/       # metrics, tài nguyên và lỗi
```
