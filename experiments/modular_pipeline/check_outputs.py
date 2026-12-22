"""Read-only comparison of PaddleOCR outputs against a VietFinTab OCR annotation."""

from __future__ import annotations

import argparse
import html.parser
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


RUN_DIR = Path("outputs/runs/FPT_CN_2023_5")
DEFAULT_GT = Path("../../data/VietFinTab_FPT/contents/FPT/FPT_CN_2023_5.json")
DEFAULT_FLAT = RUN_DIR / "stages/02_ocr_flat/result_01/FPT_CN_2023_5_res.json"
DEFAULT_TABLE = RUN_DIR / "stages/03_table_structure/result_01/FPT_CN_2023_5_res.json"
DEFAULT_HTML = RUN_DIR / "stages/03_table_structure/result_01/FPT_CN_2023_5_table_1.html"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def polygon_rect(poly: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(poly, (list, tuple)) or len(poly) < 4:
        return None
    try:
        points = [(float(point[0]), float(point[1])) for point in poly]
    except (TypeError, ValueError, IndexError):
        return None
    return min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points), max(y for _, y in points)


def bbox_rect(box: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        return tuple(float(v) for v in box[:4])  # type: ignore[return-value]
    except (TypeError, ValueError):
        return None


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance using O(min(len(a), len(b))) memory."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def extract_predictions(data: dict[str, Any], table_mode: bool) -> list[dict[str, Any]]:
    if table_mode:
        data = data.get("overall_ocr_res", {})
    texts = data.get("rec_texts", [])
    scores = data.get("rec_scores", [])
    polys = data.get("rec_polys", data.get("dt_polys", []))
    predictions = []
    for index, text in enumerate(texts):
        poly = polys[index] if index < len(polys) else None
        predictions.append({
            "text": str(text),
            "score": scores[index] if index < len(scores) else None,
            "box": polygon_rect(poly),
        })
    return predictions


def match_boxes(gt: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    candidates = []
    for gi, truth in enumerate(gt):
        truth_box = bbox_rect(truth.get("bbox"))
        if truth_box is None:
            continue
        for pi, prediction in enumerate(predictions):
            pred_box = prediction.get("box")
            if pred_box is not None:
                candidates.append((iou(truth_box, pred_box), gi, pi))
    candidates.sort(reverse=True)
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches = []
    for overlap, gi, pi in candidates:
        if overlap <= 0 or gi in used_gt or pi in used_pred:
            continue
        matches.append((gi, pi, overlap))
        used_gt.add(gi)
        used_pred.add(pi)
    return matches, set(range(len(gt))) - used_gt, set(range(len(predictions))) - used_pred


def check_branch(name: str, gt: list[dict[str, Any]], predictions: list[dict[str, Any]], min_iou: float) -> None:
    matches, missed_gt, extra_pred = match_boxes(gt, predictions)
    valid = [(gi, pi, overlap) for gi, pi, overlap in matches if overlap >= min_iou]
    exact = 0
    char_errors = 0
    char_count = 0
    numeric_count = 0
    numeric_exact = 0
    for gi, pi, _ in valid:
        truth = normalize(str(gt[gi].get("text", "")))
        predicted = normalize(predictions[pi]["text"])
        exact += truth == predicted
        char_errors += edit_distance(truth, predicted)
        char_count += len(truth)
        truth_digits = re.sub(r"\D", "", truth)
        if truth_digits:
            numeric_count += 1
            numeric_exact += truth_digits == re.sub(r"\D", "", predicted)

    mean_iou = sum(overlap for _, _, overlap in valid) / len(valid) if valid else 0.0
    cer = char_errors / char_count if char_count else 0.0
    print(f"\n=== {name} ===")
    print(f"GT={len(gt)}  predictions={len(predictions)}  matched_at_IoU>={min_iou:g}={len(valid)}")
    print(f"Box recall={len(valid) / len(gt):.1%}  mean_bbox_IoU={mean_iou:.3f}")
    print(f"Exact text={exact}/{len(valid)}  CER_on_matched={cer:.1%}  numeric_exact={numeric_exact}/{numeric_count}")
    print("Matched lines (bbox IoU is axis-aligned approximation):")
    for gi, pi, overlap in sorted(valid):
        truth = str(gt[gi].get("text", ""))
        prediction = predictions[pi]
        marker = "OK" if normalize(truth) == normalize(prediction["text"]) else "DIFF"
        score = prediction.get("score")
        score_text = f"{float(score):.3f}" if isinstance(score, (int, float)) else "n/a"
        print(f"  [{marker}] IoU={overlap:.2f} score={score_text}  GT: {truth}  |  OCR: {prediction['text']}")
    if missed_gt:
        print("Unmatched GT:")
        for index in sorted(missed_gt):
            print(f"  - {gt[index].get('text', '')}")
    if extra_pred:
        print("Unmatched predictions:")
        for index in sorted(extra_pred):
            print(f"  - {predictions[index]['text']}")


class TableShapeParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows = 0
        self.current_cells = 0
        self.cell_counts: list[int] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "tr":
            self.rows += 1
            self.current_cells = 0
        elif tag.lower() in {"td", "th"}:
            self.current_cells += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "tr":
            self.cell_counts.append(self.current_cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT, help="VietFinTab contents JSON")
    parser.add_argument("--flat", type=Path, default=DEFAULT_FLAT, help="PP-OCRv6 *_res.json")
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE, help="TableMagic *_res.json")
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML, help="TableMagic HTML output")
    parser.add_argument("--min-iou", type=float, default=0.5, help="BBox match threshold (default: 0.5)")
    parser.add_argument(
        "--table-coordinates-source",
        action="store_true",
        help="Use only when TableMagic unwarping was disabled and its boxes remain in source-image coordinates",
    )
    args = parser.parse_args()

    for path in (args.gt, args.flat, args.table):
        if not path.is_file():
            parser.error(f"Không tìm thấy file: {path}")
    gt = read_json(args.gt).get("ocr", [])
    flat_data = read_json(args.flat)
    table_data = read_json(args.table)
    flat_predictions = extract_predictions(flat_data, table_mode=False)
    table_predictions = extract_predictions(table_data, table_mode=True)

    print(f"Annotation: {args.gt}")
    print(f"Flat OCR:   {args.flat}")
    print(f"TableMagic: {args.table}")
    print("Chú ý: phép ghép bbox dùng hình chữ nhật bao quanh polygon, không phải polygon IoU chuẩn.")
    check_branch("PP-OCRv6 flat", gt, flat_predictions, args.min_iou)
    if args.table_coordinates_source:
        check_branch("TableMagic overall OCR (source coordinates)", gt, table_predictions, args.min_iou)
    else:
        print("\n=== TableMagic overall OCR ===")
        print(f"Có {len(table_predictions)} text predictions. Bỏ qua IoU với GT: unwarping có thể đổi hệ tọa độ.")
        for index, prediction in enumerate(table_predictions, start=1):
            print(f"  {index:02d} score={prediction['score']} box={prediction['box']} text={prediction['text']}")

    overall_texts = table_data.get("overall_ocr_res", {}).get("rec_texts", [])
    nested_texts = [
        item.get("table_ocr_pred", {}).get("rec_texts", [])
        for item in table_data.get("table_res_list", [])
    ]
    repeated = [index + 1 for index, texts in enumerate(nested_texts) if texts == overall_texts]
    print("\n=== Kiểm tra duplicate trong JSON TableMagic ===")
    print(f"overall_ocr_res có {len(overall_texts)} text; table_ocr_pred trùng nguyên danh sách ở table #{repeated}.")
    print("Đây là nội dung được lưu ở hai nhánh JSON, không tự kết luận rằng có hai detection khác nhau.")

    cell_counts = [len(item.get("cell_box_list", [])) for item in table_data.get("table_res_list", [])]
    print(f"Số bảng TableMagic={len(cell_counts)}; số cell_box_list theo bảng={cell_counts}")
    if args.html.is_file():
        shape = TableShapeParser()
        shape.feed(args.html.read_text(encoding="utf-8"))
        print(f"HTML rows={shape.rows}; cells per row={shape.cell_counts}")
    else:
        print(f"HTML không tìm thấy, bỏ qua kiểm tra cấu trúc: {args.html}")


if __name__ == "__main__":
    main()
