#!/usr/bin/env python3
"""Export VietFinTab OCR annotations as CSV files and a browsable Excel workbook.

The table grid is reconstructed approximately by assigning each OCR bounding
box to the row/column box containing its center. Source images, JSON, and XML
are read only; all exports are written to a separate ``view`` directory.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from PIL import Image as PILImage
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def box_of(node: ET.Element) -> tuple[int, int, int, int]:
    box = node.find("bndbox")
    if box is None:
        return 0, 0, 0, 0
    return tuple(int(box.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax"))  # type: ignore[return-value]


def center_index(value: float, boxes: list[tuple[int, int, int, int]], axis: int) -> int:
    for i, box in enumerate(boxes):
        lo, hi = (box[0], box[2]) if axis == 0 else (box[1], box[3])
        if lo <= value <= hi:
            return i
    if not boxes:
        return 0
    return min(range(len(boxes)), key=lambda i: abs(value - ((boxes[i][0] + boxes[i][2]) / 2 if axis == 0 else (boxes[i][1] + boxes[i][3]) / 2)))


def load_layout(path: Path) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    root = ET.parse(path).getroot()
    rows, cols, spans = [], [], []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        box = box_of(obj)
        if name == "table row":
            rows.append(box)
        elif name == "table column":
            cols.append(box)
        elif name == "table spanning cell":
            spans.append(box)
    rows.sort(key=lambda b: b[1])
    cols.sort(key=lambda b: b[0])
    return rows, cols, spans


def safe_sheet_name(value: str, used: set[str]) -> str:
    base = re.sub(r"[\\/*?:\[\]]", "_", value)[:31] or "Table"
    candidate, n = base, 2
    while candidate in used:
        suffix = f"_{n}"
        candidate = base[: 31 - len(suffix)] + suffix
        n += 1
    used.add(candidate)
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/VietFinTab_FPT"))
    parser.add_argument("--out", type=Path, default=Path("data/VietFinTab_FPT/view"))
    args = parser.parse_args()

    contents = sorted((args.data / "contents/FPT").glob("*.json"))
    if not contents:
        raise SystemExit(f"No OCR annotation JSON files found under {args.data / 'contents/FPT'}")
    args.out.mkdir(parents=True, exist_ok=True)

    token_rows: list[dict[str, object]] = []
    cell_rows: list[dict[str, object]] = []
    table_rows: list[dict[str, object]] = []
    workbook = Workbook()
    index_ws = workbook.active
    index_ws.title = "Index"
    index_ws.append(["Table ID", "Excel sheet", "Image path", "OCR tokens", "Rows", "Columns"])
    used_sheets = {"Index", "OCR tokens", "All cells"}
    image_streams: list[io.BytesIO] = []
    tokens_ws = workbook.create_sheet("OCR tokens")
    tokens_ws.append(["Table ID", "Token", "Row", "Column", "x_min", "y_min", "x_max", "y_max"])
    all_cells_ws = workbook.create_sheet("All cells")
    all_cells_ws.append(["Table ID", "Row", "Column", "Text", "x_min", "y_min", "x_max", "y_max"])

    for json_path in contents:
        table_id = json_path.stem
        image_path = args.data / "images/FPT" / f"{table_id}.jpg"
        xml_path = args.data / "structures/FPT" / f"{table_id}.xml"
        if not image_path.exists() or not xml_path.exists():
            continue

        raw = json.loads(json_path.read_text(encoding="utf-8"))
        ocr_items = raw.get("ocr", [])
        row_boxes, col_boxes, span_boxes = load_layout(xml_path)
        if not row_boxes:
            row_boxes = [(0, 0, 1_000_000, 1_000_000)]
        if not col_boxes:
            col_boxes = [(0, 0, 1_000_000, 1_000_000)]

        span_positions = []
        for span in span_boxes:
            row_i = max(range(len(row_boxes)), key=lambda i: max(0, min(span[3], row_boxes[i][3]) - max(span[1], row_boxes[i][1])))
            overlapping_cols = [i for i, box in enumerate(col_boxes) if min(span[2], box[2]) > max(span[0], box[0])]
            if overlapping_cols:
                span_positions.append((span, row_i, min(overlapping_cols), max(overlapping_cols)))

        assigned: dict[tuple[int, int], list[tuple[tuple[int, int, int, int], str]]] = defaultdict(list)
        token_info = []
        for item in ocr_items:
            text = str(item.get("text", "")).strip()
            bbox = tuple(int(v) for v in item.get("bbox", [0, 0, 0, 0]))
            if len(bbox) != 4:
                bbox = (0, 0, 0, 0)
            x0, y0, x1, y1 = bbox
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            row_i = center_index(cy, row_boxes, 1)
            col_i = center_index(cx, col_boxes, 0)
            # Put tokens inside a merged/spanning-cell region into its first column.
            for span, span_row, span_start_col, _span_end_col in span_positions:
                if span[0] <= cx <= span[2] and span[1] <= cy <= span[3]:
                    row_i = span_row
                    col_i = span_start_col
                    break
            assigned[(row_i, col_i)].append((bbox, text))
            record = {"table_id": table_id, "text": text, "row": row_i + 1, "column": col_i + 1,
                      "x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1}
            token_rows.append(record)
            tokens_ws.append([table_id, text, row_i + 1, col_i + 1, x0, y0, x1, y1])
            token_info.append(record)

        cell_texts: dict[tuple[int, int], str] = {}
        for (ri, ci), items in assigned.items():
            items.sort(key=lambda pair: (pair[0][1], pair[0][0]))
            text = " ".join(value for _, value in items if value)
            cell_texts[(ri, ci)] = text
            cell_box = (col_boxes[ci][0], row_boxes[ri][1], col_boxes[ci][2], row_boxes[ri][3])
            record = {"table_id": table_id, "row": ri + 1, "column": ci + 1, "text": text,
                      "x_min": cell_box[0], "y_min": cell_box[1], "x_max": cell_box[2], "y_max": cell_box[3]}
            cell_rows.append(record)
            all_cells_ws.append([table_id, ri + 1, ci + 1, text, *cell_box])

        sheet_name = safe_sheet_name(table_id, used_sheets)
        ws = workbook.create_sheet(sheet_name)
        ws.cell(1, 1, table_id).font = Font(bold=True, size=14)
        ws.cell(2, 1, "Bảng dựng gần đúng từ bbox OCR và nhãn hàng/cột. Kiểm tra ảnh gốc trước khi dùng làm ground truth.")
        ws.cell(2, 1).alignment = Alignment(wrap_text=True)
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max(1, len(col_boxes)))
        ws.cell(4, 1, "Hàng").font = Font(bold=True, color="FFFFFF")
        ws.cell(4, 1).fill = PatternFill("solid", fgColor="285E8E")
        for ci in range(len(col_boxes)):
            cell = ws.cell(4, ci + 2, f"Cột {ci + 1}")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="285E8E")
        for ri in range(len(row_boxes)):
            ws.cell(5 + ri, 1, f"Hàng {ri + 1}").font = Font(bold=True)
            for ci in range(len(col_boxes)):
                cell = ws.cell(5 + ri, ci + 2, cell_texts.get((ri, ci), ""))
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                thin_side = Side(style="thin", color="D0D7DE")
                cell.border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
            table_rows.append({"table_id": table_id, "row": ri + 1,
                               **{f"column_{ci + 1}": cell_texts.get((ri, ci), "") for ci in range(len(col_boxes))}})
        for ci in range(len(col_boxes) + 1):
            ws.column_dimensions[get_column_letter(ci + 1)].width = 30 if ci else 12
        for _span_box, span_row, first_col, last_col in span_positions:
            if last_col > first_col:
                ws.merge_cells(start_row=5 + span_row, start_column=2 + first_col,
                               end_row=5 + span_row, end_column=2 + last_col)
        ws.freeze_panes = "B5"

        with PILImage.open(image_path) as im:
            preview = im.convert("RGB")
            preview.thumbnail((720, 720))
            stream = io.BytesIO()
            preview.save(stream, format="JPEG", quality=78, optimize=True)
            stream.seek(0)
            image_streams.append(stream)
            xl_image = XLImage(stream)
            xl_image.width, xl_image.height = preview.size
            ws.add_image(xl_image, f"{get_column_letter(len(col_boxes) + 4)}4")

        index_ws.append([table_id, sheet_name, f"images/FPT/{image_path.name}", len(ocr_items), len(row_boxes), len(col_boxes)])
        index_ws.cell(index_ws.max_row, 2).hyperlink = f"#'{sheet_name}'!A1"
        index_ws.cell(index_ws.max_row, 2).style = "Hyperlink"

    for sheet in workbook.worksheets:
        sheet.freeze_panes = sheet.freeze_panes or "A2"
        sheet.auto_filter.ref = sheet.dimensions

    for path, rows, columns in (
        (args.out / "ocr_tokens.csv", token_rows, ["table_id", "text", "row", "column", "x_min", "y_min", "x_max", "y_max"]),
        (args.out / "reconstructed_cells.csv", cell_rows, ["table_id", "row", "column", "text", "x_min", "y_min", "x_max", "y_max"]),
    ):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    max_cols = max((len(load_layout(args.data / "structures/FPT" / f"{p.stem}.xml")[1]) for p in contents if (args.data / "structures/FPT" / f"{p.stem}.xml").exists()), default=0)
    wide_fields = ["table_id", "row", *[f"column_{i}" for i in range(1, max_cols + 1)]]
    with (args.out / "reconstructed_tables.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=wide_fields)
        writer.writeheader()
        writer.writerows(table_rows)

    index_ws.freeze_panes = "A2"
    workbook.save(args.out / "vietfintab_fpt_ocr.xlsx")
    print(f"Exported {len(index_ws_rows := list(index_ws.iter_rows(min_row=2, values_only=True)))} tables")
    print(f"Excel: {args.out / 'vietfintab_fpt_ocr.xlsx'}")
    print(f"CSVs: {args.out / 'ocr_tokens.csv'}, reconstructed_cells.csv, reconstructed_tables.csv")


if __name__ == "__main__":
    main()
