#!/usr/bin/env python3
"""Export an image/text Hugging Face Parquet dataset for local inspection.

Reads the image and OCR text columns, writes image files, a UTF-8 CSV, and an
HTML page that displays each image next to its OCR text.
"""

from __future__ import annotations

import argparse
import csv
import html
import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path("data/vnpdf-financial-reports-dataset/data/train-00000-of-00001.parquet"),
        help="Path to the Hugging Face Parquet file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/vnpdf-financial-reports-dataset/view"),
        help="Output directory for images, CSV, and HTML",
    )
    args = parser.parse_args()

    table = pq.read_table(args.parquet)
    required = {"image", "text"}
    missing = required.difference(table.column_names)
    if missing:
        raise SystemExit(f"Parquet is missing required columns: {', '.join(sorted(missing))}")

    rows = table.to_pylist()
    image_dir = args.out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "index.csv"
    html_path = args.out / "index.html"
    csv_rows: list[dict[str, object]] = []
    cards: list[str] = []

    for index, row in enumerate(rows, start=1):
        image_value = row["image"]
        if isinstance(image_value, dict):
            image_bytes = image_value.get("bytes")
            image_source = image_value.get("path")
        else:
            image_bytes, image_source = image_value, None

        if image_bytes is None and image_source:
            image_bytes = Path(image_source).read_bytes()
        if not image_bytes:
            raise ValueError(f"Row {index} has no readable image bytes")

        with Image.open(io.BytesIO(image_bytes)) as image:
            extension = (image.format or "PNG").lower()
            image_name = f"{index:04d}.{extension}"
            image.save(image_dir / image_name)
            width, height = image.size

        image_rel = f"images/{image_name}"
        text = row.get("text") or ""
        metadata = {key: value for key, value in row.items() if key not in required}
        csv_row: dict[str, object] = {
            "image_path": image_rel,
            "text": text,
            **metadata,
        }
        csv_rows.append(csv_row)
        cards.append(
            '<article class="sample">'
            f'<div><h2>Mẫu {index:04d}</h2>'
            f'<img loading="lazy" src="{html.escape(image_rel)}" '
            f'alt="Trang tài liệu {index}" width="{width}" height="{height}"></div>'
            f'<section><h3>Nội dung OCR</h3><pre>{html.escape(str(text))}</pre>'
            f'<details><summary>Metadata</summary><pre>{html.escape(str(metadata))}</pre></details>'
            '</section></article>'
        )

    fieldnames = list(csv_rows[0]) if csv_rows else ["image_path", "text"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(csv_rows)

    page = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Xem ảnh và OCR</title><style>
body{font:16px system-ui,sans-serif;margin:1rem auto;max-width:1500px;padding:0 1rem;color:#222}
.sample{display:grid;grid-template-columns:minmax(300px,1fr) minmax(300px,1fr);gap:1rem;
border-top:1px solid #ccc;padding:1.5rem 0;align-items:start}
img{max-width:100%;height:auto;border:1px solid #aaa}pre{white-space:pre-wrap;overflow-wrap:anywhere;
background:#f5f5f5;padding:1rem;border-radius:6px;max-height:80vh;overflow:auto}
@media(max-width:800px){.sample{grid-template-columns:1fr}}
</style></head><body>
<h1>Ảnh tài liệu và nội dung OCR</h1>
<p>Mở file này trong trình duyệt. CSV đi kèm có đường dẫn ảnh và toàn bộ nội dung text.</p>
""" + "\n".join(cards) + "\n</body></html>"
    html_path.write_text(page, encoding="utf-8")
    print(f"Exported {len(rows)} samples")
    print(f"HTML: {html_path}")
    print(f"CSV:  {csv_path}")
    print(f"Images: {image_dir}")


if __name__ == "__main__":
    main()
