from __future__ import annotations

import argparse
import gc
import shutil
from pathlib import Path
from typing import Any

from .common import write_json
from .models import save_model_result, table_pipeline


def run_table_image(image: Path, base: Path, args: argparse.Namespace, paddle_types: tuple[Any, ...]) -> dict[str, Any]:
    _, _, PaddleOCR, TableRecognitionPipelineV2 = paddle_types
    stages = base / "stages"
    input_dir = stages / "01_input"
    input_dir.mkdir(parents=True, exist_ok=True)
    saved_input = input_dir / image.name
    if image.resolve() != saved_input.resolve():
        shutil.copy2(image, saved_input)

    # Separate OCR output makes it easy to compare flat text with TableMagic's cell-aware output.
    print("[1/2] Chạy OCR phẳng PP-OCRv6...", flush=True)
    ocr = PaddleOCR(
        device=args.device,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_detection_model_name="PP-OCRv6_medium_det",
        text_recognition_model_name="PP-OCRv6_medium_rec",
    )
    ocr_dir = stages / "02_ocr_flat"
    ocr_dir.mkdir(parents=True, exist_ok=True)
    ocr_results = ocr.predict(input=str(saved_input))
    ocr_count = 0
    for idx, result in enumerate(ocr_results, start=1):
        item_dir = ocr_dir / f"result_{idx:02d}"
        save_model_result(result, item_dir, ("image",))
        ocr_count += 1
    if ocr_count:
        del result
    del ocr_results, ocr
    gc.collect()
    print(f"[1/2] Đã lưu {ocr_count} kết quả OCR phẳng.", flush=True)

    table_dir = stages / "03_table_structure"
    print("[2/2] Chạy TableMagic nhận dạng cấu trúc bảng...", flush=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    table_model = table_pipeline(TableRecognitionPipelineV2, args.device)
    table_results = table_model.predict(input=str(saved_input))
    table_count = 0
    for idx, result in enumerate(table_results, start=1):
        item_dir = table_dir / f"result_{idx:02d}"
        save_model_result(result, item_dir, ("image", "html", "xlsx"))
        table_count += 1
    if table_count:
        del result
    del table_results, table_model
    gc.collect()
    print(f"[2/2] Đã lưu {table_count} kết quả bảng.", flush=True)

    manifest = {
        "mode": "table",
        "source": str(image.resolve()),
        "input_image": str(saved_input.relative_to(base)),
        "stages": [
            {"id": "01_input", "purpose": "Ảnh bảng nguyên trạng", "path": "stages/01_input"},
            {"id": "02_ocr_flat", "purpose": "OCR văn bản phẳng (PP-OCR mặc định PaddleOCR)", "path": "stages/02_ocr_flat"},
            {"id": "03_table_structure", "purpose": "TableMagic: OCR gắn nội dung vào cấu trúc bảng", "path": "stages/03_table_structure"},
        ],
        "comparison_note": "So sánh ảnh annotation với 02_ocr_flat và 03_table_structure; HTML/XLSX thể hiện cấu trúc ô.",
        "result_counts": {"ocr_results": ocr_count, "table_results": table_count},
        "models": {"flat_ocr": "PP-OCRv6_medium_det + PP-OCRv6_medium_rec", "table": "PP-TableMagic v2; SLANeXt wired/wireless; RT-DETR-L cells; PP-OCRv5 server OCR"},
    }
    write_json(base / "run_manifest.json", manifest)
    return manifest
