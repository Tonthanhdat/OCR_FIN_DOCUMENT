from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .common import as_records, box_coords, open_image_crop, result_data, result_save, write_json
from .constants import TABLE_LABELS, TEXT_LABEL_HINTS
from .models import save_model_result, table_pipeline


def run_page_image(image: Path, base: Path, args: argparse.Namespace, paddle_types: tuple[Any, ...]) -> dict[str, Any]:
    DocPreprocessor, LayoutDetection, PaddleOCR, TableRecognitionPipelineV2 = paddle_types
    stages = base / "stages"
    input_dir = stages / "01_input"
    input_dir.mkdir(parents=True, exist_ok=True)
    saved_input = input_dir / image.name
    if image.resolve() != saved_input.resolve():
        shutil.copy2(image, saved_input)

    prep_dir = stages / "02_preprocess"
    prep_dir.mkdir(parents=True, exist_ok=True)
    preprocessor = DocPreprocessor(
        device=args.device,
        use_doc_orientation_classify=True,
        use_doc_unwarping=args.unwarp,
    )
    print(f"[{image.name}] Tiền xử lý trang...", flush=True)
    prep_results = preprocessor.predict(input=str(saved_input))
    inference_image = saved_input
    for idx, prep_result in enumerate(prep_results, start=1):
        item_dir = prep_dir / f"result_{idx:02d}"
        item_dir.mkdir(parents=True, exist_ok=True)
        prep_data = result_data(prep_result)
        write_json(item_dir / "prediction.json", prep_data)
        result_save(prep_result, "save_to_img", item_dir)
        # Paddle documents this as the preprocessed visualization image; use it as the
        # next stage input so orientation/unwarping is reflected in layout coordinates.
        visual = getattr(prep_result, "img", {})
        preprocessed = visual.get("preprocessed_img") if isinstance(visual, dict) else None
        if preprocessed is not None and hasattr(preprocessed, "save"):
            inference_image = item_dir / "page_preprocessed.png"
            preprocessed.save(inference_image)
        else:
            shutil.copy2(saved_input, item_dir / "page_preprocessed.png")
            inference_image = item_dir / "page_preprocessed.png"
            prep_data = {"result": prep_data, "warning": "No preprocessed_img returned; original page passed forward."}
            write_json(item_dir / "prediction.json", prep_data)
    if prep_results:
        del prep_result
    del prep_results, preprocessor
    gc.collect()

    layout_dir = stages / "03_layout"
    print(f"[{image.name}] Phát hiện layout bằng PP-DocLayoutV4...", flush=True)
    layout_model = LayoutDetection(model_name="PP-DocLayoutV4", device=args.device)
    layout_results = layout_model.predict(input=str(inference_image))
    records_by_page: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for idx, result in enumerate(layout_results, start=1):
        page_dir = layout_dir / f"result_{idx:02d}"
        data = save_model_result(result, page_dir, ("image",))
        records_by_page.append((data, as_records(data)))
    if layout_results:
        del result
    del layout_results, layout_model
    gc.collect()

    region_rows: list[dict[str, Any]] = []
    document_pages: list[dict[str, Any]] = []
    for page_no, (layout_json, records) in enumerate(records_by_page, start=1):
        page_image = inference_image
        page_regions = []
        for region_no, record in enumerate(records, start=1):
            label = str(record.get("label", record.get("type", "unknown")))
            score = record.get("score", record.get("confidence"))
            coords = box_coords(record)
            if coords is None:
                continue
            safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_").lower() or "region"
            region_id = f"page_{page_no:04d}_region_{region_no:04d}_{safe_label}"
            region_dir = stages / "04_regions" / region_id
            region_dir.mkdir(parents=True, exist_ok=True)
            crop_path = region_dir / "crop.png"
            actual_box = open_image_crop(page_image, coords, crop_path)
            if actual_box is None:
                continue
            is_table = label.lower() in TABLE_LABELS
            is_text = any(hint in label.lower() for hint in TEXT_LABEL_HINTS)
            item = {
                "id": region_id,
                "page": page_no,
                "label": label,
                "score": score,
                "bbox_xyxy_page_pixels": list(actual_box),
                "crop": str(crop_path.relative_to(base)),
                "route": "table" if is_table else ("text" if is_text else "unprocessed"),
                "layout_prediction": record,
            }
            region_rows.append(item)
            page_regions.append(item)
        document_pages.append({"page": page_no, "layout": layout_json, "regions": page_regions})

    table_rows = [row for row in region_rows if row["route"] == "table"]
    print(f"[{image.name}] Layout tìm thấy {len(region_rows)} vùng; {len(table_rows)} bảng, {sum(row['route'] == 'text' for row in region_rows)} vùng chữ.", flush=True)
    if table_rows:
        print(f"[{image.name}] Chạy TableMagic cho các crop bảng...", flush=True)
        table_model = table_pipeline(TableRecognitionPipelineV2, args.device)
        for row in table_rows:
            out = stages / "05_tables" / row["id"]
            results = table_model.predict(input=str(base / row["crop"]))
            for n, result in enumerate(results, start=1):
                save_model_result(result, out / f"result_{n:02d}", ("image", "html", "xlsx"))
            if results:
                del result
            del results
            gc.collect()
            row["table_output"] = str(out.relative_to(base))
        del table_model
        gc.collect()

    text_rows = [row for row in region_rows if row["route"] == "text"]
    if text_rows:
        print(f"[{image.name}] Chạy PP-OCRv6 cho các crop chữ...", flush=True)
        ocr = PaddleOCR(
            device=args.device,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_detection_model_name="PP-OCRv6_medium_det",
            text_recognition_model_name="PP-OCRv6_medium_rec",
        )
        for row in text_rows:
            out = stages / "06_text_ocr" / row["id"]
            results = ocr.predict(input=str(base / row["crop"]))
            for n, result in enumerate(results, start=1):
                save_model_result(result, out / f"result_{n:02d}", ("image",))
            if results:
                del result
            del results
            gc.collect()
            row["ocr_output"] = str(out.relative_to(base))
        del ocr
        gc.collect()

    csv_path = stages / "07_merged" / "regions.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", "page", "label", "score", "route", "bbox_xyxy_page_pixels", "crop", "table_output", "ocr_output"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in region_rows:
            writer.writerow({key: json.dumps(row[key], ensure_ascii=False) if isinstance(row.get(key), list) else row.get(key) for key in columns})
    write_json(stages / "07_merged" / "document.json", {"source": str(image.resolve()), "pages": document_pages})
    manifest = {
        "mode": "page",
        "source": str(image.resolve()),
        "stages": [
            {"id": "01_input", "purpose": "Trang PDF đã render hoặc ảnh gốc", "path": "stages/01_input"},
            {"id": "02_preprocess", "purpose": "PP-LCNet orientation; UVDoc unwarp nếu bật --unwarp", "path": "stages/02_preprocess"},
            {"id": "03_layout", "purpose": "PP-DocLayoutV4 boxes + ảnh overlay + JSON", "path": "stages/03_layout"},
            {"id": "04_regions", "purpose": "Ảnh crop theo từng region layout", "path": "stages/04_regions"},
            {"id": "05_tables", "purpose": "PP-TableMagic kết quả mỗi vùng bảng", "path": "stages/05_tables"},
            {"id": "06_text_ocr", "purpose": "PaddleOCR kết quả mỗi vùng chữ", "path": "stages/06_text_ocr"},
            {"id": "07_merged", "purpose": "JSON theo trang và CSV vùng để xem/đối chiếu", "path": "stages/07_merged"},
        ],
        "counts": {"pages": len(records_by_page), "regions": len(region_rows), "tables": sum(r["route"] == "table" for r in region_rows), "text_regions": sum(r["route"] == "text" for r in region_rows)},
        "notes": ["PP-DocLayoutV4 trả các boxes theo reading order; CSV giữ bbox để kiểm tra.", "Hãy mở ảnh overlay trong 03_layout và crop trong 04_regions để tìm lỗi layout/cắt vùng trước khi đánh giá OCR."],
        "models": {"orientation": "PP-LCNet_x1_0_doc_ori", "unwarping": "UVDoc" if args.unwarp else None, "layout": "PP-DocLayoutV4", "text_ocr": "PP-OCRv6_medium_det + PP-OCRv6_medium_rec", "table": "PP-TableMagic v2; SLANeXt wired/wireless; RT-DETR-L cells; PP-OCRv5 server OCR"},
    }
    write_json(base / "run_manifest.json", manifest)
    print(f"[{image.name}] Đã lưu kết quả trang tại {base}", flush=True)
    return manifest
