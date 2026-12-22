#!/usr/bin/env python3
"""Run available VietFinTab OCR samples through the modular pipeline models."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import result_data, result_save, write_json  # noqa: E402
from pipeline.models import load_paddle, save_model_result, table_pipeline  # noqa: E402


def read_samples(dataset: Path) -> list[dict[str, Any]]:
    metadata = dataset / "metadata.jsonl"
    rows: list[dict[str, Any]] = []
    if metadata.is_file():
        for line in metadata.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            image = dataset / str(row.get("file_name", ""))
            annotation = dataset / str(row.get("content_file", "")) if row.get("content_file") else None
            if row.get("has_content_label") and annotation and image.is_file() and annotation.is_file():
                rows.append({"id": row.get("id", image.stem), "company": row.get("company"), "image": image,
                             "annotation": annotation})
        return sorted(rows, key=lambda row: str(row["id"]))

    for annotation in sorted((dataset / "contents").rglob("*.json")):
        company = annotation.parent.name
        image = dataset / "images" / company / f"{annotation.stem}.jpg"
        if image.is_file():
            rows.append({"id": annotation.stem, "company": company, "image": image, "annotation": annotation})
    return rows


def first_result(result: Any) -> dict[str, Any]:
    data = result_data(result)
    return data if isinstance(data, dict) else {"raw_result": data}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("../../data/VietFinTab_benchmark"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark/vietfintab"))
    parser.add_argument("--device", default="cpu", help="cpu or gpu:0 (follow PaddleOCR device syntax)")
    parser.add_argument("--limit", type=int, default=0, help="0 = all available labeled samples")
    parser.add_argument("--start", type=int, default=0, help="zero-based sample offset")
    parser.add_argument("--branches", choices=("flat", "table", "both"), default="both")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    dataset, output = args.dataset.resolve(), args.output_dir.resolve()
    samples = read_samples(dataset)
    if not samples:
        parser.error(f"Không tìm thấy cặp ảnh + OCR JSON trong {dataset}. Chạy download_vietfintab.py trước.")
    selected = samples[args.start:]
    if args.limit:
        selected = selected[:args.limit]
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        parser.error(f"Output đã có dữ liệu: {output}. Chọn output-dir khác hoặc thêm --overwrite.")
    if args.overwrite and output.exists():
        for item in output.iterdir():
            if item.is_dir():
                import shutil
                shutil.rmtree(item)
            else:
                item.unlink()
    output.mkdir(parents=True, exist_ok=True)

    run_flat = args.branches in {"flat", "both"}
    run_table = args.branches in {"table", "both"}
    PaddleOCR = TableRecognitionPipelineV2 = None
    if run_flat or run_table:
        _, _, PaddleOCR, TableRecognitionPipelineV2 = load_paddle()

    flat_model = None
    table_model = None
    manifest: dict[str, Any] = {"dataset": str(dataset), "dataset_id": "VietFinTabGroup/VietFinTab",
        "task": "OCR on table crops with supplied line-level text and bbox annotations", "device": args.device,
        "total_local_labeled_pairs": len(samples), "selected": [], "branches": args.branches,
        "coordinate_note": "Flat OCR coordinates are expected in source image coordinates. TableMagic default unwarping may change coordinates; see README before interpreting its detection metrics."}

    try:
        for position, sample in enumerate(selected, start=args.start + 1):
            sample_id = str(sample["id"])
            print(f"[{position}/{len(samples)}] {sample_id}", flush=True)
            entry = {"id": sample_id, "company": sample.get("company"),
                     "image": str(sample["image"]), "annotation": str(sample["annotation"]), "outputs": {}}
            if run_flat:
                if flat_model is None:
                    flat_model = PaddleOCR(device=args.device, use_doc_orientation_classify=False,
                        use_doc_unwarping=False, use_textline_orientation=False,
                        text_detection_model_name="PP-OCRv6_medium_det",
                        text_recognition_model_name="PP-OCRv6_medium_rec")
                branch_dir = output / "flat" / sample_id
                results = flat_model.predict(input=str(sample["image"]))
                result_count = 0
                for idx, result in enumerate(results, start=1):
                    save_model_result(result, branch_dir / f"result_{idx:02d}", ("image",))
                    result_count += 1
                entry["outputs"]["flat"] = str(branch_dir.relative_to(output))
                entry["flat_result_count"] = result_count
            if run_table:
                if table_model is None:
                    table_model = table_pipeline(TableRecognitionPipelineV2, args.device)
                branch_dir = output / "tablemagic" / sample_id
                results = table_model.predict(input=str(sample["image"]))
                result_count = 0
                for idx, result in enumerate(results, start=1):
                    save_model_result(result, branch_dir / f"result_{idx:02d}", ("image", "html", "xlsx"))
                    result_count += 1
                entry["outputs"]["tablemagic"] = str(branch_dir.relative_to(output))
                entry["table_result_count"] = result_count
            manifest["selected"].append(entry)
            write_json(output / "manifest.json", manifest)
    finally:
        manifest["finished_at_epoch"] = time.time()
        write_json(output / "manifest.json", manifest)
    print(f"Đã lưu kết quả: {output}")
    print("Chấm điểm bằng: python benchmark/evaluate_ocr.py --run-dir " + str(output))


if __name__ == "__main__":
    main()
