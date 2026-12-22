"""Run a TableMagic control with only document unwarping disabled."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Any

from pipeline.common import runtime_versions, write_json
from pipeline.models import load_paddle, save_model_result


def make_table_pipeline(cls: Any, device: str) -> Any:
    # Keep the same model choices as pipeline.models.table_pipeline; change only unwarping.
    return cls(
        device=device,
        use_layout_detection=False,
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
        table_classification_model_name="PP-LCNet_x1_0_table_cls",
        wired_table_structure_recognition_model_name="SLANeXt_wired",
        wireless_table_structure_recognition_model_name="SLANeXt_wireless",
        wired_table_cells_detection_model_name="RT-DETR-L_wired_table_cell_det",
        wireless_table_cells_detection_model_name="RT-DETR-L_wireless_table_cell_det",
        text_detection_model_name="PP-OCRv5_server_det",
        text_recognition_model_name="PP-OCRv5_server_rec",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Ảnh crop bảng cần chạy lại")
    parser.add_argument("--device", default="cpu", help="cpu hoặc gpu:0")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/diagnostics/FPT_CN_2023_5_no_unwarp"),
        help="Thư mục output mới; không ghi đè nếu đã có file",
    )
    args = parser.parse_args()

    source = args.input.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if not source.is_file():
        parser.error(f"Không tìm thấy ảnh input: {source}")
    if source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        parser.error("Input phải là ảnh crop bảng")
    data_root = (Path(__file__).resolve().parents[2] / "data").resolve()
    try:
        output.relative_to(data_root)
    except ValueError:
        pass
    else:
        parser.error(f"Không ghi output vào thư mục data: {data_root}")
    try:
        source.relative_to(output)
    except ValueError:
        pass
    else:
        parser.error("Output không được chứa input")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output đã có dữ liệu: {output}. Chọn --output-dir mới để giữ kết quả cũ.")

    output.mkdir(parents=True, exist_ok=True)
    stage = output / "stages/03_table_structure_no_unwarp/result_01"
    stage.mkdir(parents=True, exist_ok=True)
    saved_input = output / "input" / source.name
    saved_input.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, saved_input)

    started = time.time()
    try:
        _, _, _, TableRecognitionPipelineV2 = load_paddle()
        model = make_table_pipeline(TableRecognitionPipelineV2, args.device)
        print("Chạy TableMagic với use_doc_orientation_classify=True, use_doc_unwarping=False", flush=True)
        results = model.predict(input=str(saved_input))
        count = 0
        for index, result in enumerate(results, start=1):
            target = stage if index == 1 else stage.parent / f"result_{index:02d}"
            save_model_result(result, target, ("image", "html", "xlsx"))
            count += 1
        del results, model
        manifest = {
            "source": str(source),
            "input_copy": str(saved_input.relative_to(output)),
            "mode": "TableRecognitionPipelineV2 ablation",
            "changed_setting": {"use_doc_unwarping": False},
            "kept_settings": {
                "use_doc_orientation_classify": True,
                "use_layout_detection": False,
                "table_classification_model_name": "PP-LCNet_x1_0_table_cls",
                "wired_structure": "SLANeXt_wired",
                "wireless_structure": "SLANeXt_wireless",
                "wired_cells": "RT-DETR-L_wired_table_cell_det",
                "wireless_cells": "RT-DETR-L_wireless_table_cell_det",
                "text_detection": "PP-OCRv5_server_det",
                "text_recognition": "PP-OCRv5_server_rec",
                "device": args.device,
            },
            "result_count": count,
            "elapsed_seconds": round(time.time() - started, 3),
            "runtime": runtime_versions(),
        }
        write_json(output / "run_manifest.json", manifest)
        print(f"Hoàn tất. Output: {output}", flush=True)
        print(f"Kết quả TableMagic: {stage}", flush=True)
    except Exception as exc:
        write_json(output / "run_error.json", {"type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
