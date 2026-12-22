from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from .common import result_data, result_save, write_json


def load_paddle():
    try:
        from paddleocr import DocPreprocessor, LayoutDetection, PaddleOCR, TableRecognitionPipelineV2
    except ImportError as exc:
        raise RuntimeError(
            f"Thiếu PaddleOCR trong Python đang chạy ({sys.executable}).\n"
            "Cài dependencies trong thư mục experiments/modular_pipeline bằng các lệnh "
            "ở README.md: cài paddlepaddle CPU trước, rồi paddleocr[doc-parser].\n"
            "Không cần API key/Hugging Face token cho pipeline này."
        ) from exc
    return DocPreprocessor, LayoutDetection, PaddleOCR, TableRecognitionPipelineV2


def table_pipeline(cls: Any, device: str) -> Any:
    return cls(
        device=device,
        use_layout_detection=False,
        table_classification_model_name="PP-LCNet_x1_0_table_cls",
        wired_table_structure_recognition_model_name="SLANeXt_wired",
        wireless_table_structure_recognition_model_name="SLANeXt_wireless",
        wired_table_cells_detection_model_name="RT-DETR-L_wired_table_cell_det",
        wireless_table_cells_detection_model_name="RT-DETR-L_wireless_table_cell_det",
        text_detection_model_name="PP-OCRv5_server_det",
        text_recognition_model_name="PP-OCRv5_server_rec",
    )


def save_model_result(result: Any, folder: Path, formats: tuple[str, ...]) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    data = result_data(result)
    write_json(folder / "prediction.json", data)
    result_save(result, "save_to_json", folder)
    saved = {}
    for fmt in formats:
        method = {"image": "save_to_img", "html": "save_to_html", "xlsx": "save_to_xlsx", "markdown": "save_to_markdown"}[fmt]
        saved[fmt] = result_save(result, method, folder)
    return data
