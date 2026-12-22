"""Run Paddle table recognition or PP-StructureV3 without touching source data."""

from __future__ import annotations

import argparse
from pathlib import Path

from paddleocr import PPStructureV3, TableRecognitionPipelineV2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to a page image or PDF")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/tablemagic"),
        help="Directory for model outputs (default: outputs/tablemagic)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device, e.g. cpu or gpu:0 (default: cpu)",
    )
    parser.add_argument(
        "--task",
        choices=("table", "page"),
        default="table",
        help="Use TableRecognitionPipelineV2 for table crops or PP-StructureV3 for full pages",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.task == "table":
        pipeline = TableRecognitionPipelineV2(
            device=args.device,
            use_layout_detection=False,
            table_classification_model_name="PP-LCNet_x1_0_table_cls",
            wired_table_structure_recognition_model_name="SLANeXt_wired",
            wireless_table_structure_recognition_model_name="SLANeXt_wireless",
            wired_table_cells_detection_model_name="RT-DETR-L_wired_table_cell_det",
            wireless_table_cells_detection_model_name="RT-DETR-L_wireless_table_cell_det",
            text_detection_model_name="PP-OCRv5_server_det",
            text_recognition_model_name="PP-OCRv5_server_rec",
        )
    else:
        pipeline = PPStructureV3(device=args.device)
    results = pipeline.predict(input=str(args.input))

    for index, result in enumerate(results):
        page_dir = args.output_dir / f"{args.input.stem}_page_{index:04d}"
        page_dir.mkdir(parents=True, exist_ok=True)
        result.save_to_json(save_path=str(page_dir))
        if args.task == "table":
            result.save_to_img(save_path=str(page_dir))
            result.save_to_html(save_path=str(page_dir))
            result.save_to_xlsx(save_path=str(page_dir))
        else:
            result.save_to_markdown(save_path=str(page_dir))
        print(f"Saved page {index} results to {page_dir}")


if __name__ == "__main__":
    main()
