"""CLI entry point for the inspectable local PaddleOCR pipeline."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from pipeline.common import runtime_versions, write_json
from pipeline.constants import IMAGE_SUFFIXES
from pipeline.inputs import render_inputs
from pipeline.models import load_paddle
from pipeline.page import run_page_image
from pipeline.table import run_table_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Một ảnh bảng/ảnh trang hoặc file PDF")
    parser.add_argument("--mode", choices=("table", "page"), default="table", help="table: ảnh crop bảng; page: PDF/ảnh nguyên trang")
    parser.add_argument("--output-dir", type=Path, default=None, help="Mặc định outputs/runs/<tên-input>")
    parser.add_argument("--device", default="cpu", help="cpu hoặc gpu:0 nếu cài Paddle GPU phù hợp")
    parser.add_argument("--dpi", type=int, default=200, help="DPI render PDF (mặc định 200)")
    parser.add_argument("--unwarp", action="store_true", help="Bật UVDoc để chỉnh trang cong/méo; tốn thêm thời gian CPU")
    parser.add_argument("--overwrite", action="store_true", help="Xóa và tạo lại đúng output-dir đã chỉ định")
    args = parser.parse_args()
    source = args.input.expanduser().resolve()
    if not source.is_file():
        parser.error(f"Không tìm thấy input: {source}")
    if args.mode == "table" and source.suffix.lower() not in IMAGE_SUFFIXES:
        parser.error("--mode table nhận ảnh crop; với PDF/ảnh nguyên trang, dùng --mode page")
    if args.dpi < 1:
        parser.error("--dpi phải là số nguyên dương")
    base = (args.output_dir or Path("outputs/runs") / source.stem).expanduser().resolve()
    data_root = (Path(__file__).resolve().parents[2] / "data").resolve()
    try:
        base.relative_to(data_root)
    except ValueError:
        pass
    else:
        parser.error(f"Không được ghi output trong thư mục data: {data_root}")
    try:
        source.relative_to(base)
    except ValueError:
        pass
    else:
        parser.error("--output-dir không được chứa file input để tránh xóa/ghi đè input")
    if base.exists() and any(base.iterdir()):
        if not args.overwrite:
            parser.error(f"Output đã có dữ liệu: {base}. Chọn --output-dir khác hoặc thêm --overwrite.")
        shutil.rmtree(base)
    base.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        paddle_types = load_paddle()
        if args.mode == "table":
            manifest = run_table_image(source, base, args, paddle_types)
        else:
            pages = render_inputs(source, base / "stages" / "01_input" / "rendered_pages", args.dpi)
            all_manifests = [
                run_page_image(page, base / "stages" / "pages" / f"page_{idx:04d}", args, paddle_types)
                for idx, page in enumerate(pages, start=1)
            ]
            manifest = {"mode": "page", "source": str(source), "rendered_pages": len(pages), "page_runs": all_manifests}
            write_json(base / "run_manifest.json", manifest)
    except Exception as exc:
        write_json(base / "run_error.json", {"error": str(exc), "type": type(exc).__name__})
        raise
    manifest["elapsed_seconds"] = round(time.time() - started, 3)
    manifest["runtime"] = runtime_versions()
    write_json(base / "run_manifest.json", manifest)
    print(f"Hoàn tất. Xem từng bước tại: {base / 'stages'}")
    print(f"Manifest: {base / 'run_manifest.json'}")


if __name__ == "__main__":
    main()
