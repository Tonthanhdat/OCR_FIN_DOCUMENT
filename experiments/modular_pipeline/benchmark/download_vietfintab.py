#!/usr/bin/env python3
"""Download VietFinTab images and OCR annotations needed for benchmarking."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


REPO_ID = "VietFinTabGroup/VietFinTab"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("../../data/VietFinTab_benchmark"),
                        help="Dataset directory (default: ../../data/VietFinTab_benchmark)")
    parser.add_argument("--all-images", action="store_true",
                        help="Download all table images and XML files as well as the OCR subset")
    parser.add_argument("--revision", default="main", help="Hugging Face dataset revision")
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("Thiếu huggingface_hub. Cài bằng: python -m pip install -r requirements.txt") from exc

    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(f"Lấy metadata của {REPO_ID}@{args.revision} ...", flush=True)
    metadata = Path(hf_hub_download(REPO_ID, "metadata.jsonl", repo_type="dataset", revision=args.revision))
    rows: list[dict[str, Any]] = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines() if line.strip()]
    labeled = [row for row in rows if row.get("has_content_label") and row.get("content_file")]
    selected = rows if args.all_images else labeled
    paths: set[str] = set()
    for row in selected:
        if row.get("file_name"):
            paths.add(str(row["file_name"]))
        if row.get("content_file"):
            paths.add(str(row["content_file"]))
        if args.all_images and row.get("structure_file"):
            paths.add(str(row["structure_file"]))

    print(f"Metadata: {len(rows)} bảng; {len(labeled)} bảng có OCR GT. Sẽ tải {len(paths)} file.", flush=True)
    for index, relative in enumerate(sorted(paths), start=1):
        destination = root / relative
        if destination.is_file():
            continue
        source = Path(hf_hub_download(REPO_ID, relative, repo_type="dataset", revision=args.revision))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if index % 100 == 0 or index == len(paths):
            print(f"{index}/{len(paths)}", flush=True)

    local_metadata = root / "metadata.jsonl"
    if not local_metadata.exists():
        shutil.copy2(metadata, local_metadata)
    print(f"Hoàn tất: {root}")
    print(f"OCR GT local: {sum((root / row['content_file']).is_file() and (root / row['file_name']).is_file() for row in labeled)} / {len(labeled)}")


if __name__ == "__main__":
    main()
