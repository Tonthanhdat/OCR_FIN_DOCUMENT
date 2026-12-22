from __future__ import annotations

import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
def runtime_versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    versions: dict[str, str | None] = {"python": platform.python_version()}
    for package in ("paddleocr", "paddlepaddle"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    try:
        import paddle

        versions["paddle"] = paddle.__version__
    except ImportError:
        versions["paddle"] = None
    return versions
def result_data(result: Any) -> Any:
    value = getattr(result, "json", {})
    if callable(value):
        value = value()
    return value if isinstance(value, (dict, list)) else {"raw": str(value)}
def result_save(result: Any, method: str, folder: Path) -> bool:
    fn = getattr(result, method, None)
    if not callable(fn):
        return False
    try:
        fn(save_path=str(folder))
        return True
    except TypeError:
        fn(str(folder))
        return True
def as_records(data: Any) -> list[dict[str, Any]]:
    """Find Paddle result records across its common {res: {boxes: [...]}} shapes."""
    if isinstance(data, list):
        for item in data:
            found = as_records(item)
            if found:
                return found
    if isinstance(data, dict):
        boxes = data.get("boxes")
        if isinstance(boxes, list):
            return [item for item in boxes if isinstance(item, dict)]
        for value in data.values():
            found = as_records(value)
            if found:
                return found
    return []
def box_coords(record: dict[str, Any]) -> tuple[int, int, int, int] | None:
    coords = record.get("coordinate", record.get("bbox", record.get("box")))
    if not isinstance(coords, (list, tuple)) or len(coords) < 4:
        return None
    try:
        nums = [float(n) for n in coords]
    except (TypeError, ValueError):
        return None
    if len(nums) >= 8:
        xs, ys = nums[0::2], nums[1::2]
        return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
    return (int(nums[0]), int(nums[1]), int(nums[2]), int(nums[3]))
def open_image_crop(image_path: Path, bbox: tuple[int, int, int, int], output: Path) -> tuple[int, int, int, int] | None:
    from PIL import Image

    with Image.open(image_path) as image:
        width, height = image.size
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, min(width, x1)), max(0, min(height, y1))
        x2, y2 = max(0, min(width, x2)), max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        image.crop((x1, y1, x2, y2)).save(output)
    return (x1, y1, x2, y2)
