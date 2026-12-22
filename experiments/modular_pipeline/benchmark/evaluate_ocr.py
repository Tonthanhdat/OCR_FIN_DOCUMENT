#!/usr/bin/env python3
"""Evaluate OCR text and box predictions against VietFinTab line annotations."""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

def normalize(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def edit_distance(a: Any, b: Any) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def rect(box: Any) -> tuple[float, float, float, float] | None:
    try:
        if not isinstance(box, (list, tuple)):
            return None
        if len(box) >= 4 and isinstance(box[0], (list, tuple)):
            points = [(float(p[0]), float(p[1])) for p in box]
            return min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points), max(y for _, y in points)
        if len(box) >= 8:
            xs, ys = [float(x) for x in box[::2]], [float(y) for y in box[1::2]]
            return min(xs), min(ys), max(xs), max(ys)
        return tuple(float(x) for x in box[:4])  # type: ignore[return-value]
    except (TypeError, ValueError, IndexError):
        return None


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def maximize_assignment(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Maximum-weight one-to-one assignment using the Hungarian algorithm."""
    if not weights or not weights[0]:
        return []
    transposed = len(weights) > len(weights[0])
    matrix = [list(row) for row in weights]
    if transposed:
        matrix = [list(row) for row in zip(*matrix)]
    n, m = len(matrix), len(matrix[0])  # Hungarian algorithm requires n <= m.
    u, v, p, way = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [float("inf")] * (m + 1), [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], float("inf"), 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = -matrix[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j], way[j] = cur, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j]]
    return [(col, row) for row, col in pairs] if transposed else pairs


def prediction_records(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        return []
    if isinstance(data.get("res"), dict):
        data = data["res"]
    if "overall_ocr_res" in data and isinstance(data["overall_ocr_res"], dict):
        data = data["overall_ocr_res"]
    texts = data.get("rec_texts", []) or []
    boxes = data.get("rec_polys", data.get("dt_polys", [])) or []
    scores = data.get("rec_scores", []) or []
    return [{"text": str(t), "box": rect(boxes[i]) if i < len(boxes) else None,
             "score": scores[i] if i < len(scores) else None} for i, t in enumerate(texts)]


def find_prediction(folder: Path) -> Path | None:
    direct = folder / "result_01" / "prediction.json"
    if direct.is_file():
        return direct
    candidates = sorted(folder.glob("result_*/prediction.json"))
    return candidates[0] if candidates else None


def evaluate_one(gt_path: Path, pred_path: Path, threshold: float) -> dict[str, Any]:
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
    gt = gt_data.get("ocr", []) if isinstance(gt_data, dict) else []
    preds = prediction_records(json.loads(pred_path.read_text(encoding="utf-8")))
    gt_boxes = [rect(item.get("bbox")) for item in gt]
    matrix = [[iou(g, p["box"]) if g is not None and p["box"] is not None else 0.0 for p in preds] for g in gt_boxes]
    matched: list[tuple[int, int, float]] = []
    if matrix and preds:
        pairs = maximize_assignment(matrix)
        matched = [(i, j, matrix[i][j]) for i, j in pairs if matrix[i][j] >= threshold]
    tp, total_gt, total_pred = len(matched), len(gt), len(preds)
    matched_gt, matched_pred = {a for a, _, _ in matched}, {b for _, b, _ in matched}
    char_errors = char_total = word_errors = word_total = exact = numeric_total = numeric_exact = 0
    for gi, pi, _ in matched:
        truth, pred = normalize(gt[gi].get("text", "")), normalize(preds[pi]["text"])
        char_errors += edit_distance(truth, pred)
        char_total += len(truth)
        truth_words, pred_words = truth.split(), pred.split()
        word_errors += edit_distance(truth_words, pred_words)
        word_total += len(truth_words)
        exact += truth == pred
        if re.search(r"\d", truth):
            numeric_total += 1
            numeric_exact += truth == pred
    # Detection-aware CER charges missed GT characters and extra prediction characters.
    e2e_errors = char_errors + sum(len(normalize(gt[i].get("text", ""))) for i in range(total_gt) if i not in matched_gt)
    e2e_errors += sum(len(normalize(preds[i]["text"])) for i in range(total_pred) if i not in matched_pred)
    e2e_chars = sum(len(normalize(item.get("text", ""))) for item in gt)
    recall = tp / total_gt if total_gt else 0.0
    precision = tp / total_pred if total_pred else 0.0
    return {"gt_lines": total_gt, "pred_lines": total_pred, "matched_iou": tp,
        "precision_iou": precision, "recall_iou": recall,
        "hmean_iou": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mean_bbox_iou": sum(x[2] for x in matched) / tp if tp else 0.0,
        "cer_matched": char_errors / char_total if char_total else 0.0,
        "wer_matched": word_errors / word_total if word_total else 0.0,
        "cer_end_to_end": e2e_errors / e2e_chars if e2e_chars else 0.0,
        "line_exact_match": exact / tp if tp else 0.0,
        "numeric_line_exact": numeric_exact / numeric_total if numeric_total else 0.0,
        "numeric_lines": numeric_total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.5, help="Axis-aligned bbox matching threshold")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    branches: dict[str, list[dict[str, Any]]] = {}
    for item in manifest.get("selected", []):
        gt_path = Path(item["annotation"])
        if not gt_path.is_file():
            continue
        for branch, relative in item.get("outputs", {}).items():
            prediction = find_prediction(run_dir / relative)
            if prediction is None:
                continue
            score = evaluate_one(gt_path, prediction, args.iou)
            branches.setdefault(branch, []).append({"id": item["id"], **score})
    if not branches:
        parser.error("Không tìm thấy prediction.json tương ứng trong run manifest.")

    report: dict[str, Any] = {"run_dir": str(run_dir), "iou_threshold": args.iou,
        "matching": "Hungarian one-to-one assignment maximizing axis-aligned bbox IoU", "branches": {}}
    for branch, rows in branches.items():
        denom_gt = sum(r["gt_lines"] for r in rows)
        denom_pred = sum(r["pred_lines"] for r in rows)
        tp = sum(r["matched_iou"] for r in rows)
        means = {key: sum(float(r[key]) for r in rows) / len(rows) for key in
                 ("cer_matched", "wer_matched", "cer_end_to_end", "line_exact_match", "numeric_line_exact", "mean_bbox_iou")}
        precision, recall = (tp / denom_pred if denom_pred else 0.0), (tp / denom_gt if denom_gt else 0.0)
        report["branches"][branch] = {"samples": len(rows), "gt_lines": denom_gt, "pred_lines": denom_pred,
            "matched_iou": tp, "precision_iou_micro": precision, "recall_iou_micro": recall,
            "hmean_iou_micro": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "macro_sample_metrics": means, "per_sample": rows}
    json_out, csv_out = run_dir / "metrics.json", run_dir / "metrics_per_sample.csv"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["branch", "id", "gt_lines", "pred_lines", "matched_iou", "precision_iou", "recall_iou", "hmean_iou", "mean_bbox_iou", "cer_matched", "wer_matched", "cer_end_to_end", "line_exact_match", "numeric_line_exact", "numeric_lines"])
        writer.writeheader()
        for branch, result in report["branches"].items():
            for row in result["per_sample"]:
                writer.writerow({"branch": branch, "hmean_iou": 2 * row["precision_iou"] * row["recall_iou"] / (row["precision_iou"] + row["recall_iou"]) if row["precision_iou"] + row["recall_iou"] else 0.0, **row})
    for branch, result in report["branches"].items():
        macro = result["macro_sample_metrics"]
        print(f"\n{branch}: samples={result['samples']}, lines GT/pred={result['gt_lines']}/{result['pred_lines']}")
        print(f"  Hmean@IoU={args.iou:g} micro {result['hmean_iou_micro']:.4f}; P={result['precision_iou_micro']:.4f}; R={result['recall_iou_micro']:.4f}")
        print(f"  macro CER matched={macro['cer_matched']:.4f}; WER matched={macro['wer_matched']:.4f}; end-to-end CER={macro['cer_end_to_end']:.4f}")
        print(f"  macro line exact={macro['line_exact_match']:.4f}; numeric-line exact={macro['numeric_line_exact']:.4f}")
    print(f"Wrote {json_out} and {csv_out}")


if __name__ == "__main__":
    main()
