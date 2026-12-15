"""Геометрия поворотов и зеркала: бокс лица должен возвращаться на место."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from guardian.detector import _ROTATE_CODES, Face, _mirror_face_back, _rotate_face_back

W, H = 640, 480


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0


def main() -> int:
    failures = 0
    boxes = [(100, 80, 120, 140), (400, 300, 90, 100), (250, 180, 150, 160), (5, 5, 60, 60)]

    for box in boxes:
        src = np.zeros((H, W), np.uint8)
        sx, sy, sw, sh = box
        src[sy:sy + sh, sx:sx + sw] = 255

        for angle, code in _ROTATE_CODES.items():
            rotated_bbox = _bbox(cv2.rotate(src, code))
            back = _rotate_face_back(Face(*rotated_bbox), angle, W, H).box
            ok = _iou(back, box) > 0.93
            failures += 0 if ok else 1
            print(f"  [{'OK ' if ok else 'FAIL'}] поворот {angle:3d}° {box} -> {back}")

        flipped_bbox = _bbox(cv2.flip(src, 1))
        back = _mirror_face_back(Face(*flipped_bbox), W).box
        ok = _iou(back, box) > 0.93
        failures += 0 if ok else 1
        print(f"  [{'OK ' if ok else 'FAIL'}] зеркало      {box} -> {back}")

    print(f"\nИтог: {'все повороты корректны' if failures == 0 else str(failures) + ' ошибок'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())