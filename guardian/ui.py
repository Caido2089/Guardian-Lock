"""Отрисовка кадра на русском языке.

OpenCV `putText` не умеет кириллицу (рисует '?'), поэтому текст идёт через PIL
с настоящим TTF-шрифтом Windows. Чтобы не гонять весь кадр через PIL (дорого на
слабых ПК), панель и рамки рисуются в OpenCV, а PIL используется только для
полосы панели и небольших «плиток» с текстом.
"""

from __future__ import annotations

import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detector import Face
from .paths import ensure_dir, imwrite

from . import palette

GREEN = palette.bgr(palette.ACCENT)
ORANGE = palette.bgr(palette.NOTICE)
RED = palette.bgr(palette.ALERT)
GRAY = palette.bgr(palette.FG_DIM)
WHITE = palette.bgr(palette.FG)
PANEL = palette.bgr(palette.BG_PANEL)
GOLD = palette.bgr(palette.PENDING)

_FONT_CANDIDATES = (
    "segoeui.ttf", "arial.ttf", "tahoma.ttf", "verdana.ttf", "calibri.ttf", "DejaVuSans.ttf",
)
_FONT_BOLD = ("segoeuib.ttf", "arialbd.ttf", "tahomabd.ttf", "calibrib.ttf")


def _rgb(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    return int(bgr[2]), int(bgr[1]), int(bgr[0])


@lru_cache(maxsize=64)
def _font(size: int = 16, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = _FONT_BOLD + _FONT_CANDIDATES if bold else _FONT_CANDIDATES
    for root in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", "/System/Library/Fonts"):
        for name in names:
            path = Path(root) / name
            if path.exists():
                try:
                    return ImageFont.truetype(str(path), size)
                except OSError:
                    continue
    return ImageFont.load_default()


class _TileCache:
    """Кэш готовых «плиток» с текстом: одна и та же надпись не перерисовывается каждый кадр."""

    def __init__(self, size: int = 256):
        self.size = size
        self._cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def get(self, text: str, size: int, color: tuple[int, int, int], bold: bool,
            background: tuple[int, int, int] | None) -> tuple[np.ndarray, np.ndarray] | None:
        key = (text, size, color, bold, background)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        font = _font(size, bold)
        left, top, right, bottom = font.getbbox(text)
        tw, th = right - left + 8, bottom - top + 8
        if tw <= 0 or th <= 0:
            return None
        rgba = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        ImageDraw.Draw(rgba).text((4 - left, 4 - top), text, font=font, fill=(*_rgb(color), 255))
        array = np.asarray(rgba)
        result = (array[:, :, 2::-1].copy(), array[:, :, 3].copy())  # BGR + alpha
        if len(self._cache) > self.size:
            self._cache.clear()
        self._cache[key] = result
        return result


_tiles = _TileCache()


def _text_tile(canvas: np.ndarray, xy: tuple[int, int], text: str, size: int,
               color: tuple[int, int, int], bold: bool = False,
               background: tuple[int, int, int] | None = None) -> None:
    """Рисует текст поверх кадра: готовая плитка кэшируется, копируется только она."""
    if not text:
        return
    tile = _tiles.get(text, size, color, bold, background)
    if tile is None:
        return
    bgr, alpha = tile
    th, tw = alpha.shape
    x, y = int(xy[0]), int(xy[1])
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(canvas.shape[1], x + tw), min(canvas.shape[0], y + th)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    sx, sy = x1 - x, y1 - y
    src_bgr = bgr[sy:sy + (y2 - y1), sx:sx + (x2 - x1)]
    src_alpha = alpha[sy:sy + (y2 - y1), sx:sx + (x2 - x1)].astype(np.float32) / 255.0
    if background is not None:
        canvas[y1:y2, x1:x2] = background
    dst = canvas[y1:y2, x1:x2].astype(np.float32)
    dst *= (1.0 - src_alpha)[:, :, None]
    dst += src_bgr * src_alpha[:, :, None]
    canvas[y1:y2, x1:x2] = dst.astype(np.uint8)


def _draw_face_boxes(canvas: np.ndarray, faces: list[Face],
                     labels: dict[int, tuple[str, float]], scale_x: float, scale_y: float) -> None:
    for face in faces:
        x1, y1 = int(face.x * scale_x), int(face.y * scale_y)
        x2, y2 = int((face.x + face.w) * scale_x), int((face.y + face.h) * scale_y)
        label, _score = labels.get(id(face), ("", 0.0))
        if label.startswith("OWNER"):
            color = GREEN
        elif label == "UNKNOWN":
            color = RED
        else:
            color = ORANGE if label else GRAY
        cv2.rectangle(canvas, (x1, y1), (x2, y2), PANEL, 4)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        if label == "UNKNOWN":
            cv2.rectangle(canvas, (x1 + 5, y1 + 5), (x2 - 5, y2 - 5), color, 1)


def draw_preview(frame: np.ndarray, size: tuple[int, int], faces: list[Face],
                 labels: dict[int, tuple[str, float]]) -> np.ndarray:
    """Превью Tk: одна отрисовка рамок в размере окна, весь текст рисует само окно."""
    h, w = frame.shape[:2]
    canvas = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR) if size != (w, h) else frame.copy()
    _draw_face_boxes(canvas, faces, labels, size[0] / w, size[1] / h)
    return canvas


def draw(frame: np.ndarray, *, status: str, status_color, faces: list[Face],
         labels: dict[int, tuple[str, float]], absence: float | None, countdown: float | None,
         db_count: int, fps: float, note: str = "", scale: float = 1.0,
         liveness_text: str = "") -> np.ndarray:
    """Панель статуса + рамки лиц. Кириллица работает, стоимость ~7 мс на 640x480."""
    if frame is None:
        return frame
    canvas = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR) if scale != 1.0 \
        else frame.copy()

    h, w = canvas.shape[:2]
    panel_h = max(70, int(h * 0.16))
    size = max(13, int(h * 0.036))

    # панель: полупрозрачная плашка в OpenCV (быстро)
    overlay = canvas[0:panel_h].copy()
    overlay[:] = PANEL
    cv2.addWeighted(overlay, 0.82, canvas[0:panel_h], 0.18, 0, canvas[0:panel_h])
    cv2.line(canvas, (0, panel_h), (w, panel_h), palette.bgr(palette.EDGE), 1)

    # рамки лиц
    _draw_face_boxes(canvas, faces, labels, scale, scale)

    # тексты
    _text_tile(canvas, (12, 8), status, size + 3, status_color, bold=True)
    _text_tile(canvas, (w - 12 - size * 5, 10), datetime.now().strftime("%H:%M:%S"), size, WHITE)
    # FPS округляем до целого: иначе строка меняется каждый кадр,
    # кэш «плиток» промахивается и PIL перерисовывает текст постоянно
    _text_tile(canvas, (12, panel_h - size - 12), f"База: {db_count}    {fps:2.0f} кадр/с", size - 2, GRAY)
    if liveness_text:
        _text_tile(canvas, (w - 12 - size * len(liveness_text) // 2, panel_h - size - 12),
                   liveness_text, size - 2, GRAY)

    if absence is not None and countdown is not None:
        color = RED if countdown < 10 else ORANGE
        _text_tile(canvas, (12, panel_h + 8),
                   f"Владельца нет {absence:4.0f} с · блокировка через {max(0.0, countdown):3.0f} с",
                   size, color, bold=True)

    if note:
        _text_tile(canvas, (12, h - size - 12), note, size - 2, GRAY,
                   background=PANEL)

    for face in faces:
        x, y, fw, fh = (int(v * scale) for v in face.box)
        label, score = labels.get(id(face), ("", 0.0))
        if not label:
            continue
        if label.startswith("OWNER"):
            color, text = GREEN, "ВЛАДЕЛЕЦ"
        elif label == "UNKNOWN":
            color, text = RED, "ЧУЖОЙ"
        else:
            color = ORANGE
            text = {"REGISTER": "РЕГИСТРАЦИЯ", "CHECK": "ПРОВЕРКА", "LIVE": "ПОДВИГАЙТЕ ГОЛОВОЙ"}.get(label, "ЛИЦО")
        if score:
            text = f"{text} {score:.2f}"
        _text_tile(canvas, (x + 2, max(0, y - size - 8)), text, size - 1, color, bold=True,
                   background=PANEL)

    return canvas


def save_capture(frame: np.ndarray, folder: Path, keep: int = 20, prefix: str = "capture") -> Path | None:
    if frame is None:
        return None
    ensure_dir(folder)
    path = Path(folder) / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.jpg"
    if not imwrite(path, frame):
        return None
    _prune(folder, keep)
    return path


def _prune(folder: Path, keep: int) -> None:
    if keep <= 0:
        return
    files = sorted(folder.glob("*.jpg"), key=lambda p: p.stat().st_mtime if p.exists() else 0)
    for old in files[:-keep]:
        try:
            old.unlink()
        except OSError:
            pass


class FpsMeter:
    def __init__(self):
        self._last = time.perf_counter()
        self.value = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        if dt > 0:
            self.value = 0.85 * self.value + 0.15 * (1.0 / dt) if self.value else 1.0 / dt
        return self.value
