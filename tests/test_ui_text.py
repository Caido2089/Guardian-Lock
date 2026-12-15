"""Отрисовка кириллицы: cv2.putText рисовал '?', PIL должен рисовать буквы."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from guardian import ui
from guardian.detector import Face


def bright(frame: np.ndarray, box: tuple[int, int, int, int], thr: int = 330) -> int:
    x1, y1, x2, y2 = box
    return int(np.count_nonzero(frame[y1:y2, x1:x2].sum(axis=2) > thr))


def main() -> int:
    failures = 0

    def check(name: str, ok: bool, extra: str = "") -> None:
        nonlocal failures
        print(f"  [{'OK ' if ok else 'FAIL'}] {name}{(' — ' + extra) if extra else ''}")
        failures += 0 if ok else 1

    frame = np.full((480, 640, 3), 35, np.uint8)
    face = Face(200, 150, 240, 260)
    out = ui.draw(frame, status="ВЛАДЕЛЕЦ В КАДРЕ", status_color=ui.GREEN, faces=[face],
                  labels={id(face): ("OWNER", 0.87)}, absence=12.0, countdown=48.0,
                  db_count=10, fps=29.4, note="Проверка кириллицы",
                  liveness_text="живость: пройдена")

    check("отрисовка не падает", out is not None and out.shape == frame.shape)
    check("заголовок нарисован", bright(out, (4, 4, 360, 62)) > 100)
    check("строка обратного отсчёта", bright(out, (4, 78, 520, 132)) > 60)
    check("подпись лица", bright(out, (198, 100, 430, 152)) > 20)
    check("рамка лица", np.count_nonzero(out[150, 200:440].sum(axis=1) > 250) > 50)

    blank = ui.draw(frame, status="", status_color=ui.GREEN, faces=[], labels={},
                    absence=None, countdown=None, db_count=0, fps=0.0)
    check("текст добавляет пиксели", bright(out, (0, 0, 640, 140)) > bright(blank, (0, 0, 640, 140)) + 50)

    ru = ui.draw(frame, status="ВЛАДЕЛЕЦ", status_color=ui.GREEN, faces=[], labels={},
                 absence=None, countdown=None, db_count=1, fps=1.0)
    qq = ui.draw(frame, status="?", status_color=ui.GREEN, faces=[], labels={},
                 absence=None, countdown=None, db_count=1, fps=1.0)
    n_ru, n_qq = bright(ru, (0, 0, 220, 62), 200), bright(qq, (0, 0, 220, 62), 200)
    check("кириллица рисуется (не '?')", n_ru > 400 and n_ru > n_qq * 2, f"ru={n_ru} qq={n_qq}")

    font = ui._font(16)
    check("TTF-шрифт с кириллицей", hasattr(font, "path") and bool(font.path), type(font).__name__)
    check("есть глиф 'Ж'", font.getbbox("Ж")[2] - font.getbbox("Ж")[0] > 5)
    check("размер шрифта", ui._font(28).size == 28)

    print(f"\nИтог: {'все проверки пройдены' if failures == 0 else str(failures) + ' ошибок'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())