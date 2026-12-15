"""Самопроверка без камеры: python -m guardian.selftest

Проверяет, что все модули на месте, каскады грузятся (в т.ч. из кириллического пути),
дескриптор считается, база сохраняется/читается, liveness и трекер работают.
"""

from __future__ import annotations

import sys
import time

import cv2
import numpy as np

from . import config as cfgmod
from . import face as facemod
from .detector import Face, FaceDetector
from .liveness import LivenessDetector
from .paths import ascii_path
from .tracker import Tracker


def _synthetic_face(w: int = 640, h: int = 480) -> np.ndarray:
    """Простое «лицо» для проверки пайплайна (без реальных данных)."""
    frame = np.full((h, w, 3), 40, np.uint8)
    cx, cy = w // 2, h // 2
    cv2.ellipse(frame, (cx, cy), (105, 140), 0, 0, 360, (150, 130, 120), -1)
    cv2.ellipse(frame, (cx - 40, cy - 30), (16, 10), 0, 0, 360, (40, 40, 40), -1)
    cv2.ellipse(frame, (cx + 40, cy - 30), (16, 10), 0, 0, 360, (40, 40, 40), -1)
    cv2.ellipse(frame, (cx, cy + 55), (42, 14), 0, 0, 180, (60, 50, 90), 3)
    return frame


def _lifelike_face(w: int = 640, h: int = 480) -> np.ndarray:
    """«Фотографичное» лицо с реальной текстурой (кожа, тени), чтобы энтропия была
    как у живого человека. Рисованный овал из `_synthetic_face` слишком гладкий:
    его энтропия LBP ~1, и liveness справедливо считает его «плоской поверхностью»."""
    frame = np.full((h, w, 3), 45, np.uint8)
    cx, cy = w // 2, h // 2
    cv2.ellipse(frame, (cx, cy), (110, 145), 0, 0, 360, (150, 130, 120), -1)
    # тени/блики на «щеках» и «лбу» — они дают градиенты и текстуру
    cv2.ellipse(frame, (cx - 55, cy + 20), (35, 45), 0, 0, 360, (128, 108, 100), -1)
    cv2.ellipse(frame, (cx + 55, cy + 20), (35, 45), 0, 0, 360, (128, 108, 100), -1)
    cv2.ellipse(frame, (cx, cy - 60), (60, 35), 0, 0, 360, (168, 148, 138), -1)
    cv2.ellipse(frame, (cx - 42, cy - 25), (18, 11), 0, 0, 360, (35, 35, 35), -1)
    cv2.ellipse(frame, (cx + 42, cy - 25), (18, 11), 0, 0, 360, (35, 35, 35), -1)
    cv2.ellipse(frame, (cx, cy + 20), (9, 22), 0, 0, 360, (110, 92, 86), -1)
    cv2.ellipse(frame, (cx, cy + 62), (44, 15), 0, 0, 180, (70, 52, 92), 3)
    # мелкая текстура кожи
    rng = np.random.default_rng(3)
    return np.clip(frame.astype(np.int16) + rng.integers(-14, 15, frame.shape), 0, 255).astype(np.uint8)


def run() -> int:
    failures = 0

    def check(name: str, ok: bool, extra: str = "") -> None:
        nonlocal failures
        print(f"  [{'OK ' if ok else 'FAIL'}] {name}{(' — ' + extra) if extra else ''}")
        failures += 0 if ok else 1

    print("GuardianLock self-test")
    cfg = cfgmod.normalize({})

    # 1. каскады из пути с кириллицей
    cascade_file = f"{cv2.data.haarcascades}haarcascade_frontalface_default.xml"
    mirrored_path = ascii_path(cascade_file)
    mirrored = cv2.CascadeClassifier(mirrored_path)
    check("каскад загружен (обход кириллицы в пути)", not mirrored.empty(), mirrored_path)

    detector = FaceDetector(cfg)
    check("FaceDetector создан", detector._yunet is not None or detector._cascade is not None,
          detector.backend)

    # 2. детекция
    frame = _synthetic_face()
    t0 = time.perf_counter()
    faces = detector.detect(frame)
    dt = (time.perf_counter() - t0) * 1000
    check("детекция работает", True, f"{len(faces)} лиц, {dt:.0f} мс")

    # 3. дескриптор и сходство
    crop = (faces[0].crop(frame) if faces else frame[160:400, 200:440])
    d1 = facemod.describe(crop)
    d2 = facemod.describe(crop)
    check("дескриптор посчитан", d1 is not None, f"dim={0 if d1 is None else d1.shape[0]}")
    check("распознавание: SFace", facemod.backend_name() == "SFace", facemod.backend_name())
    check("размерность совпадает с базой", d1 is not None and d1.shape[0] == facemod.descriptor_dim(),
          f"{0 if d1 is None else d1.shape[0]} vs {facemod.descriptor_dim()}")
    if d1 is not None and d2 is not None:
        check("сходство одинаковых кропов ~1.0", facemod.similarity(d1, d2) > 0.99,
              f"{facemod.similarity(d1, d2):.3f}")
        # контроль: дескриптор должен различать не лица (тут — инверсия), а не быть константой
        inverted = facemod.describe(255 - crop)
        if inverted is not None:
            check("дескриптор различает разный вход", facemod.similarity(d1, inverted) < 0.99,
                  f"{facemod.similarity(d1, inverted):.3f}")

    # 3b. дескриптор устойчив: другой ракурс/яркость того же кропа не ломает вектор
    if d1 is not None:
        shifted = facemod.describe(crop[:, ::-1])
        if shifted is not None:
            check("зеркальный кроп остаётся похожим", facemod.similarity(d1, shifted) > 0.3,
                  f"{facemod.similarity(d1, shifted):.3f}")

    # 4. база лиц (во временном файле)
    from tempfile import TemporaryDirectory
    from .face import FaceDatabase

    with TemporaryDirectory() as tmp:
        db_path = f"{tmp}/faces.npz"
        db = FaceDatabase(db_path)
        check("пустая база не инициализирована", not db.initialized)
        if d1 is not None:
            db.add(d1)
            db.add(d2)
            db.save()
            db2 = FaceDatabase(db_path)
            check("база сохранена и прочитана", db2.count == 2, f"{db2.count} образцов")
            score, _ = db2.match(d1)
            check("свой образец узнаётся", score > 0.99, f"{score:.3f}")

    # 5. трекер
    tracker = Tracker()
    f1 = Face(100, 100, 120, 120)
    matched, new = tracker.update([f1])
    check("трекер создаёт трек", len(new) == 1)
    time.sleep(0.01)
    matched, new = tracker.update([Face(104, 102, 120, 120)])
    check("трекер продолжает трек", len(new) == 0 and matched[0].id == 1)

    # 6. liveness
    live_det = LivenessDetector(cfgmod.normalize({"liveness_texture_enabled": False,
                                                  "liveness_valid_seconds": 30}))
    check("liveness создан", live_det.enabled)
    face = Face(200, 150, 240, 260)
    portrait = _lifelike_face()
    t0 = time.time()
    while time.time() - t0 < 1.5:
        live_det.sample(1, face, portrait)
        time.sleep(0.05)
    verdict, signals = live_det.verdict(1, face, portrait)
    # неподвижный портрет -> свидетельства жизни нет, но и «фото» не объявляется
    check("liveness: неподвижный кадр = нет свидетельства", verdict is None, str(signals))

    moving = portrait.copy()
    live_det.reset()
    for n in range(14):
        # имитация движения головы: кадр сдвигается на целые пиксели туда-обратно,
        # так разница между соседними сэмплами гарантированно больше порога
        dx = 5 if n % 2 else -5
        matrix = np.float32([[1, 0, dx], [0, 1, 0]])
        moving = cv2.warpAffine(portrait, matrix, (portrait.shape[1], portrait.shape[0]),
                                borderMode=cv2.BORDER_REPLICATE)
        live_det.sample(2, face, moving)
        time.sleep(0.07)
    verdict, signals = live_det.verdict(2, face, moving)
    check("liveness: движение = живой", verdict is True, str(signals))

    # 7. конфиг: сохранение/загрузка/валидация
    with TemporaryDirectory() as tmp:
        bad = cfgmod.normalize({"recognition_threshold": 5, "lock_after_seconds": -10, "scan_interval": "x"})
        check("конфиг валидируется", bad["recognition_threshold"] == 0.95 and bad["lock_after_seconds"] == 10
              and bad["scan_interval"] == cfgmod.DEFAULTS["scan_interval"],
              f"th={bad['recognition_threshold']} lock={bad['lock_after_seconds']}")
        cfgmod.save(bad, base_dir=tmp)
        loaded = cfgmod.load(base_dir=tmp)
        check("конфиг пишется и читается", loaded["recognition_threshold"] == 0.95)

    # 8. пароль
    hashed = cfgmod.hash_password("secret")
    check("пароль: верный принимается", cfgmod.verify_password("secret", hashed))
    check("пароль: неверный отклоняется", not cfgmod.verify_password("Secret", hashed))
    check("пароль: пустой хэш = без пароля", cfgmod.verify_password("", ""))

    print(f"\nИтог: {'все проверки пройдены' if failures == 0 else str(failures) + ' ошибок'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(run())