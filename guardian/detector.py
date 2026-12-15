"""Детекция лиц: YuNet (ONNX) как основной, Haar как резерв.

Почему YuNet, а не Haar (замеры на этой веб-камере, кадр 640x480, вход 480x360):

* Haar находил лицо в 36–45% кадров и вдобавок регулярно выдавал ложные боксы
  60–90 px в углах комнаты (шторы, провода, тени). Дескриптор такого «лица» —
  случайный вектор, поэтому приходилось вводить отдельные пороги размера.
* YuNet находил то же лицо в 50/50 и 60/60 кадрах, стоит ~32 мс (Haar ~45 мс)
  и даёт 5 точек лица (глаза, нос, углы рта). Точки нужны SFace: `alignCrop`
  по ним выравнивает кроп заметно точнее, чем «обрезал и сжал».

Ложных срабатываний у YuNet почти нет: на пустой комнате он находит только
реально висящее в кадре маленькое фото (26 px), и порог размера это отсекает.

Haar остаётся резервом: если ONNX-модели нет на диске, приложение работает
как раньше (с ROI-подхватом и выравниванием гистограммы).

Важно про вход YuNet: он стабильно работает на 480x360. На 640x480 та же
модель на том же кадре молча возвращает 0 лиц (проверено многократно),
поэтому вход всегда масштабируется до ширины `detect_max_width`, а высота
считается из пропорций кадра.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .logging_setup import get
from .paths import DATA_DIR, PROJECT_ROOT, ascii_path

_ROTATIONS = (0, 90, 180, 270)

# порядок точек YuNet -> порядок, который ждёт SFace.alignCrop
# (правый глаз, левый глаз, нос, правый угол рта, левый угол рта)
_YUNET_LANDMARKS = 5

_YUNET_MODEL = DATA_DIR / "models" / "face_detection_yunet_2023mar.onnx"


class Face:
    """Лицо в координатах полного кадра.

    `landmarks` — 5 точек (x, y) в координатах кадра для выравнивания SFace.
    У Haar их нет: там выравнивание идёт по глазам отдельным каскадом.
    """

    __slots__ = ("x", "y", "w", "h", "score", "landmarks")

    def __init__(self, x: int, y: int, w: int, h: int, score: float = 1.0,
                 landmarks: np.ndarray | None = None):
        self.x, self.y, self.w, self.h, self.score = int(x), int(y), int(w), int(h), float(score)
        self.landmarks = landmarks

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2

    def iou(self, other: "Face") -> float:
        ax2, ay2 = self.x + self.w, self.y + self.h
        bx2, by2 = other.x + other.w, other.y + other.h
        ix = max(0, min(ax2, bx2) - max(self.x, other.x))
        iy = max(0, min(ay2, by2) - max(self.y, other.y))
        inter = ix * iy
        union = self.w * self.h + other.w * other.h - inter
        return inter / union if union > 0 else 0.0

    def crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1 = max(0, self.x), max(0, self.y)
        x2, y2 = min(w, self.x + self.w), min(h, self.y + self.h)
        return frame[y1:y2, x1:x2]

    def __repr__(self) -> str:
        return f"Face({self.x},{self.y},{self.w},{self.h})"


class FaceDetector:
    ROI_PAD = 1.6      # область повторного поиска = 160% прошлого бокса (только Haar)
    ROI_MIN = 24       # меньше — ROI-скан не имеет смысла
    MAX_ROI_MISSES = 3

    def __init__(self, cfg: dict):
        self.max_width = int(cfg["detect_max_width"])
        self.min_face = int(cfg["min_face_size"])
        # бокс меньше этого не считаем настоящим лицом: даже у YuNet изредка
        # проскакивают мелкие ложные боксы (фото на стене), а дескриптор такого
        # кропа — мусор. Замер: настоящее лицо за столом 150–300 px.
        self.reliable = max(self.min_face, int(cfg.get("recognition_min_face_size", 90)))
        self.scale_factor = float(cfg["haar_scale_factor"])
        self.min_neighbors = int(cfg["haar_min_neighbors"])
        self.rotations = _ROTATIONS if cfg.get("detect_rotations_enabled", False) else (0,)
        self.yunet_score = float(cfg.get("yunet_score_threshold", 0.7))

        backend = str(cfg.get("detector_backend", "auto")).lower()
        self._yunet = None
        if backend in ("auto", "yunet"):
            self._yunet = self._load_yunet()
            if self._yunet is None and backend == "yunet":
                get().warning("YuNet запрошен, но не загрузился — перехожу на Haar")
        self._cascade = None
        self._profile = None
        if self._yunet is None:
            self._cascade = self._load_cascade("haarcascade_frontalface_default.xml")
            self._profile = self._load_cascade("haarcascade_profileface.xml")

        self._last_box: tuple[int, int, int, int] | None = None
        self._roi_misses = 0

    @property
    def backend(self) -> str:
        return "YuNet" if self._yunet is not None else "Haar"

    @staticmethod
    def _load_yunet():
        """Загрузить YuNet один раз. OpenCV не читает путь с кириллицей -> ascii_path."""
        if not _YUNET_MODEL.exists():
            get().info("Модель детекции YuNet не найдена (%s) — используется Haar", _YUNET_MODEL)
            return None
        try:
            # размер входа задаётся перед каждым detect(): модель обучена под
            # конкретную сетку, и на «чужих» размерах может молча вернуть 0 лиц
            return cv2.FaceDetectorYN.create(ascii_path(_YUNET_MODEL), "", (480, 360),
                                            0.5, 0.3, 5000)
        except cv2.error as exc:
            get().warning("YuNet не загрузился (%s) — используется Haar", exc)
            return None

    @staticmethod
    def _load_cascade(name: str):
        """OpenCV не читает путь с кириллицей -> копия в ASCII-путь через paths.ascii_path."""
        candidates = [Path(cv2.data.haarcascades) / name, PROJECT_ROOT / "data" / name]
        for candidate in candidates:
            if not candidate.exists():
                continue
            cascade = cv2.CascadeClassifier(ascii_path(candidate))
            if not cascade.empty():
                return cascade
            get().debug("Каскад не загрузился: %s", candidate)
        get().warning("Каскад %s не найден — использовать его нельзя", name)
        return None

    def reset(self) -> None:
        """Забыть прошлый бокс (после смены настроек/очистки треков)."""
        self._last_box = None
        self._roi_misses = 0

    # --- основной вход ---
    def detect(self, frame: np.ndarray) -> list[Face]:
        if frame is None or frame.size == 0:
            return []
        if self._yunet is not None:
            return self._detect_yunet(frame)
        return self._detect_haar(frame)

    # --- YuNet ---
    def _detect_yunet(self, frame: np.ndarray) -> list[Face]:
        h, w = frame.shape[:2]
        scale = 1.0
        image = frame
        if w > self.max_width:
            scale = self.max_width / float(w)
            image = cv2.resize(frame, (self.max_width, max(1, int(h * scale))),
                               interpolation=cv2.INTER_AREA)
        image = np.ascontiguousarray(image)
        ih, iw = image.shape[:2]
        self._yunet.setInputSize((iw, ih))
        try:
            _retval, faces = self._yunet.detect(image)
        except cv2.error as exc:
            get().warning("YuNet не смог обработать кадр (%s) — пропускаю", exc)
            return []
        if faces is None or len(faces) == 0:
            return []
        inv = 1.0 / scale
        result: list[Face] = []
        for row in faces:
            if float(row[-1]) < self.yunet_score:
                continue
            fx, fy, fw, fh = (float(v) for v in row[:4])
            points = np.asarray(row[4:4 + _YUNET_LANDMARKS * 2], dtype=np.float32).reshape(-1, 2)
            result.append(Face(fx * inv, fy * inv, fw * inv, fh * inv, score=float(row[-1]),
                               landmarks=points * inv))
        result = [f for f in result if min(f.w, f.h) >= self.min_face]
        return self._dedupe(result)

    # --- Haar (резерв) ---
    def _detect_haar(self, frame: np.ndarray) -> list[Face]:
        gray, scale = self._prepare(frame)

        # 1) дешёвый повторный поиск вокруг прошлого бокса
        found = self._scan_roi(gray, scale)
        # ROI мог зацепиться только за мелкий ложный бокс — тогда нужен полный скан
        if not found or max(min(f.w, f.h) for f in found) < self.reliable:
            full = self._scan(gray, scale)
            if full:
                found = full
        # 2) тёмный/малоконтрастный кадр: выравнивание гистограммы как запасной вариант
        if not found:
            found = self._scan(cv2.equalizeHist(gray), scale)

        # 3) повороты/профиль — только если включены в настройках и лицо не найдено
        if not found and self.rotations != (0,):
            if self._profile is not None:
                found += self._scan_rotated(gray, scale, self._profile, mirror=True)
            if not found:
                found += self._scan_rotated(gray, scale, self._cascade)

        result = [f for f in self._dedupe(found) if min(f.w, f.h) >= self.min_face]
        if result:
            best = max(result, key=lambda f: f.w * f.h)
            if min(best.w, best.h) >= self.reliable:
                # запоминаем только надёжный бокс, иначе ROI «залипнет» на мусоре
                self._last_box = best.box
                self._roi_misses = 0
            else:
                self._last_box = None
                self._roi_misses += 1
        else:
            self._roi_misses += 1
            if self._roi_misses >= self.MAX_ROI_MISSES:
                self._last_box = None
        return result

    # --- внутреннее (Haar) ---
    def _prepare(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Серый кадр нужной ширины + коэффициент масштаба.

        `equalizeHist` здесь намеренно НЕ применяется: на нормальном освещении
        он замедляет скан втрое и находит лицо реже. Выравнивание включается
        отдельным проходом только когда лицо не нашлось (см. `_detect_haar`).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        scale = 1.0
        if w > self.max_width:
            scale = self.max_width / float(w)
            gray = cv2.resize(gray, (self.max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return gray, scale

    def _scan_roi(self, gray: np.ndarray, scale: float) -> list[Face]:
        """Поиск только в области вокруг прошлого бокса — втрое дешевле полного скана."""
        if self._last_box is None:
            return []
        x, y, w, h = (v * scale for v in self._last_box)
        cx, cy = x + w / 2.0, y + h / 2.0
        x1 = max(0, int(cx - w * self.ROI_PAD / 2))
        y1 = max(0, int(cy - h * self.ROI_PAD / 2))
        x2 = min(gray.shape[1], int(cx + w * self.ROI_PAD / 2))
        y2 = min(gray.shape[0], int(cy + h * self.ROI_PAD / 2))
        if x2 - x1 < self.ROI_MIN or y2 - y1 < self.ROI_MIN:
            return []
        # лицо в рамке заведомо крупнее половины прошлого бокса
        return self._scan(gray[y1:y2, x1:x2], scale, min_px=max(16, int(min(w, h) * 0.7)),
                          offset=(x1, y1))

    def _scan(self, gray: np.ndarray, scale: float, cascade=None, minsize_scale: float | None = None,
              min_px: float | None = None, offset: tuple[int, int] = (0, 0)) -> list[Face]:
        cascade = cascade or self._cascade
        if cascade is None:
            return []
        if min_px is None:
            # minSize задаётся в координатах того кадра, который реально сканируем,
            # иначе при детекции на уменьшенном кадре каскад тратит время на окна,
            # которые всё равно отфильтруются
            min_px = self.min_face * (scale if minsize_scale is None else minsize_scale) * 0.9
        minsize = max(16, int(min_px))
        rects = cascade.detectMultiScale(
            gray, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors,
            minSize=(minsize, minsize), maxSize=(gray.shape[1], gray.shape[0]),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(rects) == 0:
            return []
        inv = 1.0 / scale
        ox, oy = offset
        return [Face((x + ox) * inv, (y + oy) * inv, w * inv, h * inv) for (x, y, w, h) in rects]

    def _scan_rotated(self, gray: np.ndarray, scale: float, cascade, mirror: bool = False) -> list[Face]:
        h, w = gray.shape[:2]
        found: list[Face] = []
        flipped = cv2.flip(gray, 1) if mirror else None
        for angle in (90, 180, 270):
            rotated = cv2.rotate(gray, _ROTATE_CODES[angle])
            rects = self._scan(rotated, 1.0, cascade, minsize_scale=scale)
            found += [_rotate_face_back(f, angle, w, h) for f in rects]
            if flipped is not None:
                rotated = cv2.rotate(flipped, _ROTATE_CODES[angle])
                rects = self._scan(rotated, 1.0, cascade, minsize_scale=scale)
                # зеркальный кадр: возвращаем координаты на место по X
                found += [_mirror_face_back(_rotate_face_back(f, angle, w, h), w) for f in rects]
        inv = 1.0 / scale
        for face in found:
            face.x, face.y, face.w, face.h = (int(v * inv) for v in (face.x, face.y, face.w, face.h))
        return found

    @staticmethod
    def _dedupe(faces: list[Face], threshold: float = 0.35) -> list[Face]:
        faces = sorted(faces, key=lambda f: f.w * f.h, reverse=True)
        kept: list[Face] = []
        for face in faces:
            if all(face.iou(other) < threshold for other in kept):
                kept.append(face)
        return kept


_ROTATE_CODES = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}


def _dst_to_src_matrix(angle: int, src_w: int, src_h: int) -> np.ndarray:
    """Аффинная матрица «координаты повёрнутого кадра -> координаты исходного»."""
    if angle == 90:      # dst(x, y) = src(y, W-1-x)
        return np.array([[0, -1, src_w - 1], [1, 0, 0]], dtype=np.float64)
    if angle == 180:
        return np.array([[-1, 0, src_w - 1], [0, -1, src_h - 1]], dtype=np.float64)
    if angle == 270:     # dst(x, y) = src(H-1-y, x)
        return np.array([[0, 1, 0], [-1, 0, src_h - 1]], dtype=np.float64)
    raise ValueError(angle)


def _rotate_face_back(face: Face, angle: int, width: int, height: int) -> Face:
    """Бокс из повёрнутого кадра -> бокс в исходном кадре (через углы, а не центры)."""
    matrix = _dst_to_src_matrix(angle, width, height)
    x1, y1 = face.x, face.y
    x2, y2 = face.x + face.w, face.y + face.h
    corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=np.float64)
    mapped = corners @ matrix.T
    left, top = mapped[:, 0].min(), mapped[:, 1].min()
    right, bottom = mapped[:, 0].max(), mapped[:, 1].max()
    return Face(left, top, right - left, bottom - top)


def _mirror_face_back(face: Face, width: int) -> Face:
    return Face(width - face.x - face.w, face.y, face.w, face.h)
