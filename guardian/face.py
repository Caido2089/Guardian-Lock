"""Дескриптор лица и постоянная база «своих» лиц.

Основной дескриптор — **SFace** (`cv2.FaceRecognizerSF`, 128 чисел). Он реально
различает людей: замеры на веб-камере — своё лицо даёт косинус 0.79…1.00,
чужое/искажённое — заметно ниже порога 0.45. Модель лежит в `data/models` и
загружается один раз (~0.5 c), признак считается ~90 мс, поэтому он вызывается
только на сканах, а не на каждом кадре.

Запасной вариант — **LBP+HOG** (2020 чисел, ~4 мс). Он дешевле, но людей почти
не различает (синтетическое «лицо» даёт 0.96 при пороге 0.62), поэтому это
аварийный режим: в журнал пишется предупреждение. Модуль не падает, если модели
нет на диске.

База хранится в .npz (без pickle — безопасно и не ломается при смене numpy).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .logging_setup import get
from .paths import DATA_DIR, ascii_path, ensure_dir

FACE_SIZE = 128
SFACE_DIM = 128
_EPS = 1e-8
_LBP_WEIGHT = 0.5
_OFFSETS = ((-2, -2), (-2, 0), (-2, 2), (0, 2), (2, 2), (2, 0), (2, -2), (0, -2))

_MODEL_FILE = DATA_DIR / "models" / "face_recognition_sface_2021dec.onnx"


# ---------------------------------------------------------------- дескриптор
_hog = cv2.HOGDescriptor(
    _winSize=(FACE_SIZE, FACE_SIZE),
    _blockSize=(32, 32),
    _blockStride=(16, 16),
    _cellSize=(16, 16),
    _nbins=9,
)
_LBP_DIM = 256 + int(_hog.compute(np.zeros((FACE_SIZE, FACE_SIZE), np.uint8)).size)

_recognizer: "cv2.FaceRecognizerSF | None" = None
_recognizer_state = "unloaded"     # unloaded | ok | missing


def _sface() -> "cv2.FaceRecognizerSF | None":
    """Ленивая загрузка модели распознавания (один раз на процесс)."""
    global _recognizer, _recognizer_state
    if _recognizer_state != "unloaded":
        return _recognizer
    if not _MODEL_FILE.exists():
        _recognizer_state = "missing"
        get().warning("Модель распознавания не найдена (%s) — запасной режим LBP+HOG, "
                      "он плохо различает людей", _MODEL_FILE)
        return None
    try:
        # OpenCV не открывает ONNX по пути с кириллицей -> ascii_path делает копию
        _recognizer = cv2.FaceRecognizerSF.create(ascii_path(_MODEL_FILE), "")
        _recognizer_state = "ok"
        get().info("Распознавание лиц: модель SFace загружена")
    except cv2.error as exc:
        _recognizer, _recognizer_state = None, "missing"
        get().warning("Модель распознавания не загрузилась (%s) — запасной режим LBP+HOG", exc)
    return _recognizer


def backend_name() -> str:
    return "SFace" if _sface() is not None else "LBP+HOG"


def descriptor_dim() -> int:
    """Длина вектора текущего дескриптора (для проверки совместимости базы)."""
    return SFACE_DIM if _sface() is not None else _LBP_DIM


def lbp_histogram(gray: np.ndarray) -> np.ndarray:
    """LBP(8,2) -> 256-бинная нормированная гистограмма."""
    pad = 2
    h, w = gray.shape
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    lbp = np.zeros((h, w), dtype=np.uint8)
    for i, (dy, dx) in enumerate(_OFFSETS):
        shifted = padded[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
        lbp |= ((shifted >= gray).astype(np.uint8) << i)
    hist = np.bincount(lbp.ravel(), minlength=256).astype(np.float32)
    return hist / (hist.sum() + _EPS)


def preprocess(face_bgr: np.ndarray, align: bool = True) -> np.ndarray | None:
    """Кроп лица -> выровненный 128x128 серый кадр (или None, если кроп пуст)."""
    if face_bgr is None or face_bgr.size == 0:
        return None
    if align:
        face_bgr = align_face(face_bgr)
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(gray)


def align_face(face_bgr: np.ndarray) -> np.ndarray:
    """Поворот+масштаб по двум глазам; без глаз возвращает исходный кроп."""
    h, w = face_bgr.shape[:2]
    if h < 40 or w < 40:
        return face_bgr
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    eyes = _eye_cascade().detectMultiScale(gray, 1.1, 4, minSize=(max(12, w // 8), max(12, h // 10)))
    if len(eyes) < 2:
        return face_bgr
    eyes = sorted(eyes, key=lambda e: e[0])[:2]
    (lx, ly, lw, lh), (rx, ry, rw, rh) = eyes[0], eyes[1]
    left = (lx + lw / 2.0, ly + lh / 2.0)
    right = (rx + rw / 2.0, ry + rh / 2.0)
    dx, dy = right[0] - left[0], right[1] - left[1]
    dist = float(np.hypot(dx, dy))
    if dist < 4:
        return face_bgr
    angle = float(np.degrees(np.arctan2(dy, dx)))
    if abs(angle) > 30:  # слишком сильный "поворот" — скорее ошибка глаз, не трогаем
        return face_bgr
    scale = min(max((FACE_SIZE * 0.45) / dist, 0.5), 3.0)
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    return cv2.warpAffine(face_bgr, matrix, (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


_eyes = None


def _eye_cascade():
    global _eyes
    if _eyes is None:
        base = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
        _eyes = cv2.CascadeClassifier(ascii_path(base)) if base.exists() else cv2.CascadeClassifier()
    return _eyes


def describe(face_bgr: np.ndarray, align: bool = True) -> np.ndarray | None:
    """Кроп лица -> единичный вектор дескриптора (SFace, иначе LBP+HOG).

    Простое «обрезал и сжал до 112x112» — без выравнивания по точкам. Для
    выравнивания (когда есть точки YuNet) используй `describe_face`: он отдаёт
    `alignCrop` кадр целиком, в чьих координатах точки и посчитаны.
    """
    if face_bgr is None or face_bgr.size == 0:
        return None
    recognizer = _sface()
    if recognizer is not None:
        return _sface_descriptor(recognizer, face_bgr)
    return _lbp_descriptor(face_bgr, align)


def _align_crop(recognizer, image: np.ndarray, landmarks) -> np.ndarray | None:
    """SFace.alignCrop по 5 точкам.

    Важно: `alignCrop` **игнорирует bbox** из строки и трактует точки как
    координаты переданного изображения. Если скормить кроп, а точки оставить
    «кадровыми», выравнивание уедет за границы и вернёт почти чёрную картинку
    (проверено: яркость 2 против 83). Поэтому передаём изображение, в чьих
    координатах точки и посчитаны.
    """
    if image is None or image.size == 0:
        return None
    try:
        row = np.array([0.0, 0.0, float(image.shape[1]), float(image.shape[0]),
                        *[float(v) for point in landmarks for v in point],
                        1.0], dtype=np.float32).reshape(1, 15)
        aligned = recognizer.alignCrop(image, row)
    except (cv2.error, ValueError, TypeError):
        return None
    if aligned is None or aligned.size == 0:
        return None
    return aligned


def describe_face(frame: np.ndarray, face) -> np.ndarray | None:
    """Лицо (с точками YuNet) -> дескриптор с выравниванием SFace.

    SFace обучали на кропах, выровненных по пяти точкам (глаза, нос, углы рта),
    и `alignCrop` делает именно это. Точки у YuNet заданы в координатах кадра,
    поэтому в `alignCrop` отдаётся кадр целиком. Без точек (детектор Haar)
    честно откатываемся на обычный кроп.
    """
    if frame is None or frame.size == 0 or face is None:
        return None
    recognizer = _sface()
    landmarks = getattr(face, "landmarks", None)
    if recognizer is not None and landmarks is not None and len(landmarks) == 5:
        aligned = _align_crop(recognizer, frame, landmarks)
        if aligned is not None:
            return _sface_vector(recognizer, aligned)
    return describe(face.crop(frame))


def crop_quality(face_bgr: np.ndarray, min_brightness: float = 35.0,
                 min_contrast: float = 8.0) -> tuple[bool, str]:
    """Годится ли кроп для распознавания: свет и контраст.

    В темноте Haar «находит» лица в шуме матрицы: замер на выключенном свете дал
    среднюю яркость 12–20 и контраст 1–4, тогда как живое лицо в комнате даёт
    яркость 60+ и контраст 20+. Такой кроп SFace превращает в случайный вектор,
    и в базу попадает мусор (а потом владелец «не узнаётся»). Поэтому тёмный кадр
    не записываем и не распознаём — честно просим включить свет.

    Пороги намеренно ниже измеренных «тёмных» значений с запасом в обе стороны:
    вечернее освещение (яркость 50, контраст 15) проходит, тёмная комната — нет.
    """
    if face_bgr is None or face_bgr.size == 0:
        return False, "пустой кадр"
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    return _quality(gray, min_brightness, min_contrast)


def frame_quality(frame: np.ndarray, min_brightness: float = 35.0,
                  min_contrast: float = 8.0) -> tuple[bool, str]:
    """То же для целого кадра, но по уменьшенной копии — дешёво (~0.2 мс)."""
    if frame is None or frame.size == 0:
        return False, "пустой кадр"
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = gray.shape[:2]
    if w > 160:
        gray = cv2.resize(gray, (160, max(1, int(h * 160.0 / w))), interpolation=cv2.INTER_AREA)
    return _quality(gray, min_brightness, min_contrast)


def _quality(gray: np.ndarray, min_brightness: float, min_contrast: float) -> tuple[bool, str]:
    brightness = float(gray.mean())
    contrast = float(gray.std())
    if brightness < min_brightness:
        return False, "темно"
    if contrast < min_contrast:
        return False, "нет контраста"
    return True, ""


def _sface_descriptor(recognizer, crop: np.ndarray) -> np.ndarray | None:
    """SFace: признак 128-d по кропу Haar без фиктивных ориентиров."""
    if crop.ndim != 3 or crop.shape[2] != 3:
        return None
    h, w = crop.shape[:2]
    if h < 16 or w < 16:
        return None
    return _sface_vector(recognizer, cv2.resize(crop, (112, 112)))


def _sface_vector(recognizer, image: np.ndarray) -> np.ndarray | None:
    """112x112 BGR -> единичный вектор SFace."""
    if image is None or image.size == 0 or image.ndim != 3:
        return None
    if image.shape[0] < 16 or image.shape[1] < 16:
        return None
    try:
        vector = recognizer.feature(image).ravel().astype(np.float32)
    except cv2.error:
        return None
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < _EPS:
        return None
    return vector / norm


def descriptor_tag(aligned: bool = False) -> str:
    """Метка того, как посчитан дескриптор.

    База, записанная другим способом, несовместима даже при той же длине
    вектора (128 чисел): сходство между «просто кроп» и «выровненное лицо»
    всего ~0.67, а между кропом и LBP+HOG — вообще бессмысленно.
    """
    if _sface() is None:
        return "lbp+hog"
    return "sface+align" if aligned else "sface+crop"


def expected_tag(detector_backend: str) -> str:
    """Какой способ дескриптора даст текущая связка детектор+модель."""
    if _sface() is None:
        return "lbp+hog"
    return "sface+align" if detector_backend == "YuNet" else "sface+crop"


def _lbp_descriptor(face_bgr: np.ndarray, align: bool) -> np.ndarray | None:
    gray = preprocess(face_bgr, align=align)
    if gray is None:
        return None
    lbp = lbp_histogram(gray)
    hog_vec = _hog.compute(np.ascontiguousarray(gray)).ravel().astype(np.float32)
    hog_vec /= (np.linalg.norm(hog_vec) + _EPS)
    # нормируем обе части по отдельности: иначе LBP (сумма ~1) «тонет» в HOG (сумма ~25)
    lbp_vec = lbp / (np.linalg.norm(lbp) + _EPS)
    combined = np.concatenate([lbp_vec * _LBP_WEIGHT, hog_vec * (1.0 - _LBP_WEIGHT)])
    return (combined / (np.linalg.norm(combined) + _EPS)).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Косинусная мера 0..1 (в отличие от corrcoef не зависит от среднего)."""
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + _EPS
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))


# ---------------------------------------------------------------- база лиц
class FaceDatabase:
    FORMAT = 4

    def __init__(self, path: str | Path | None = None):
        from .storage import DATA
        self.path = Path(path) if path else DATA / "faces.npz"
        self._vectors: np.ndarray | None = None   # (N, D) float32
        self._labels: list[dict] = []
        self.tag: str | None = None
        self.load()

    # --- свойства ---
    @property
    def count(self) -> int:
        return 0 if self._vectors is None else int(self._vectors.shape[0])

    @property
    def initialized(self) -> bool:
        return self.count > 0

    @property
    def dim(self) -> int | None:
        """Размерность сохранённых векторов (None, если база пуста)."""
        return None if self._vectors is None else int(self._vectors.shape[1])

    def compatible(self, backend: str) -> bool:
        """Совместима ли база с текущей связкой детектор+модель.

        Одна и та же длина вектора ничего не значит: SFace по простому кропу и
        SFace по выровненному лицу дают 128 чисел, но сравнивать их нельзя
        (сходство между ними всего ~0.67). Поэтому база помнит метку способа
        и сверяется с тем, что реально выдаст `describe_face` сейчас.
        """
        if not self.initialized or self.dim != descriptor_dim():
            return False
        expected = expected_tag(backend)
        if self.tag is None:
            # база старого формата писалась обычным кропом (без выравнивания)
            return expected == "sface+crop"
        return self.tag == expected

    # --- хранение ---
    def load(self) -> bool:
        self._vectors, self._labels, self.tag = None, [], None
        if not self.path.exists():
            return False
        try:
            with np.load(str(self.path), allow_pickle=False) as data:
                vectors = np.asarray(data["vectors"], dtype=np.float32)
                meta = json.loads(str(data["meta"].item()))
        except (OSError, ValueError, KeyError) as exc:
            get().warning("База лиц повреждена (%s), начинаю с пустой", exc)
            return False
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            return False
        labels = meta.get("samples") or []
        if len(labels) != vectors.shape[0]:
            labels = [{} for _ in range(vectors.shape[0])]
        self._vectors, self._labels = vectors, labels
        self.tag = meta.get("tag")
        get().info("База лиц загружена: %d образцов", self.count)
        return True

    def save(self) -> None:
        ensure_dir(self.path.parent)
        meta = {"format": self.FORMAT, "saved_at": datetime.now().isoformat(timespec="seconds"),
                "backend": backend_name(), "dim": self.dim,
                "tag": self.tag or descriptor_tag(),
                "samples": self._labels}
        vectors = self._vectors if self._vectors is not None else np.zeros((0, 1), np.float32)
        tmp = self.path.with_name(self.path.name + ".tmp")
        # np.savez_compressed добавляет .npz к строковому пути -> пишем через файловый объект
        with open(tmp, "wb") as handle:
            np.savez_compressed(handle, vectors=vectors,
                                meta=np.array(json.dumps(meta, ensure_ascii=False)))
        os.replace(tmp, self.path)

    def backup(self, dest_dir: str | Path) -> Path | None:
        if not self.path.exists():
            return None
        dest_dir = ensure_dir(dest_dir)
        dst = Path(dest_dir) / f"{self.path.stem}_{datetime.now():%Y%m%d_%H%M%S}.npz"
        dst.write_bytes(self.path.read_bytes())
        return dst

    # --- наполнение ---
    def add(self, descriptor: np.ndarray, source: str = "registration",
            aligned: bool = False) -> None:
        row = descriptor.reshape(1, -1).astype(np.float32)
        tag = descriptor_tag(aligned)
        if self._vectors is None:
            self._vectors = row
            self.tag = tag
        else:
            if row.shape[1] != self._vectors.shape[1]:
                raise ValueError(
                    f"Размерность дескриптора {row.shape[1]} не совпадает с базой "
                    f"{self._vectors.shape[1]} — базу нужно записать заново")
            if self.tag is not None and self.tag != tag:
                raise ValueError(
                    f"База записана другим способом ({self.tag}, сейчас {tag}) "
                    "— её нужно записать заново")
            self._vectors = np.vstack([self._vectors, row])
        self._labels.append({"added": datetime.now().isoformat(timespec="seconds"), "source": source})

    def clear(self) -> None:
        self._vectors, self._labels, self.tag = None, [], None

    def match(self, descriptor: np.ndarray) -> tuple[float, int]:
        """Лучшее косинусное сходство и индекс образца."""
        if not self.initialized:
            return 0.0, -1
        if self._vectors.shape[1] != descriptor.shape[0]:
            return 0.0, -1
        vectors = self._vectors
        norms = np.linalg.norm(vectors, axis=1) + _EPS
        scores = (vectors @ descriptor) / (norms * (np.linalg.norm(descriptor) + _EPS))
        idx = int(np.argmax(scores))
        return float(np.clip(scores[idx], 0.0, 1.0)), idx
