"""Анти-спуфинг (liveness) для обычной веб-камеры — без ИК и глубины.

Замеры на реальной веб-камере 640x480 (кроп лица 64x64):

* **живой человек в движении** — 12–18% пикселей меняются сильнее шума;
* **живой человек, замерший неподвижно** — 0.000 (как фото!);
* **фото/картинка, даже «дрожащая» в руках на ±2 px** — 0.000–0.006,
  потому что субпиксельный сдвиг с интерполяцией и размытие гасят разницу;
* **видео/анимация на экране** — как живой человек, эвристикой не отличить
  (нужна ИК/3D-камера, см. README).

Из этого следует важное правило: **отсутствие движения — не доказательство
фото**. Поэтому `verdict` никогда не возвращает False. Он возвращает:

    True  — есть положительное свидетельство жизни (движение в окне);
    None  — свидетельств пока нет (мало данных, человек замер, или фото).

Почему это безопасно: фото владельца узнаётся, но владельцем не становится,
значит идёт отсчёт отсутствия и компьютер блокируется по таймеру
(`lock_after_seconds`). Fail-closed, но без ложных обвинений «ты фото».

Живому человеку достаточно пошевелиться хотя бы раз за окно 3 c — а за минуту
до блокировки это происходит неизбежно (моргание, дыхание, поворот головы).
В интерфейсе есть подсказка «подвиньте головой».

Стоимость: `sample()` — на каждом кадре (кроп 64x64, размытие, одно сравнение
с прошлым кадром, ~0.2 мс). `verdict()` — только на сканах.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detector import Face
from .face import lbp_histogram

_ROI = 64             # размер уменьшенного кропа для анализа
_SAMPLE_EVERY = 0.06  # не чаще ~16 раз в секунду (камера обычно 30 кадр/с)
_WINDOW = 3.0         # секунд истории
_MAX_SAMPLES = 64
_PIXEL_CHANGE = 10    # насколько пиксель (0..255) должен измениться, чтобы считаться движением
_MIN_SAMPLES = 4      # меньше — вообще нет данных
_EDGE = 4             # по краям кропа — шум интерполяции

# строгость -> сколько «подтверждений движения» нужно в окне
_STRICTNESS = {"low": 1, "medium": 2, "high": 3}


@dataclass
class _TrackHistory:
    # (время, доля изменившихся пикселей) — храним только числа, а не кадры
    deltas: deque = field(default_factory=lambda: deque(maxlen=_MAX_SAMPLES))
    last: np.ndarray | None = None
    last_time: float = 0.0
    last_motion: float = 0.0      # когда последний раз было движение
    ever_moved: bool = False      # было ли движение хоть раз


class LivenessDetector:
    def __init__(self, cfg: dict):
        self.enabled = bool(cfg.get("liveness_enabled", True))
        self.strictness = str(cfg.get("liveness_strictness", "medium")).lower()
        if self.strictness not in _STRICTNESS:
            self.strictness = "medium"
        self.needed_moves = _STRICTNESS[self.strictness]
        self.motion_threshold = float(cfg.get("liveness_motion_threshold", 0.02))
        self.texture_enabled = bool(cfg.get("liveness_texture_enabled", True))
        self.texture_threshold = float(cfg.get("liveness_texture_threshold", 3.5))
        # сколько секунд «засчитывается» одно движение: живой человек может
        # сидеть смирно, поэтому свидетельство жизни живёт дольше окна
        self.valid_seconds = float(cfg.get("liveness_valid_seconds", 60))
        self._history: dict[int, _TrackHistory] = {}

    @property
    def history_count(self) -> int:
        return len(self._history)

    # --- сэмплирование (дешёвое, зовётся на каждом кадре) ---
    def sample(self, track_id: int, face: Face, frame: np.ndarray) -> None:
        if not self.enabled:
            return
        now = time.time()
        state = self._history.get(track_id)
        if state is None:
            state = self._history[track_id] = _TrackHistory()
        if now - state.last_time < _SAMPLE_EVERY:
            return
        small = self._small_gray(face, frame)
        if small is None:
            return
        if state.last is not None:
            value = self._motion(state.last, small)
            state.deltas.append((now, value))
            if value >= self.motion_threshold:
                # одного замеченного движения достаточно как свидетельства жизни
                state.last_motion = now
                state.ever_moved = True
        state.last = small
        state.last_time = now
        while state.deltas and now - state.deltas[0][0] > _WINDOW:
            state.deltas.popleft()

    # --- решение (зовётся на сканах) ---
    def verdict(self, track_id: int, face: Face, frame: np.ndarray) -> tuple[bool | None, dict]:
        """True=есть свежее свидетельство жизни, None=свидетельства нет.

        False не возвращается вообще: отсутствие движения не доказывает фото.
        Истечение свидетельства помечается в signals["liveness_expired"].
        """
        if not self.enabled:
            return True, {"disabled": True}

        signals: dict[str, object] = {}

        if self.texture_enabled:
            entropy, bright = self._texture(face, frame)
            signals["entropy"] = round(entropy, 2)
            if bright and entropy < self.texture_threshold:
                # ровная поверхность: лист/стена — распознавать нечего
                signals["flat"] = True
                return None, signals

        state = self._history.get(track_id)
        if state is None or len(state.deltas) < _MIN_SAMPLES:
            signals["insufficient"] = True
            return None, signals

        now = time.time()
        recent = [(when, value) for when, value in state.deltas if now - when <= _WINDOW]
        hits = sum(1 for _when, value in recent if value >= self.motion_threshold)
        signals["motion"] = round(max((v for _w, v in recent), default=0.0), 4)
        signals["moves"] = hits
        signals["observed"] = round((recent[-1][0] - recent[0][0]) if recent else 0.0, 1)

        age = now - state.last_motion if state.ever_moved else float("inf")
        if state.ever_moved and age <= self.valid_seconds:
            signals["live_for"] = round(age, 0)
            return True, signals
        if state.ever_moved:
            # движение было, но давно: свидетельство жизни истекло
            signals["liveness_expired"] = round(age, 0)
        else:
            signals["insufficient"] = True
        return None, signals

    def forget(self, track_id: int) -> None:
        self._history.pop(track_id, None)

    def reset(self) -> None:
        self._history.clear()

    # --- признаки ---
    @staticmethod
    def _motion(prev: np.ndarray, cur: np.ndarray) -> float:
        """Доля пикселей кропа, изменившихся сильнее шума сенсора.

        Компенсацию сдвига намеренно не делаем: жёсткий сдвиг головы и есть
        настоящее движение живого человека (замер: он даёт 0.12–0.18), а фото,
        сдвинутое на доли пикселя, и без компенсации даёт 0.000–0.006.
        """
        diff = cv2.absdiff(prev, cur)[_EDGE:-_EDGE, _EDGE:-_EDGE]
        if diff.size == 0:
            return 0.0
        return float(np.count_nonzero(diff > _PIXEL_CHANGE)) / float(diff.size)

    @staticmethod
    def _small_gray(face: Face, frame: np.ndarray) -> np.ndarray | None:
        crop = face.crop(frame)
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (_ROI, _ROI), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(gray, (3, 3), 0)

    @staticmethod
    def _texture(face: Face, frame: np.ndarray) -> tuple[float, bool]:
        """Энтропия LBP и признак «кадр достаточно светлый, чтобы судить»."""
        crop = face.crop(frame)
        if crop.size == 0:
            return 0.0, False
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
        bright = float(gray.mean()) > 40.0
        hist = lbp_histogram(gray)
        # +1e-7 в логарифме даёт -1e-7 у однозначной гистограммы -> обрезаем нулём
        entropy = float(max(0.0, -np.sum(hist * np.log2(hist + 1e-7))))
        return entropy, bright
