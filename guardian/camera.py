"""Работа с камерой: фоновое чтение кадров + честная ошибка вместо тихой заглушки."""

from __future__ import annotations

import platform
import threading
import time
from typing import Any

import cv2
import numpy as np

from .logging_setup import get


def _backends() -> list[tuple[str, int]]:
    """Порядок важен: DirectShow на слабых ПК заметно дешевле MSMF.

    MSMF тянет кадры на 30 кадр/с и съедает ~13% ядра только на захват,
    DirectShow отдаёт те же 640x480 за ~3%. MSMF остаётся запасным вариантом
    для камер, которые не умеют DSHOW.
    """
    if platform.system().lower() == "windows":
        return [("dshow", cv2.CAP_DSHOW), ("msmf", cv2.CAP_MSMF), ("any", cv2.CAP_ANY)]
    return [("any", cv2.CAP_ANY)]


def _open_capture(source: Any, width: int, height: int, fps: int) -> cv2.VideoCapture:
    problems: list[str] = []
    for name, backend in _backends():
        try:
            cap = cv2.VideoCapture(source, backend) if backend != cv2.CAP_ANY else cv2.VideoCapture(source)
        except cv2.error:
            continue
        if not cap.isOpened():
            cap.release()
            problems.append(name)
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = cap.read()
        if ok and frame is not None:
            get().info("Камера: бэкенд %s, %dx%d", name, frame.shape[1], frame.shape[0])
            return cap
        cap.release()
        problems.append(name)
    raise RuntimeError(
        "Не удалось получить кадр с камеры "
        f"(source={source!r}, перепробованы: {', '.join(problems) or 'нет'}). "
        "Проверьте, что камера не занята другим приложением "
        "и разрешён доступ в Параметры → Конфиденциальность → Камера."
    )


class Camera:
    """Потоковый читатель: главный цикл всегда берёт последний кадр, без накопления лага."""

    def __init__(self, source: Any = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str | None = None

    # --- управление ---
    def open(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="camera-reader", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        # Только поток захвата владеет VideoCapture, в том числе при освобождении устройства.
        while not self._stop.is_set():
            try:
                cap = _open_capture(self.source, self.width, self.height, self.fps)
            except (RuntimeError, cv2.error) as exc:
                self._error = str(exc)
                self._stop.wait(2.0)
                continue
            try:
                self._read_frames(cap)
            finally:
                cap.release()
            self._stop.wait(2.0)

    def _read_frames(self, cap: cv2.VideoCapture) -> None:
        failed_since = None
        while not self._stop.is_set():
            try:
                ok, frame = cap.read()
            except cv2.error:
                ok, frame = False, None
            if self._stop.is_set():
                return
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._seq += 1
                self._error = None
                failed_since = None
                self._stop.wait(0.001)
                continue
            with self._lock:
                self._frame = None
            self._error = "Кадр не получен (камера отключена или занята)"
            if not isinstance(self.source, int):
                # Видеофайл не следует автоматически перематывать при достижении конца.
                self._stop.wait()
                return
            now = time.monotonic()
            if failed_since is None:
                failed_since = now
            elif now - failed_since >= 1.0:
                return
            self._stop.wait(0.1)

    # --- чтение ---
    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame

    @property
    def sequence(self) -> int:
        with self._lock:
            return self._seq

    @property
    def error(self) -> str | None:
        return self._error

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        with self._lock:
            self._frame = None
        get().debug("Камера закрыта")

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class SyntheticCamera:
    """Демо-режим без камеры: «живое» лицо, чтобы проверить логику и UI.

    Лицо анимируется нежёстко — моргает и меняет форму рта. Глобального сдвига
    нет намеренно: компенсация сдвига в liveness его всё равно убрала бы, а живой
    человек отличается именно локальной мимикой (моргание, дыхание, речь).
    """

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        self.width = width
        self.height = height
        self.fps = fps
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._start = time.time()
        rng = np.random.default_rng(1)
        self._rng = rng
        # фон рисуется один раз, лицо — поверх, каждый кадр (оно «живое»)
        backdrop = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        backdrop[:] = (38, 32, 32)
        self._backdrop = np.clip(backdrop.astype(np.int16) + rng.integers(-12, 12, backdrop.shape),
                                 0, 255).astype(np.uint8)
        self._make()

    def _make(self) -> None:
        self._frame = self._backdrop.copy()
        self._draw_face(self._frame, time.time())

    def _draw_face(self, img: np.ndarray, now: float) -> None:
        cx, cy = self.width // 2, self.height // 2
        cv2.ellipse(img, (cx, cy), (105, 140), 0, 0, 360, (150, 130, 120), -1)
        # моргание: веки закрываются 0.25 c примерно раз в 2 секунды
        phase = (now - self._start) % 2.0
        eye_open = 0.0 < phase < 1.85
        eye_h = 10 if eye_open else 2
        cv2.ellipse(img, (cx - 40, cy - 30), (16, eye_h), 0, 0, 360, (40, 40, 40), -1)
        cv2.ellipse(img, (cx + 40, cy - 30), (16, eye_h), 0, 0, 360, (40, 40, 40), -1)
        # рот «дышит»/говорит: ширина и высота дуги меняются плавно
        mouth = 40 + int(10 * np.sin(now * 2.4))
        height = 12 + int(5 * np.sin(now * 3.1))
        cv2.ellipse(img, (cx, cy + 55), (mouth, height), 0, 0, 180, (60, 50, 90), 3)
        cv2.putText(img, "DEMO MODE - no camera", (12, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (200, 200, 200), 1, cv2.LINE_AA)

    def open(self) -> None:
        if self._frame is None:
            self._make()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._frame is None:
            return False, None
        self._seq += 1
        frame = self._backdrop.copy()
        self._draw_face(frame, time.time())
        noise = self._rng.integers(-4, 4, frame.shape)
        return True, np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    @property
    def sequence(self) -> int:
        return self._seq

    @property
    def error(self) -> str | None:
        return None

    def close(self) -> None:
        self._frame = None

    def __enter__(self) -> "SyntheticCamera":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def create_camera(cfg: dict[str, Any]) -> Camera | SyntheticCamera:
    source = cfg.get("camera_source", 0)
    if isinstance(source, str) and source.lower() == "demo":
        get().warning("Демо-режим: камера не используется")
        return SyntheticCamera(cfg["camera_width"], cfg["camera_height"], cfg["camera_fps"])
    return Camera(source, cfg["camera_width"], cfg["camera_height"], cfg["camera_fps"])
