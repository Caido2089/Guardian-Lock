"""Активная проверка живости по ориентирам YuNet."""

from __future__ import annotations

import math
import secrets

import numpy as np


_INSTRUCTIONS = {
    0: "Посмотрите прямо в камеру",
    -1: "Слегка поверните голову к своему правому плечу",
    1: "Слегка поверните голову к своему левому плечу",
}


def _head_turn(landmarks: np.ndarray | None) -> float | None:
    if landmarks is None or landmarks.shape != (5, 2):
        return None
    right_eye, left_eye, nose = landmarks[:3]
    dx, dy = left_eye - right_eye
    squared_span = float(dx * dx + dy * dy)
    if dx <= 0 or squared_span < 100:
        return None
    offset_x, offset_y = nose - (right_eye + left_eye) / 2
    yaw = float((offset_x * dx + offset_y * dy) / squared_span)
    return yaw if math.isfinite(yaw) else None


class ReplayCheck:
    TIMEOUT = 12.0
    HOLD_SECONDS = 0.25
    SCAN_INTERVAL = 0.30

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.reset()

    def reset(self) -> None:
        self.track_id: int | None = None
        self._poses: tuple[int, ...] = ()
        self._index = 0
        self._deadline = 0.0
        self._shown_at = 0.0
        self._held_since: float | None = None

    @property
    def prompt(self) -> str:
        if self._index >= len(self._poses):
            return ""
        return _INSTRUCTIONS[self._poses[self._index]]

    @property
    def progress(self) -> str:
        if not self.prompt:
            return ""
        return f"Поворот {min(3, self._index // 2 + 1)} из 3"

    def observe(self, track_id: int, landmarks: np.ndarray | None, now: float) -> bool:
        if self.track_id is not None and self.track_id != track_id:
            return False
        if self.track_id is None or (self.prompt and now >= self._deadline):
            turns = tuple(secrets.choice((-1, 1)) for _ in range(3))
            self.track_id = track_id
            self._poses = (0, turns[0], 0, turns[1], 0, turns[2], 0)
            self._index = 0
            self._deadline = now + self.TIMEOUT
            self._shown_at = now
            self._held_since = None
        yaw = _head_turn(landmarks)
        if self._index == len(self._poses):
            if yaw is not None:
                return True
            self.reset()
            return False

        target = self._poses[self._index]
        if yaw is None or now - self._shown_at < self.HOLD_SECONDS:
            self._held_since = None
            return False
        if target and yaw * target <= -0.21:
            # Поворот в другую сторону завершает попытку. Следующий скан выдаст новый запрос.
            self.reset()
            return False
        on_target = abs(yaw) <= 0.12 if target == 0 else yaw * target >= 0.21
        if not on_target:
            self._held_since = None
        elif self._held_since is None:
            self._held_since = now
        elif now - self._held_since >= self.HOLD_SECONDS:
            self._index += 1
            self._shown_at = now
            self._held_since = None
        return self._index == len(self._poses)
