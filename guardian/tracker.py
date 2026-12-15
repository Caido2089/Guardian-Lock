"""Трекинг лиц между сканами (для счётчика подтверждений и liveness)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .detector import Face


@dataclass
class Track:
    id: int
    face: Face
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    hits: int = 0          # успешных подтверждений подряд
    misses: int = 0        # промахов подряд
    verified: bool = False  # подтверждён как владелец
    unknown_since: float | None = None
    observation: Face = field(init=False)

    def __post_init__(self) -> None:
        self.observation = self.face

    @property
    def age(self) -> float:
        return time.time() - self.first_seen

    def update(self, face: Face) -> None:
        self.observation = face
        # сглаживание бокса, чтобы трек не дёргался
        self.face = Face(
            *(int(0.6 * new + 0.4 * old) for new, old in zip(face.box, self.face.box)),
        )
        self.last_seen = time.time()
        self.misses = 0

    def miss(self) -> None:
        self.misses += 1


class Tracker:
    def __init__(self, iou_threshold: float = 0.25, max_misses: int = 3, ttl: float = 6.0):
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.ttl = ttl
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    def __iter__(self):
        return iter(self._tracks.values())

    def __len__(self) -> int:
        return len(self._tracks)

    def get(self, track_id: int) -> Track | None:
        return self._tracks.get(track_id)

    def update(self, faces: list[Face]) -> tuple[list[Track], list[Track]]:
        """Возвращает (совпавшие, новые) треки."""
        now = time.time()
        unmatched = list(faces)
        matched: list[Track] = []
        new_tracks: list[Track] = []

        for track in sorted(self._tracks.values(), key=lambda t: t.last_seen, reverse=True):
            best, best_iou = None, self.iou_threshold
            for face in unmatched:
                score = track.face.iou(face)
                if score > best_iou:
                    best, best_iou = face, score
            if best is not None:
                unmatched.remove(best)
                track.update(best)
                matched.append(track)
            else:
                track.miss()

        for face in unmatched:
            track = Track(self._next_id, face)
            self._tracks[self._next_id] = track
            self._next_id += 1
            matched.append(track)
            new_tracks.append(track)

        for track_id in list(self._tracks):
            track = self._tracks[track_id]
            if track.misses > self.max_misses or now - track.last_seen > self.ttl:
                del self._tracks[track_id]

        return matched, new_tracks

    def clear(self) -> None:
        self._tracks.clear()
