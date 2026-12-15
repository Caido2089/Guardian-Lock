"""Тёмный кадр не должен попадать в базу и не должен блокировать как «чужой».

Замер на выключенном свете: средняя яркость 12–20, контраст 1–4.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging

import numpy as np

from guardian import config as cfgmod
from guardian import face as facemod
from guardian.app import GuardianApp
from guardian.logging_setup import setup


class DarkCamera:
    """Камера в тёмной комнате: шум матрицы, яркость ~15, контраст ~3."""

    def __init__(self):
        self.error = ""
        self.width, self.height, self.fps = 640, 480, 30
        self._rng = np.random.default_rng(7)

    def open(self) -> bool:
        return True

    def read(self):
        noise = self._rng.integers(0, 32, (self.height, self.width, 3), dtype=np.int16)
        return True, np.clip(noise + 6, 0, 255).astype(np.uint8)

    def close(self) -> None:
        pass


def main() -> int:
    setup(None)
    logging.getLogger("guardian").setLevel(logging.ERROR)
    failures = 0

    def check(name, ok, extra=""):
        nonlocal failures
        print(f"  [{'OK ' if ok else 'FAIL'}] {name}{(' — ' + extra) if extra else ''}")
        failures += 0 if ok else 1

    # 1. проверка качества кропа
    dark = np.full((120, 120, 3), 15, np.uint8)
    ok, why = facemod.crop_quality(dark)
    check("тёмный кроп отклонён", not ok and why == "темно", why)

    flat = np.full((120, 120, 3), 140, np.uint8)
    ok, why = facemod.crop_quality(flat)
    check("плоский (без контраста) кроп отклонён", not ok and why == "нет контраста", why)

    rng = np.random.default_rng(3)
    textured = np.clip(140 + rng.integers(-45, 46, (120, 120, 3)), 0, 255).astype(np.uint8)
    ok, why = facemod.crop_quality(textured)
    check("нормальный кроп принят", ok, why)

    # 2. в темноте запись не наполняет базу мусором
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        cfg = cfgmod.normalize({
            "camera_source": "demo", "show_preview": False, "scan_interval": 0.2,
            "liveness_enabled": False, "required_hits": 1, "lock_after_seconds": 3600,
            "log_to_file": False,
        })
        cfgmod.save(cfg, base)
        app = GuardianApp(cfg, dry_run=True, demo=True, base_dir=base)
        app.db.path = base / "data" / "faces.npz"
        app.camera = DarkCamera()          # подменяем на тёмную комнату

        runner = threading.Thread(target=app.run, kwargs={"with_menu": False}, daemon=True)
        runner.start()
        time.sleep(0.6)

        app.request_mode("register")
        time.sleep(3.0)
        check("в темноте база осталась пустой", app.db.count == 0, f"{app.db.count} образцов")
        check("приложение говорит про темноту", app.too_dark,
              f"too_dark={app.too_dark}, note={app._collect_note!r}")
        check("темнота не считается чужим лицом", app.stats["locks"] == 0,
              app.stats["last_event"])

        ok, message = app.finish_registration_early()
        check("досрочная запись в темноте отклонена", not ok, message)

        app.cancel_registration()
        app._running.clear()
        runner.join(timeout=5)

    print(f"\nИтог: {'все проверки пройдены' if failures == 0 else str(failures) + ' ошибок'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())