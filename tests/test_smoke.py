"""Дымовой тест полного цикла без камеры и без реальной блокировки.

Запуск:  python -m tests.test_smoke   (или python tests/test_smoke.py)
Проверяет: запуск приложения, регистрацию, распознавание, счётчик подтверждений,
срабатывание таймера отсутствия в режиме имитации и корректную остановку.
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
from guardian.app import GuardianApp
from guardian.logging_setup import setup


def main() -> int:
    setup(None)
    logging.getLogger("guardian").setLevel(logging.WARNING)
    failures = 0

    def check(name: str, ok: bool, extra: str = "") -> None:
        nonlocal failures
        print(f"  [{'OK ' if ok else 'FAIL'}] {name}{(' — ' + extra) if extra else ''}")
        failures += 0 if ok else 1

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        data_dir = base / "data"
        cfg = cfgmod.normalize({
            "camera_source": "demo",
            "show_preview": False,
            "scan_interval": 0.25,
            "liveness_enabled": False,     # демо-кадр статичен, liveness проверяется отдельно
            "required_hits": 2,
            "lock_after_seconds": 10,
            "recognition_threshold": 0.40,
            "captures_to_keep": 2,
            "log_to_file": False,
        })
        cfgmod.save(cfg, base)

        app = GuardianApp(cfg, dry_run=True, demo=True, base_dir=base)
        app.db.path = data_dir / "faces.npz"          # изолированная база

        runner = threading.Thread(target=app.run, kwargs={"with_menu": False}, daemon=True)
        runner.start()
        time.sleep(0.6)
        check("приложение запустилось", runner.is_alive())

        # 1) регистрация владельца
        registered = app.collect_samples(12, replace=True)
        check("сбор образцов", registered, f"{app.db.count} в базе")
        check("база сохранена на диск", app.db.path.exists())

        # 2) распознавание своего лица
        deadline = time.time() + 8
        while time.time() < deadline and not app.owner_visible:
            time.sleep(0.1)
        check("владелец распознан", app.owner_visible, f"сканов={app.stats['scans']}")
        check("счётчик сработал (required_hits)", app.db.count > 0 and app.owner_visible)

        # 3) таймер отсутствия -> блокировка (dry-run)
        #    останавливаем цикл, чтобы демо-лицо не сбрасывало отсчёт, и проверяем логику напрямую
        app._running.clear()
        runner.join(timeout=5)
        check("поток завершился", not runner.is_alive())

        app.absence_since = time.time() - 30
        app.owner_visible = False
        app._check_absence(time.time(), np.zeros((480, 640, 3), np.uint8))
        time.sleep(1.0)
        check("блокировка по таймеру сработала", app.stats["locks"] == 1, app.stats["last_event"])
        check("таймер сбросился после имитации блокировки", app.absence_since is None)

        # 4) после остановки база не теряется
        check("база осталась на диске", app.db.path.exists())

    print(f"\nИтог: {'все проверки пройдены' if failures == 0 else str(failures) + ' ошибок'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
