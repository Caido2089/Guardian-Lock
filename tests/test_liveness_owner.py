"""Владелец с включённой проверкой живости не должен блокироваться ложно.

Регрессия: живность включается по умолчанию, а scan_interval = 1.5 c — за один скан
история движения не набирается. Раньше `verdict()` возвращал False («фото»),
владелец считался чужим, и срабатывала блокировка.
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

from guardian import config as cfgmod
from guardian.app import GuardianApp
from guardian.logging_setup import setup


def main() -> int:
    setup(None)
    logging.getLogger("guardian").setLevel(logging.ERROR)
    failures = 0

    def check(name: str, ok: bool, extra: str = "") -> None:
        nonlocal failures
        print(f"  [{'OK ' if ok else 'FAIL'}] {name}{(' — ' + extra) if extra else ''}")
        failures += 0 if ok else 1

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        cfg = cfgmod.normalize({
            "camera_source": "demo",
            "show_preview": False,
            "scan_interval": 1.5,          # как в боевых настройках
            "liveness_enabled": True,       # включена
            "liveness_strictness": "medium",
            "required_hits": 1,
            "lock_after_seconds": 3,        # агрессивно, чтобы ложная блокировка была видна
            "liveness_texture_threshold": 0.5,
            "log_to_file": False,
        })
        cfgmod.save(cfg, base)
        app = GuardianApp(cfg, dry_run=True, demo=True, base_dir=base)
        app.db.path = base / "data" / "faces.npz"

        runner = threading.Thread(target=app.run, kwargs={"with_menu": False}, daemon=True)
        runner.start()
        time.sleep(0.5)

        ok = app.collect_samples(6, replace=True)
        check("владелец записан", ok, f"{app.db.count} образцов")

        # ~12 c работы: при старом поведении (False вместо None) тут была бы блокировка
        deadline = time.time() + 12
        locks_seen = 0
        while time.time() < deadline:
            locks_seen = max(locks_seen, app.stats["locks"])
            time.sleep(0.2)

        check("ложной блокировки нет", locks_seen == 0, f"locks={locks_seen}")
        check("владелец остаётся видимым", app.owner_visible or app.last_liveness is not False,
              f"owner={app.owner_visible} live={app.last_liveness}")

        app._running.clear()
        runner.join(timeout=6)

    print(f"\nИтог: {'все проверки пройдены' if failures == 0 else str(failures) + ' ошибок'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())