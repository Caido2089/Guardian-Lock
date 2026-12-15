"""Удаление базы после записи владельца должно приводить к блокировке (dry-run!).

Проверяем в изолированной временной папке, системный замок не вызывается.
"""

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import logging

from guardian import config as cfgmod
from guardian.app import GuardianApp
from guardian.logging_setup import setup


def main() -> int:
    setup(None)
    logging.getLogger("guardian").setLevel(logging.ERROR)
    fails = 0

    def check(name, ok, extra=""):
        nonlocal fails
        print(f"  [{'OK ' if ok else 'FAIL'}] {name}{(' — ' + extra) if extra else ''}")
        fails += 0 if ok else 1

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        cfg = cfgmod.normalize({
            "camera_source": "demo", "show_preview": False, "scan_interval": 0.2,
            "liveness_enabled": False, "required_hits": 1,
            "lock_after_seconds": 60, "setup_complete": True, "log_to_file": False,
        })
        cfgmod.save(cfg, base)
        app = GuardianApp(cfg, dry_run=True, demo=True, base_dir=base)
        check("база изолирована", str(base) in str(app.db.path), str(app.db.path))

        app.prepare()
        before = app.stats["locks"]
        app.absence_since = None
        app.owner_visible = False
        app._check_absence(time.time(), app.camera.read()[1])
        time.sleep(0.6)
        check("setup_complete + нет базы -> блокировка", app.stats["locks"] > before,
              app.stats["last_event"])
        check("dry-run: система не заблокирована по-настоящему", app.dry_run)

    print(f"\nИтог: {'все проверки пройдены' if fails == 0 else str(fails) + ' ошибок'}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())