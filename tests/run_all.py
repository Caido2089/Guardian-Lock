"""Запуск всех проверок: python tests/run_all.py"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def main() -> int:
    failures = 0
    for args in (
        ["-m", "guardian.selftest"],
        [str(ROOT / "tests" / "test_start_settings.py")],
        [str(ROOT / "tests" / "test_geometry.py")],
        [str(ROOT / "tests" / "test_ui_text.py")],
        [str(ROOT / "tests" / "test_logic.py")],
        [str(ROOT / "tests" / "test_liveness_owner.py")],
        [str(ROOT / "tests" / "test_replay.py")],
        [str(ROOT / "tests" / "test_failclosed.py")],
        [str(ROOT / "tests" / "test_monitoring.py")],
        [str(ROOT / "tests" / "test_dark.py")],
        [str(ROOT / "tests" / "test_smoke.py")],
        [str(ROOT / "tests" / "test_gui.py")],
        [str(ROOT / "tests" / "test_qt.py")],
    ):
        print(f"\n=== {' '.join(args)} ===")
        result = subprocess.run([PY, "-X", "utf8", *args], cwd=str(ROOT))
        if result.returncode != 0:
            failures += 1
    print(f"\nПровалено наборов: {failures}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
