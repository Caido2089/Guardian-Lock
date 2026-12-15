"""Автозапуск GuardianLock при входе в Windows — без консольного окна.

Использует Планировщик задач (schtasks): pythonw.exe не создаёт консоль,
а задача запускается от текущего пользователя при входе в систему.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

TASK_NAME = "GuardianLock"
ROOT = Path(__file__).resolve().parents[1]


def _pythonw() -> Path:
    candidate = ROOT / ".venv" / "Scripts" / "pythonw.exe"
    return candidate if candidate.exists() else Path(sys.executable).with_name("pythonw.exe")


def command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [str(_pythonw()), str(ROOT / "GuardianGUI.pyw")]


def install() -> tuple[bool, str]:
    if sys.platform != "win32":
        return False, "Автозапуск реализован только для Windows"
    launch = subprocess.list2cmdline(command())
    try:
        result = subprocess.run(
            ["schtasks", "/Create", "/TN", TASK_NAME, "/SC", "ONLOGON",
             "/TR", launch, "/RL", "LIMITED", "/F"],
            capture_output=True, text=True, errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW, timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"Не удалось выполнить schtasks: {exc}"
    if result.returncode != 0:
        return False, (result.stderr or result.stdout or "код ошибки " + str(result.returncode)).strip()
    return True, "Автозапуск включён: Guardian Lock стартует при входе в систему"


def remove() -> tuple[bool, str]:
    if sys.platform != "win32":
        return False, "Только для Windows"
    try:
        result = subprocess.run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"],
                                capture_output=True, text=True, errors="replace",
                                creationflags=subprocess.CREATE_NO_WINDOW, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"Не удалось выполнить schtasks: {exc}"
    if result.returncode != 0:
        return False, (result.stderr or result.stdout or "задача не найдена").strip()
    return True, "Автозапуск отключён"


def status() -> bool:
    if sys.platform != "win32":
        return False
    try:
        result = subprocess.run(["schtasks", "/Query", "/TN", TASK_NAME],
                                capture_output=True, text=True, errors="replace",
                                creationflags=subprocess.CREATE_NO_WINDOW, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0
