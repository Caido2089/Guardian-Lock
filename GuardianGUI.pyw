"""Графический запуск GuardianLock без консольного окна.

Запускайте файл двойным щелчком (pythonw.exe) — cmd не появится.
"""

from __future__ import annotations

import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from guardian.storage import LOGS


def _log_fatal(exc_text: str) -> None:
    try:
        logs = LOGS
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / "crash.log", "a", encoding="utf-8") as handle:
            handle.write(exc_text + "\n")
    except OSError:
        pass


def _show_error(text: str) -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Guardian Lock — ошибка запуска", text[:1500])
        root.destroy()
    except Exception:  # noqa: BLE001
        pass


def main() -> int:
    if "--check-build" in sys.argv:
        from guardian.check_build import check
        return check()

    # без консоли: stderr/stdout перенаправляем в файл, чтобы ничего не терялось
    try:
        venv = ROOT / ".venv"
        pythonw = venv / "Scripts" / "pythonw.exe"
        if (sys.platform == "win32" and pythonw.is_file()
                and Path(sys.executable) != pythonw and Path(sys.prefix).resolve() != venv.resolve()):
            subprocess.Popen([str(pythonw), str(ROOT / "GuardianGUI.pyw"), *sys.argv[1:]], cwd=ROOT)
            return 0
    except OSError as exc:
        _show_error(f"Не удалось запустить Python. Повторите установку через setup.bat.\n{exc}")
        return 1

    try:
        LOGS.mkdir(exist_ok=True)
        log_file = open(LOGS / "guardian_stdout.log", "a", encoding="utf-8")
        sys.stdout = log_file
        sys.stderr = log_file
    except OSError:
        pass

    try:
        if "--classic" in sys.argv:
            from guardian.gui import main as gui_main
        else:
            try:
                from guardian.qt_gui import main as gui_main
            except (ImportError, OSError):
                _log_fatal(traceback.format_exc())
                from guardian.gui import main as gui_main

        return gui_main()
    except ModuleNotFoundError as exc:
        _log_fatal(traceback.format_exc())
        _show_error(f"Не найден модуль {exc.name}. Запустите setup.bat в папке GuardianLock.")
        return 1
    except Exception:
        text = traceback.format_exc()
        _log_fatal(text)
        _show_error("Guardian Lock не смог запуститься.\n\n"
                    "Подробности в %LOCALAPPDATA%\\GuardianLock\\logs\\crash.log\n\n" + text.splitlines()[-1])
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
