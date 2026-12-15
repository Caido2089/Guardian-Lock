"""Запуск из проекта или с рабочего стола."""

import os
import runpy
import sys
import traceback
from pathlib import Path

PROJECT = Path(__file__).resolve().parent


def _candidates() -> list[Path]:
    out = [PROJECT, PROJECT / "GuardianLock"]
    here = Path.home()
    for base in (
        here / "OneDrive" / "Рабочий стол",
        here / "OneDrive" / "Desktop",
        here / "Рабочий стол",
        here / "Desktop",
        here / "OneDrive" / "Documents",
        here / "Documents",
        Path("C:/"),
        Path("D:/"),
    ):
        out.append(base / "GuardianLock")
    return out


def find_project() -> Path | None:
    for path in _candidates():
        try:
            if (path / "guardian" / "gui.py").is_file() and (path / "GuardianGUI.pyw").is_file():
                return path
        except OSError:
            continue
    return None


def _log(message: str) -> None:
    try:
        folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "GuardianLock/logs"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "crash.log", "a", encoding="utf-8") as handle:
            handle.write(message + "\n")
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
    root = find_project()
    if root is None:
        message = ("Не найден проект GuardianLock.\n\n"
                   "Проверьте, что папка GuardianLock не перемещена.\n"
                   f"Ожидался путь: {PROJECT}")
        _log(message)
        _show_error(message)
        return 1

    try:
        sys.argv = [str(root / "GuardianGUI.pyw"),
                    *(arg for arg in sys.argv[1:] if arg != "--demo-launch")]
        return runpy.run_path(sys.argv[0])["main"]()
    except Exception:  # noqa: BLE001 - любой сбой показываем пользователю
        text = traceback.format_exc()
        _log(text)
        _show_error("Guardian Lock не смог запуститься.\n\n"
                    "Подробности в %LOCALAPPDATA%\\GuardianLock\\logs\\crash.log\n\n" + text.strip().splitlines()[-1])
        return 1


if __name__ == "__main__":
    raise SystemExit(main())