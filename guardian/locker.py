"""Блокировка рабочей станции (Windows / macOS / Linux)."""

from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
from ctypes import wintypes

from .logging_setup import get


class _SessionInfoPrefix(ctypes.Structure):
    """Начало WTSINFOEXW до SessionFlags, включая выравнивание объединения Data."""

    _fields_ = [
        ("level", wintypes.DWORD),
        ("_padding", wintypes.DWORD),
        ("session_id", wintypes.DWORD),
        ("connection_state", ctypes.c_int),
        ("flags", wintypes.LONG),
    ]


class SystemLocker:
    def __init__(self, dry_run: bool = False):
        self.os_type = platform.system().lower()
        self.dry_run = dry_run

    def session_is_locked(self) -> bool | None:
        """Состояние текущего сеанса Windows, если его удалось получить."""
        if self.dry_run or self.os_type != "windows":
            return None
        wts_current_session = wintypes.DWORD(-1)
        wts_session_info_ex = 25
        buffer = ctypes.c_void_p()
        size = wintypes.DWORD()
        try:
            wtsapi = ctypes.windll.wtsapi32
            query = wtsapi.WTSQuerySessionInformationW
            query.argtypes = (
                wintypes.HANDLE, wintypes.DWORD, ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD),
            )
            query.restype = wintypes.BOOL
            free = wtsapi.WTSFreeMemory
            free.argtypes = (ctypes.c_void_p,)
            free.restype = None
            if not query(None, wts_current_session, wts_session_info_ex,
                         ctypes.byref(buffer), ctypes.byref(size)):
                return None
            try:
                if buffer and size.value >= ctypes.sizeof(_SessionInfoPrefix):
                    info = ctypes.cast(buffer, ctypes.POINTER(_SessionInfoPrefix)).contents
                    if info.level == 1 and info.flags in (0, 1):
                        return info.flags == 0
            finally:
                free(buffer)
        except (OSError, AttributeError):
            pass
        return None

    def lock(self) -> bool:
        if self.dry_run:
            get().warning("DRY-RUN: блокировка системы пропущена")
            return True
        try:
            if self.os_type == "windows":
                return bool(ctypes.windll.user32.LockWorkStation())
            if self.os_type == "darwin":
                subprocess.run(
                    ["/System/Library/CoreServices/Menu Extras/User.menu/Contents/Resources/CGSession", "-suspend"],
                    check=False, timeout=10,
                )
                return True
            if self.os_type == "linux":
                commands = [
                    ["loginctl", "lock-session"],
                    ["xdg-screensaver", "lock"],
                    ["gnome-screensaver-command", "-l"],
                    ["dm-tool", "lock"],
                ]
                for cmd in commands:
                    if shutil.which(cmd[0]) is None:
                        continue
                    result = subprocess.run(cmd, capture_output=True, timeout=10, check=False)
                    if result.returncode == 0:
                        return True
                return False
        except (OSError, subprocess.SubprocessError, AttributeError) as exc:
            get().error("Не удалось заблокировать систему: %s", exc)
        return False

    def supported(self) -> bool:
        return self.dry_run or self.os_type in ("windows", "darwin", "linux")
