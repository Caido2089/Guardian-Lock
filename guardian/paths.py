"""Пути проекта и обход проблем OpenCV с не-ASCII путями (Windows).

OpenCV на Windows не умеет открывать файлы, если в пути есть кириллица:
CascadeClassifier молча загружается пустым, cv2.imwrite возвращает False.
Поэтому:
  * каскады/модели копируются в ASCII-путь внутри %TEMP% (ascii_path);
  * картинки читаются/пишутся через imdecode/imencode + обычные file-объекты.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Корень проекта: .../GuardianLock
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
from .storage import LOGS as LOG_DIR
LEGACY_DIR = PROJECT_ROOT / "_legacy"


def resolve(value: str | Path) -> Path:
    """Путь из конфига -> абсолютный (относительные считаются от корня проекта)."""
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


_mirror_cache: dict[Path, str] = {}


def ascii_path(path: str | Path) -> str:
    """Возвращает путь, который OpenCV сможет открыть (при необходимости — копию в %TEMP%)."""
    src = Path(path).resolve()
    if str(src).isascii():
        return str(src)

    cached = _mirror_cache.get(src)
    if cached and Path(cached).exists():
        return cached

    try:
        stat = src.stat()
    except OSError:
        return str(src)

    suffix = src.suffix if src.suffix.isascii() else ".bin"
    key = hashlib.sha1(f"{src}|{stat.st_mtime_ns}|{stat.st_size}".encode()).hexdigest()[:16]
    mirror_dir = ensure_dir(Path(tempfile.gettempdir()) / "guardianlock_ascii")
    dst = mirror_dir / f"{key}{suffix}"

    try:
        if not dst.exists() or dst.stat().st_size != stat.st_size:
            shutil.copyfile(src, dst)
    except OSError:
        return str(src)

    _mirror_cache[src] = str(dst)
    return str(dst)


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """cv2.imread, работающий с юникодными путями."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite(path: str | Path, image: np.ndarray) -> bool:
    """cv2.imwrite, работающий с юникодными путями."""
    path = Path(path)
    ensure_dir(path.parent)
    ext = path.suffix if path.suffix.isascii() and path.suffix else ".jpg"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    try:
        path.write_bytes(buf.tobytes())
    except OSError:
        return False
    return True
