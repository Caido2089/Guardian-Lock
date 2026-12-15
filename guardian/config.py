"""Единый конфиг GuardianLock: плоская схема, атомарная запись, миграция старых файлов."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from .paths import PROJECT_ROOT, ensure_dir
from .storage import DATA as DATA_DIR, migrate

SCHEMA_VERSION = 2
CONFIG_FILE = "settings.json"
_override_path: Path | None = None

DEFAULTS: dict[str, Any] = {
    "schema": SCHEMA_VERSION,
    # --- камера ---
    "camera_source": 0,          # 0 = первая камера, либо путь к видеофайлу
    "camera_width": 640,
    "camera_height": 480,
    "camera_fps": 30,
    # --- детекция ---
    "detect_max_width": 480,     # кадр ужимается до этой ширины перед детекцией
    "min_face_size": 60,         # минимальная сторона лица, px (в координатах кадра)
    # распознавать/записывать имеет смысл только достаточно крупное лицо:
    # Haar на 480 px выдаёт ложные «лица» 60–80 px в углах кадра (особенно в темноте),
    # и дескриптор из такого кропа — мусор. Замер: реальное лицо за столом 150–300 px.
    "recognition_min_face_size": 90,
    "register_min_face_size": 100,
    # 1.05/3 — проверено на веб-камере: 99% кадров, ~15 мс. 1.1/5 не находил лицо
    # вообще, а 1.1/3 — только в 70% (каскад Haar очень чувствителен к этим двум числам)
    "haar_scale_factor": 1.05,
    "haar_min_neighbors": 3,
    "detect_rotations_enabled": False,   # поиск лица в поворотах/профиле (дороже, для слабых ПК выключено)
    # YuNet (ONNX) — основной детектор; Haar остаётся резервом, если модели нет
    "detector_backend": "auto",          # auto | yunet | haar
    "yunet_score_threshold": 0.7,        # уверенность YuNet; ниже — больше ложных срабатываний
    # --- распознавание ---
    # косинус SFace: своё лицо даёт 0.74…1.00, чужое — заметно ниже.
    # 0.45 — мягкий порог (владельца не потеряем), 0.60 — строгий
    "recognition_threshold": 0.45,
    "required_hits": 2,          # сколько успешных сканов подряд нужно для "свой"
    "scan_interval": 0.8,        # секунд между сканами (детекция+распознавание ~0.1 c)
    # --- liveness (анти-фото) ---
    "liveness_enabled": True,
    "liveness_replay_protection": False,
    "liveness_strictness": "medium",   # low | medium | high
    # доля пикселей лица, меняющихся между кадрами: живой в движении 0.12…0.18, фото 0.000
    "liveness_motion_threshold": 0.02,
    # Подтверждение движения ограничено по времени.
    "liveness_valid_seconds": 15,
    "liveness_texture_enabled": True,
    # энтропия LBP: у живого лица 4.1…6.1, у ровного листа — ниже 2
    "liveness_texture_threshold": 3.5,
    # --- реакция ---
    "lock_after_seconds": 60,    # отсутствие владельца -> блокировка
    "unknown_grace_seconds": 5,  # чужое лицо: сколько ждать, потом блокировка
    "lock_on_unknown": False,    # блокировать ли сразу при чужом лице
    "capture_on_unknown": True,
    "captures_to_keep": 20,
    # --- интерфейс ---
    "show_preview": True,
    "window_scale": 1.0,
    "log_to_file": True,
    # --- безопасность ---
    "password_hash": "",         # pbkdf2_sha256$...; пусто = меню без пароля
    "setup_complete": False,     # True после первой записи владельца: база удалена -> блокировка
}

_INT_RANGES = {
    "camera_width": (160, 4096),
    "camera_height": (120, 4096),
    "camera_fps": (1, 120),
    "detect_max_width": (240, 1920),
    "min_face_size": (30, 400),
    "recognition_min_face_size": (40, 600),
    "register_min_face_size": (40, 600),
    "haar_min_neighbors": (2, 15),
    "required_hits": (1, 20),
    "lock_after_seconds": (10, 3600),
    "unknown_grace_seconds": (0, 120),
    "captures_to_keep": (0, 500),
}
_FLOAT_RANGES = {
    "haar_scale_factor": (1.01, 2.0),
    "yunet_score_threshold": (0.3, 0.99),
    "recognition_threshold": (0.20, 0.95),
    "scan_interval": (0.2, 30.0),
    "liveness_motion_threshold": (0.005, 0.5),
    "liveness_valid_seconds": (2.0, 600.0),
    "liveness_texture_threshold": (1.0, 8.0),
    "window_scale": (0.4, 3.0),
}


def config_path(base_dir: Path | None = None) -> Path:
    if _override_path is not None:
        return _override_path
    return Path(base_dir or DATA_DIR) / CONFIG_FILE


def use_file(path: str | Path | None) -> None:
    """Явно указать файл конфига (--config)."""
    global _override_path
    _override_path = Path(path).expanduser().resolve() if path else None


def numeric_range(key: str) -> tuple[float, float]:
    return _INT_RANGES[key] if key in _INT_RANGES else _FLOAT_RANGES[key]


def parse_number(key: str, raw: str) -> int | float:
    value = float(raw.strip().replace(",", "."))
    lo, hi = numeric_range(key)
    if not lo <= value <= hi or (key in _INT_RANGES and not value.is_integer()):
        raise ValueError(key)
    return int(value) if key in _INT_RANGES else value


def _coerce(key: str, value: Any) -> Any:
    try:
        if key in _INT_RANGES:
            lo, hi = _INT_RANGES[key]
            return int(min(max(int(value), lo), hi))
        if key in _FLOAT_RANGES:
            lo, hi = _FLOAT_RANGES[key]
            number = float(value)
            return min(max(number, lo), hi) if math.isfinite(number) else DEFAULTS[key]
        if key in ("liveness_enabled", "liveness_replay_protection", "liveness_texture_enabled", "show_preview",
                   "log_to_file", "lock_on_unknown", "capture_on_unknown",
                   "detect_rotations_enabled", "setup_complete"):
            return bool(value)
        if key == "liveness_strictness":
            return value if value in ("low", "medium", "high") else "medium"
        if key == "detector_backend":
            return value if value in ("auto", "yunet", "haar") else "auto"
        if key == "camera_source":
            return value if isinstance(value, str) and not value.isdigit() else int(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULTS[key]
    return value


def _from_legacy(raw: dict[str, Any]) -> dict[str, Any]:
    """Старые security_config.json / CONFIG из main.py -> новая схема."""
    out: dict[str, Any] = {}
    dp = raw.get("detection_parameters") or {}

    if "video_source" in raw:
        out["camera_source"] = raw["video_source"]
    elif isinstance(raw.get("video_sources"), list) and raw["video_sources"]:
        out["camera_source"] = raw["video_sources"][0]

    mapping = {
        "auto_lock_delay": "lock_after_seconds",
        "scan_interval": "scan_interval",
        "show_preview": "show_preview",
        "min_face_dimension": "min_face_size",
    }
    for old, new in mapping.items():
        if old in raw:
            out[new] = raw[old]

    if "face_recognition_threshold" in raw:
        out["recognition_threshold"] = raw["face_recognition_threshold"]
    if "recognition_threshold" in raw:
        out["recognition_threshold"] = raw["recognition_threshold"]
    if "recognition_threshold" in dp:
        out["recognition_threshold"] = dp["recognition_threshold"]
    if "scaleFactor" in dp:
        out["haar_scale_factor"] = dp["scaleFactor"]
    if "minNeighbors" in dp:
        out["haar_min_neighbors"] = dp["minNeighbors"]
    if "minSize" in dp:
        out["min_face_size"] = dp["minSize"]
    if "liveness_enabled" in dp or "enable_liveness_check" in raw:
        out["liveness_enabled"] = dp.get("liveness_enabled", raw.get("enable_liveness_check", True))
    if "liveness_strictness" in dp:
        out["liveness_strictness"] = dp["liveness_strictness"]
    return out


def normalize(raw: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    if raw:
        for key, value in raw.items():
            if key in DEFAULTS:
                cfg[key] = value
    for key in DEFAULTS:
        cfg[key] = _coerce(key, cfg[key])
    cfg["schema"] = SCHEMA_VERSION
    return cfg


def load(base_dir: Path | None = None) -> dict[str, Any]:
    if base_dir is None and _override_path is None:
        migrate(PROJECT_ROOT / "data")
    path = config_path(base_dir)
    raw: dict[str, Any] = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
    elif _override_path is None:
        for legacy in (Path(base_dir or DATA_DIR).parent / "security_config.json",
                       Path(base_dir or DATA_DIR).parent / ".venv" / "Lib" / "security_config.json"):
            if legacy.exists():
                try:
                    raw = _from_legacy(json.loads(legacy.read_text(encoding="utf-8")))
                    break
                except (OSError, ValueError):
                    raw = {}

    cfg = normalize(raw)
    if not path.exists():
        save(cfg, base_dir)
    return cfg


def save(cfg: dict[str, Any], base_dir: Path | None = None) -> Path:
    path = config_path(base_dir)
    ensure_dir(path.parent)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(normalize(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


DEFAULT_PASSWORD_NOTE = "пусто = меню без пароля"


def hash_password(password: str) -> str:
    import base64
    import hashlib
    import secrets

    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return "pbkdf2_sha256${}${}${}".format(
        120_000,
        base64.b64encode(salt).decode("ascii"),
        base64.b64encode(digest).decode("ascii"),
    )


def verify_password(password: str, stored: str) -> bool:
    import base64
    import hashlib
    import hmac

    if not stored:
        return True
    try:
        algo, iterations, salt_b64, digest_b64 = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iterations))
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def has_password(cfg: dict[str, Any]) -> bool:
    return bool(cfg.get("password_hash"))


def backup_copy(src: Path, dst_dir: Path) -> Path | None:
    if not src.exists():
        return None
    ensure_dir(dst_dir)
    dst = Path(dst_dir) / f"{src.stem}_{datetime.now():%Y%m%d_%H%M%S}{src.suffix}"
    try:
        dst.write_bytes(src.read_bytes())
        return dst
    except OSError:
        return None
