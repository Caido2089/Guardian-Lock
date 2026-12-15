"""Логика статусов: потеря подтверждения владельца, блокировка по чужому лицу, миграция конфига."""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging

import cv2
import numpy as np

from guardian import config as cfgmod
from guardian import face as facemod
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

    # --- миграция старого конфига ---
    legacy = {
        "video_source": 2,
        "auto_lock_delay": 45,
        "face_recognition_threshold": 0.58,
        "min_face_dimension": 70,
        "detection_parameters": {"scaleFactor": 1.08, "minNeighbors": 6, "liveness_enabled": False},
    }
    cfg = cfgmod.normalize(cfgmod._from_legacy(legacy))
    check("миграция: камера", cfg["camera_source"] == 2, str(cfg["camera_source"]))
    check("миграция: таймер", cfg["lock_after_seconds"] == 45)
    check("миграция: порог", abs(cfg["recognition_threshold"] - 0.58) < 1e-9)
    check("миграция: haar", abs(cfg["haar_scale_factor"] - 1.08) < 1e-9 and cfg["haar_min_neighbors"] == 6)
    check("миграция: liveness", cfg["liveness_enabled"] is False)

    # --- поведение статусов (главный цикл работает в отдельном потоке, как в бою) ---
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        config = cfgmod.normalize({
            "camera_source": "demo",
            "show_preview": False,
            "scan_interval": 0.15,
            "liveness_enabled": False,
            "required_hits": 2,
            "recognition_threshold": 0.40,
            "lock_after_seconds": 3600,
            "unknown_grace_seconds": 0,
            "lock_on_unknown": True,
            "log_to_file": False,
        })
        cfgmod.save(config, base)
        app = GuardianApp(config, dry_run=True, demo=True, base_dir=base)
        app.db.path = base / "data" / "faces.npz"

        runner = threading.Thread(target=app.run, kwargs={"with_menu": False}, daemon=True)
        runner.start()
        time.sleep(0.7)

        check("владелец зарегистрирован", app.collect_samples(6, replace=True), f"{app.db.count} образцов")

        deadline = time.time() + 8
        while time.time() < deadline and not app.owner_visible:
            time.sleep(0.1)
        check("владелец подтверждён", app.owner_visible)
        track = next((t for t in app.tracker if t.verified), None)
        check("трек помечен verified", track is not None)

        # база «забыла» владельца -> сходство падает, подтверждение должно слететь
        app.db.clear()
        deadline = time.time() + 8
        while time.time() < deadline and app.owner_visible:
            time.sleep(0.1)
        check("подтверждение слетело без базы", not app.owner_visible)

        app._running.clear()      # останавливаем цикл, дальше сканируем вручную
        runner.join(timeout=5)

        # чужое лицо при grace=0 и lock_on_unknown -> блокировка.
        # «Чужой» = вектор, далёкий от лица владельца (демо-лицо похоже на себя
        # слишком сильно, чтобы служить прокси чужого — база теперь SFace-косинус)
        dim = facemod.descriptor_dim()
        far = np.zeros(dim, np.float32)
        far[0] = 1.0
        app.db.add(far, source="test", aligned=app.detector.backend == "YuNet")
        app.camera.open()
        app.tracker.clear()
        app.owner_visible = False
        app.absence_since = None
        app.unknown_since = None
        before = app.stats["locks"]
        for _ in range(16):
            if app.stats["locks"] > before:
                break
            app.scan(app.camera.read()[1])
            time.sleep(0.2)
        check("блокировка по чужому лицу",
              app.stats["locks"] > before and "чужое лицо дольше" in app.stats["last_event"],
              app.stats["last_event"])

        # очистка базы при setup_complete=True: защита не отключается, ПК блокируется
        app.db.clear()
        app.cfg["setup_complete"] = True
        app.owner_visible = False
        app.absence_since = None
        before = app.stats["locks"]
        app._check_absence(time.time(), app.camera.read()[1])
        check("удаление базы после записи -> блокировка", app.stats["locks"] > before,
              app.stats["last_event"])

        # первый запуск (setup_complete=False) -> не блокируем
        app.cfg["setup_complete"] = False
        app.db.clear()
        app.owner_visible = False
        app.absence_since = None
        before = app.stats["locks"]
        app._check_absence(time.time(), app.camera.read()[1])
        check("первый запуск без базы -> без блокировки", app.stats["locks"] == before)

    # --- liveness не должна наказывать владельца за нехватку данных ---
    from guardian.detector import Face
    from guardian.liveness import LivenessDetector

    lv_cfg = cfgmod.normalize({"liveness_enabled": True, "liveness_strictness": "medium",
                               "liveness_texture_enabled": False})
    lv = LivenessDetector(lv_cfg)
    face = Face(10, 10, 80, 80)
    frame = np.full((200, 200, 3), 120, np.uint8)
    verdict, signals = lv.verdict(999, face, frame)
    check("нет истории liveness -> «мало данных», не «фото»", verdict is None and signals.get("insufficient"),
          f"verdict={verdict}")

    lv.reset()
    live, _ = lv.verdict(998, face, frame)
    check("повторный вызов тоже «мало данных»", live is None)

    lv_off = LivenessDetector(cfgmod.normalize({"liveness_enabled": False}))
    check("liveness выключена -> всегда живой", lv_off.verdict(1, face, frame)[0] is True)

    # --- метрика движения: одно движение «действует» некоторое время ---
    lv2 = LivenessDetector(cfgmod.normalize({
        "liveness_enabled": True, "liveness_strictness": "medium",
        "liveness_texture_enabled": False, "liveness_motion_threshold": 0.02,
        "liveness_valid_seconds": 2,
    }))
    portrait = np.full((200, 200, 3), 120, np.uint8)
    # текстурное «лицо», чтобы не сработала отсечка «плоская поверхность»
    rng = np.random.default_rng(5)
    portrait = np.clip(portrait.astype(np.int16) + rng.integers(-25, 26, portrait.shape),
                       0, 255).astype(np.uint8)
    cv2.ellipse(portrait, (100, 100), (60, 80), 0, 0, 360, (170, 150, 140), -1)
    face_big = Face(20, 20, 160, 160)

    # 1) с самого начала неподвижно -> свидетельства жизни нет
    for _ in range(20):
        lv2.sample(1, face_big, portrait)
        time.sleep(0.07)
    verdict, signals = lv2.verdict(1, face_big, portrait)
    check("неподвижно с начала -> свидетельства нет", verdict is None, f"{verdict} {signals}")

    # 2) подвигались, потом замерли -> владелец остаётся живым
    lv2.reset()
    moved = portrait.copy()
    moved[60:140, 60:140] = 60
    lv2.sample(2, face_big, portrait)
    time.sleep(0.07)
    lv2.sample(2, face_big, moved)
    time.sleep(0.07)
    for _ in range(10):
        lv2.sample(2, face_big, moved)
        time.sleep(0.07)
    verdict, signals = lv2.verdict(2, face_big, moved)
    check("было движение -> живой (даже если замер)", verdict is True, f"{verdict} {signals}")

    # 3) свидетельство истекает, если движения нет дольше valid_seconds
    time.sleep(2.1)
    for _ in range(5):
        lv2.sample(2, face_big, moved)
        time.sleep(0.07)
    verdict, signals = lv2.verdict(2, face_big, moved)
    check("свидетельство истекло -> не живой", verdict is None and signals.get("liveness_expired") is not None,
          f"{verdict} {signals}")

    lv_off = LivenessDetector(cfgmod.normalize({"liveness_enabled": False}))
    check("liveness выключена -> всегда живой", lv_off.verdict(1, face_big, portrait)[0] is True)

    # --- ранняя остановка записи владельца ---
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        cfg3 = cfgmod.normalize({
            "camera_source": "demo", "show_preview": False, "scan_interval": 0.15,
            "liveness_enabled": False, "required_hits": 1, "lock_after_seconds": 3600,
            "log_to_file": False,
        })
        cfgmod.save(cfg3, base)
        app3 = GuardianApp(cfg3, dry_run=True, demo=True, base_dir=base)
        app3.db.path = base / "data" / "faces.npz"
        runner3 = threading.Thread(target=app3.run, kwargs={"with_menu": False}, daemon=True)
        runner3.start()
        time.sleep(0.6)

        app3.request_mode("register")
        deadline = time.time() + 6
        while time.time() < deadline and len(app3._collect_vectors) < 3:
            time.sleep(0.05)
        check("образцы набираются при записи", len(app3._collect_vectors) >= 3,
              f"{len(app3._collect_vectors)} шт.")

        ok, message = app3.finish_registration_early()
        check("досрочное завершение сработало", ok and app3._mode == "monitor", message)
        check("база сохранена после досрочного завершения", app3.db.count >= 3,
              f"{app3.db.count} образцов")

        # отмена записи не должна менять базу
        before = app3.db.count
        app3.request_mode("register")
        time.sleep(0.5)
        app3.cancel_registration()
        check("отмена записи не трогает базу", app3._mode == "monitor" and app3.db.count == before,
              f"{app3.db.count} было {before}")

        # слишком мало образцов -> отказ, база не тронута
        app3.request_mode("register")
        app3._collect_vectors = []
        ok, message = app3.finish_registration_early()
        check("досрочное завершение без образцов отклонено", not ok and app3.db.count == before, message)
        app3.cancel_registration()

        app3._running.clear()
        runner3.join(timeout=5)

    print(f"\nИтог: {'все проверки пройдены' if failures == 0 else str(failures) + ' ошибок'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
