"""Главный цикл мониторинга: детекция -> трекинг -> распознавание -> liveness -> блокировка."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import console_menu, ui
from . import config as cfgmod
from . import face as facemod
from .camera import create_camera
from .detector import FaceDetector
from .face import FaceDatabase
from .liveness import LivenessDetector
from .locker import SystemLocker
from .logging_setup import get
from .paths import LOG_DIR
from .replay import ReplayCheck
from .tracker import Track, Tracker


class GuardianApp:
    CAMERA_LOSS_TIMEOUT = 5.0
    SESSION_POLL_INTERVAL = 0.5
    LOCK_RETRY_INTERVAL = 3.0
    CAMERA_SETTINGS = ("camera_source", "camera_width", "camera_height", "camera_fps")

    def __init__(self, cfg: dict, dry_run: bool = False, demo: bool = False,
                 base_dir: "Path | None" = None):
        self.cfg = cfg
        self.dry_run = dry_run
        self.base_dir = base_dir            # каталог настроек (для тестов — временный)
        if demo:
            cfg["camera_source"] = "demo"
        self.log = get()
        self.locker = SystemLocker(dry_run=dry_run)
        self.db = FaceDatabase(Path(base_dir) / "data" / "faces.npz" if base_dir
                               else cfgmod.config_path().parent / "faces.npz")
        self.detector = None
        self.liveness = None
        self.replay = ReplayCheck(self._replay_enabled())
        self.tracker = Tracker()
        self.camera = None
        self.camera_name = "-"
        self._build()

        self.stats = {
            "scans": 0, "frames": 0, "owner_visible": False, "unknown_count": 0,
            "locks": 0, "last_event": "запуск",
        }
        self.absence_since: float | None = None
        self.unknown_since: float | None = None
        self.owner_visible = False

        self._mode_lock = threading.Lock()
        self._mode = "monitor"           # monitor | register | collect
        self._collect_target = 0
        self._collect_replace = False
        self._collect_vectors: list[np.ndarray] = []
        self._collect_done = threading.Event()
        self._collect_done.set()         # событие сразу «готово»: ждать нечего, пока сбора нет
        self._last_collected = 0
        self._collect_last = 0.0
        self._collect_note = ""
        self._collect_cancelled = False
        self._last_capture = 0.0
        self._running = threading.Event()
        self._running.set()
        self._menu_thread: threading.Thread | None = None
        self._last_scan = 0.0
        self._last_seq = -1
        self._last_frame_at = time.monotonic()
        self.camera_unavailable = False
        self.session_locked = False
        self._next_session_poll = 0.0
        self._lock_requested: tuple[str, float] | None = None
        self._retry_lock_at = 0.0
        self._database_recovery_until = 0.0
        self._last_owner_seen = 0.0
        self._fps = ui.FpsMeter()
        self._labels: dict[int, tuple[str, float]] = {}
        self._note = ""
        self.too_dark = False
        self.last_liveness: bool | None = None
        self.presentation_mode = False   # режим презентации: блокировка приостановлена

    # ------------------------------------------------------------ настройка
    def _build(self) -> None:
        self.detector = FaceDetector(self.cfg)
        self.liveness = LivenessDetector(self.cfg)
        if self.camera is not None:
            self.camera.close()
        self.camera = create_camera(self.cfg)
        self.camera_name = str(self.cfg.get("camera_source", 0))
        self._camera_settings = tuple(self.cfg[key] for key in self.CAMERA_SETTINGS)

    def apply_config(self, cfg: dict) -> None:
        camera_changed = tuple(cfg[key] for key in self.CAMERA_SETTINGS) != self._camera_settings
        self.cfg = cfg
        if camera_changed:
            self._build()
            self.camera.open()
            self._last_seq = -1
            self._last_frame_at = time.monotonic()
            self.camera_unavailable = False
        else:
            self.detector = FaceDetector(cfg)
            self.liveness = LivenessDetector(cfg)
        self.replay.enabled = self._replay_enabled()
        self._reset_presence()
        self._check_database_backend()
        self.log.info("Настройки применены")

    # ------------------------------------------------------------ запуск
    def prepare(self) -> None:
        """Запустить захват, не задерживая наблюдение на ожидании первого кадра."""
        dim = facemod.descriptor_dim()
        self.log.info("Камера: %s  |  база: %d образцов  |  распознавание: %s (%d чисел)",
                      self.camera_name, self.db.count, facemod.backend_name(), dim)
        self._check_database_backend()
        if self.db.initialized and not self.cfg.get("setup_complete"):
            # обновление с версии без этого флага: владелец уже записан
            self.cfg["setup_complete"] = True
            cfgmod.save(self.cfg, self.base_dir)
        if not self.db.initialized:
            if self.cfg.get("setup_complete"):
                # база была и пропала: база лиц удалена/повреждена -> это уже не «первый запуск»
                self.log.error("База лиц отсутствует, хотя владелец был записан — защита включена.")
                self._note = "База лиц удалена: восстановите из logs/backup"
            else:
                self.log.warning("База пуста — защита не включена, пока владелец не зарегистрирован.")
                self.log.warning("Нажмите «Записать владельца» и смотрите в камеру.")
                self._note = "Нет базы: запишите владельца"
        self._last_frame_at = time.monotonic()
        self.camera.open()

    def _replay_enabled(self) -> bool:
        return bool(self.cfg.get("liveness_enabled", True)
                    and self.cfg.get("liveness_replay_protection", False))

    @property
    def replay_notice(self) -> str:
        if self.replay.enabled and self.detector.backend != "YuNet":
            return "Для проверки против видео нужен детектор YuNet"
        return self.replay.prompt

    def step(self) -> np.ndarray | None:
        """Один шаг цикла (для GUI и для CLI). Возвращает кадр для показа или None."""
        now = time.monotonic()
        self._poll_session(now)
        if self.session_locked or self.lock_pending:
            return None

        # тот же кадр второй раз обрабатывать незачем: детекция стоит ~40 мс,
        # а цикл без этой проверки крутился 160 раз в секунду на одном кадре
        seq = getattr(self.camera, "sequence", None)
        if seq is not None:
            if seq == self._last_seq:
                self._check_camera_loss(now)
                return None
            self._last_seq = seq
        ok, frame = self.camera.read()
        if not ok or frame is None:
            self._check_camera_loss(now)
            return None
        self._last_frame_at = now
        if self.camera_unavailable:
            self.camera_unavailable = False
            self.log.info("Сигнал камеры восстановлен")
        self.stats["frames"] += 1
        self._fps.tick()
        self._maybe_scan(frame)
        return frame

    @property
    def lock_pending(self) -> bool:
        return self._lock_requested is not None

    def _poll_session(self, now: float) -> None:
        if now < self._next_session_poll:
            return
        self._next_session_poll = now + self.SESSION_POLL_INTERVAL
        locked = self.locker.session_is_locked()
        if locked is True:
            if not self.session_locked:
                self._reset_presence()
            self.session_locked = True
            if self._lock_requested is not None:
                reason, _ = self._lock_requested
                self._lock_requested = None
                self._record_lock(reason)
        elif locked is False and self.session_locked:
            self.session_locked = False
            self._last_seq = getattr(self.camera, "sequence", -1)
            self._last_frame_at = now
            self._reset_presence()
            self.camera_unavailable = False
            self._retry_lock_at = 0.0
            self._database_recovery_until = now + float(self.cfg["lock_after_seconds"])
            self.log.info("Сеанс Windows разблокирован — наблюдение возобновлено")
        if self._lock_requested is not None:
            _, deadline = self._lock_requested
            if now >= deadline:
                self._lock_requested = None
                self.log.error("Windows не подтвердила блокировку — наблюдение продолжается")

    def _reset_presence(self) -> None:
        self.owner_visible = False
        self.stats["owner_visible"] = False
        self.absence_since = None
        self.unknown_since = None
        self.last_liveness = None
        self.too_dark = False
        self._last_scan = 0.0
        self.tracker.clear()
        self.liveness.reset()
        self.replay.reset()
        self.detector.reset()
        self._labels.clear()

    def camera_lock_time_left(self, now: float) -> float | None:
        if (self.presentation_mode or self._mode != "monitor"
                or not (self.cfg.get("setup_complete") or self.db.initialized)):
            return None
        return max(0.0, self.CAMERA_LOSS_TIMEOUT - (now - self._last_frame_at))

    def _check_camera_loss(self, now: float) -> None:
        if now - self._last_frame_at >= 1.0 and not self.camera_unavailable:
            self.camera_unavailable = True
            self._reset_presence()
            self.log.warning("Нет новых кадров камеры: %s", self.camera.error or "нет сигнала")
        if self.camera_lock_time_left(now) == 0.0:
            self._lock("нет новых кадров камеры", None)

    def _check_database_backend(self) -> None:
        """База могла быть записана другим дескриптором (LBP+HOG ↔ SFace, кроп ↔ выравнивание)."""
        if not self.db.initialized:
            return
        current = facemod.descriptor_dim()
        if self.db.dim != current:
            self._note = "База записана другим способом распознавания — запишите владельца заново"
            self.log.error("База лиц несовместима: %s чисел, нужно %d. Запишите владельца заново.",
                           self.db.dim, current)
        elif not self.db.compatible(self.detector.backend):
            expected = facemod.expected_tag(self.detector.backend)
            self._note = "База записана другим способом — запишите владельца заново"
            self.log.error("База лиц записана другим способом (%s, сейчас %s). "
                           "Запишите владельца заново.",
                           self.db.tag or "неизвестно", expected)

    def run(self, with_menu: bool = True) -> int:
        self.prepare()

        self.log.info("Подсказки: R — регистрация, S — скриншот, T — таймер, P — презентация, M — меню, Q — выход")
        if with_menu:
            self._start_menu_thread()

        show = bool(self.cfg.get("show_preview", True))
        window = "Guardian Lock"
        self._window_ready = False
        if show:
            show = self._open_window(window)

        code = 0
        try:
            while self._running.is_set():
                # превью можно включить/выключить из меню на ходу
                if not show and bool(self.cfg.get("show_preview", True)):
                    show = self._open_window(window)
                elif show and not bool(self.cfg.get("show_preview", True)):
                    self._close_window()
                    show = False
                if show:
                    result = self._handle_keys(cv2.waitKey(1) & 0xFF)
                    if result is not None:
                        code = result
                        break
                frame = self.step()
                if frame is None:
                    time.sleep(0.05)
                    continue
                if show:
                    try:
                        cv2.imshow(window, self._render(frame))
                    except cv2.error as exc:
                        self.log.error("Окно превью упало (%s) — работаю без окна", exc)
                        self.cfg["show_preview"] = False
                        show = False
                time.sleep(0.004)  # вежливо уступаем CPU на слабых машинах
        except KeyboardInterrupt:
            self.log.warning("Прервано пользователем")
        finally:
            self.shutdown(show)
        return int(code or 0)

    def _handle_keys(self, key: int):
        if key in (ord("q"), ord("Q"), 27):
            if self._confirm_exit():
                self._running.clear()
                return 0
        elif key in (ord("r"), ord("R")):
            self.request_mode("register")
        elif key in (ord("s"), ord("S")):
            path = ui.save_capture(self._last_frame_copy(), LOG_DIR / "captures", self.cfg["captures_to_keep"])
            self.log.info("Скриншот: %s", path or "не сохранён")
        elif key in (ord("t"), ord("T")):
            self.log.info("Таймер блокировки: %s c (меняется в меню: пункт 6)", self.cfg["lock_after_seconds"])
        elif key in (ord("p"), ord("P"), ord("з"), ord("З")):
            if self.presentation_mode:
                self.set_presentation_mode(False)
            elif self._console_password("включение режима презентации"):
                self.set_presentation_mode(True)
            else:
                self.log.warning("Неверный пароль — режим презентации не включён")
        elif key in (ord("m"), ord("M")):
            self._open_menu()
        return None

# ------------------------------------------------------------ окно превью
    def _open_window(self, window: str) -> bool:
        if self._window_ready:
            return True
        try:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(window, int(self.cfg["camera_width"] * self.cfg["window_scale"]),
                             int(self.cfg["camera_height"] * self.cfg["window_scale"]))
            self._window_ready = True
            return True
        except cv2.error:
            self.log.warning("Окно превью недоступно (headless-сборка OpenCV) — работаю без него")
            self.cfg["show_preview"] = False
            return False

    def _close_window(self) -> None:
        if not self._window_ready:
            return
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        self._window_ready = False
        self.log.info("Окно превью закрыто")

    def _last_frame_copy(self) -> np.ndarray | None:
        ok, frame = self.camera.read()
        return frame.copy() if ok and frame is not None else None

    def _confirm_exit(self) -> bool:
        return self._console_password("выход")

    def _console_password(self, action: str) -> bool:
        """Проверка пароля из консоли (без пароля — пропускаем)."""
        if not cfgmod.has_password(self.cfg):
            return True
        try:
            import getpass
            return cfgmod.verify_password(getpass.getpass(f"  Пароль для '{action}': "), self.cfg["password_hash"])
        except (EOFError, KeyboardInterrupt):
            print()
            return False

    def set_presentation_mode(self, enabled: bool) -> None:
        """Включить/выключить режим презентации (приостанавливает блокировку)."""
        self.presentation_mode = bool(enabled)
        self.absence_since = None
        self.unknown_since = None
        self._last_frame_at = time.monotonic()
        self.replay.reset()
        if enabled:
            self.stats["last_event"] = "режим презентации включён"
            self.log.warning("РЕЖИМ ПРЕЗЕНТАЦИИ: блокировка приостановлена, пока не выключите")
        else:
            self.stats["last_event"] = "режим презентации выключен"
            self.log.info("Режим презентации выключен — защита возобновлена")

    # ------------------------------------------------------------ меню в фоне
    def _start_menu_thread(self) -> None:
        if not sys.stdin or not sys.stdin.isatty():
            self.log.info("Меню недоступно (нет терминала). Управление: R/S/M/Q, настройки — в settings.json")
            return
        self._menu_thread = threading.Thread(target=self._menu_loop, name="menu", daemon=True)
        self._menu_thread.start()

    def _menu_loop(self) -> None:
        time.sleep(0.5)
        try:
            line = input()
        except (EOFError, KeyboardInterrupt):
            return
        if line.strip().lower() in ("", "m", "ь"):
            console_menu.Menu(self, self.cfg).show()

    def _open_menu(self) -> None:
        """Из GUI-потока меню не вызываем — только подсказываем про терминал."""
        self.log.info("Меню работает в терминале: наберите M и Enter (или загляните в консоль)")

    # ------------------------------------------------------------ сканирование
    def _maybe_scan(self, frame: np.ndarray) -> None:
        now = time.time()
        mode = self._mode
        # живость надо сэмплировать на КАЖДОМ кадре: она набирает историю по времени
        if mode == "monitor":
            self._sample_liveness(frame)
        # при записи владельца нужен частый темп, иначе 15 образцов собираются полминуты
        interval = float(self.cfg["scan_interval"]) if mode == "monitor" else 0.25
        if mode == "monitor" and self.replay.prompt:
            interval = min(interval, self.replay.SCAN_INTERVAL)
        if now - self._last_scan < interval:
            return
        self._last_scan = now
        if self._mode != "monitor":
            with self._mode_lock:
                if self._mode != "monitor":
                    self._collect_from(frame)
            return
        self.scan(frame)

    def _sample_liveness(self, frame: np.ndarray) -> None:
        """Дешёвое сэмплирование живости по текущим трекам (каждый кадр)."""
        if not self.cfg.get("liveness_enabled", True):
            return
        for track in self.tracker:
            if track.misses:
                continue
            self.liveness.sample(track.id, track.face, frame)

    def scan(self, frame: np.ndarray) -> None:
        self.stats["scans"] += 1
        frame_ok, frame_why = facemod.frame_quality(frame)
        self.too_dark = frame_why == "темно"
        faces = self.detector.detect(frame) if frame_ok else []
        tracks, _ = self.tracker.update(faces)
        previous_instruction = (self.replay.prompt, self.replay.progress)
        if self.replay.track_id is not None and not any(t.id == self.replay.track_id for t in tracks):
            self.replay.reset()
        self._labels = {}
        owner_visible = False
        unknown_visible = False
        self.last_liveness = None
        now = time.time()
        required_hits = int(self.cfg["required_hits"])
        db_usable = self.db.compatible(self.detector.backend)

        for track in tracks:
            verdict, signals = self._evaluate(track, frame, db_usable)
            if track.id == self.replay.track_id and not signals.get("identity_confirmed"):
                self.replay.reset()
            score = float(signals.get("score", 0.0))

            if verdict is True:
                track.hits += 1
                track.misses = 0
                if track.hits >= required_hits:
                    track.verified = True
                track.unknown_since = None
            elif verdict is False:
                # любой промах сбрасывает подтверждение: иначе владелец «залипнет» навсегда
                track.hits = 0
                track.verified = False
                if track.unknown_since is None:
                    track.unknown_since = now
            else:
                track.hits = 0
                track.verified = False
                track.unknown_since = None

            if track.verified:
                label = "OWNER"
                owner_visible = True
                self._last_owner_seen = now
            elif verdict is False:
                label = "UNKNOWN"
                if now - track.unknown_since >= 1.0:
                    unknown_visible = True
            elif signals.get("checking"):
                label = "LIVE"
            elif score > 0:
                # лицо найдено и похоже на владельца, но живость ещё не подтверждена
                label = "CHECK"
            else:
                label = ""
            self._labels[id(track.face)] = (label, score)

        if self.replay.prompt and (self.replay.prompt, self.replay.progress) != previous_instruction:
            self.log.info("Проверка живости: %s (%s)", self.replay.prompt, self.replay.progress)
        if owner_visible and not self.owner_visible and self.replay.track_id is not None:
            self.log.info("Проверка живости пройдена")
        self.stats["owner_visible"] = owner_visible
        self.owner_visible = owner_visible
        if unknown_visible:
            if self.unknown_since is None:
                self.unknown_since = now
                self.log.warning("В кадре чужое лицо")
            self.stats["unknown_count"] += 1
            self._on_unknown(frame)
            self.stats["last_event"] = "чужое лицо"

        if owner_visible:
            self.absence_since = None
            self.unknown_since = None
        elif not unknown_visible:
            self.unknown_since = None
        if self._collect_note.startswith("Слишком темно") and self._mode == "monitor":
            # запись уже закончилась, а кадр всё ещё тёмный: не держим старую заметку
            self._collect_note = ""
        self._check_absence(now, frame)

        # подчищаем историю liveness для исчезнувших треков
        alive = {t.id for t in self.tracker}
        for track_id in [tid for tid in self.liveness._history if tid not in alive]:
            self.liveness.forget(track_id)

    def _evaluate(self, track: Track, frame: np.ndarray, db_usable: bool | None = None) -> tuple[bool | None, dict]:
        """True=владелец, False=чужой, None=не удалось оценить (мелко/пусто/нет базы)."""
        if db_usable is None:
            db_usable = self.db.compatible(self.detector.backend)
        if not db_usable:
            # fail-closed: без базы владельцем стать нельзя; подтверждение снимаем в scan()
            return None, {"no_db": True}
        if min(track.face.w, track.face.h) < int(self.cfg["recognition_min_face_size"]):
            # мелкое лицо: детектор изредка выдаёт ложные боксы 60–90 px, а
            # дескриптор такого кропа неотличим от случайного вектора
            return None, {"small": True}
        crop = track.face.crop(frame)
        if crop.size == 0:
            return None, {"empty": True}
        usable, why = facemod.crop_quality(crop)
        if not usable:
            # тёмный/плоский кадр: распознавать нельзя, но и «чужой» объявлять нечестно
            return None, {"dark": True, "why": why}
        descriptor = facemod.describe_face(frame, track.face)
        if descriptor is None:
            return None, {"empty": True}
        score, _ = self.db.match(descriptor)
        if score < float(self.cfg["recognition_threshold"]):
            return False, {"score": score}
        check_replay = self.replay.enabled and not self.presentation_mode
        if check_replay and (self.detector.backend != "YuNet" or not self.replay.observe(
                track.id, track.observation.landmarks, time.monotonic())):
            return None, {"score": score, "checking": True, "identity_confirmed": True}
        live, signals = self.liveness.verdict(track.id, track.face, frame)
        signals["score"] = round(score, 3)
        signals["identity_confirmed"] = True
        self.last_liveness = live
        if live is None:
            if signals.get("liveness_expired") is not None:
                if check_replay:
                    self.replay.reset()
                    signals["checking"] = True
                    return None, signals
                # движение было, но свидетельство жизни истекло: возможно, вместо
                # человека в кадре фото. Это уже повод не считать его владельцем.
                return False, signals
            # лицо узнано, но живость ещё собирается — не чужие и не владелец
            signals["checking"] = True
            return None, signals
        if not live:
            return False, signals
        return True, signals

    def _on_unknown(self, frame: np.ndarray) -> None:
        if not self.cfg.get("capture_on_unknown", True):
            return
        if self._last_capture and time.time() - self._last_capture < 20:
            return
        self._last_capture = time.time()
        path = ui.save_capture(frame, self._capture_dir(), self.cfg["captures_to_keep"], prefix="unknown")
        self.log.warning("Чужое лицо: %s", path.name if path else "скриншот не сохранён")

    def _capture_dir(self) -> Path:
        """В тестах (свой base_dir) скриншоты не должны попадать в боевой logs/captures."""
        if self.base_dir is not None:
            return Path(self.base_dir) / "captures"
        return LOG_DIR / "captures"

    def _check_absence(self, now: float, frame: np.ndarray) -> None:
        if self.presentation_mode:
            # во время презентации владелец может не смотреть в камеру — не запираем
            return
        if self.owner_visible:
            return
        if self._mode != "monitor":
            # идёт запись владельца — не запираем человека посреди регистрации
            return
        if not self.db.initialized:
            if not self.cfg.get("setup_complete"):
                # первый запуск: владелец ещё не записан — не запираем пользователя
                return
            if time.monotonic() >= self._database_recovery_until:
                self._lock("база лиц удалена, владелец не зарегистрирован", frame)
            return
        if not self.db.compatible(self.detector.backend):
            self._note = "База несовместима с текущим распознаванием — запишите владельца заново"
            if not self.cfg.get("setup_complete"):
                return
            if time.monotonic() >= self._database_recovery_until:
                self._lock("база лиц несовместима, владелец не зарегистрирован", frame)
            return
        if self.absence_since is None:
            self.absence_since = now
            self.log.info("Владелец не виден — начинаю отсчёт")
            return

        absent = now - self.absence_since
        limit = float(self.cfg["lock_after_seconds"])
        grace = float(self.cfg["unknown_grace_seconds"])
        if self.cfg["lock_on_unknown"] and self.unknown_since is not None and now - self.unknown_since >= grace:
            self._lock(f"чужое лицо дольше {grace:.0f} c", frame)
        elif absent >= limit:
            self._lock(f"отсутствие {absent:.0f} c", frame)

    def _lock(self, reason: str, frame: np.ndarray | None) -> None:
        now = time.monotonic()
        if self.session_locked or self.lock_pending or now < self._retry_lock_at:
            return
        if not self.locker.lock():
            self._retry_lock_at = now + self.LOCK_RETRY_INTERVAL
            self.log.error("Запрос блокировки отклонён (%s) — наблюдение продолжается", reason)
            return
        if self.locker.os_type == "windows" and not self.dry_run:
            # LockWorkStation только отправляет запрос. Результат придёт из состояния сеанса.
            self._lock_requested = (reason, now + self.LOCK_RETRY_INTERVAL)
            self._next_session_poll = now
        else:
            self._record_lock(reason)
        if frame is not None:
            try:
                ui.save_capture(frame, self._capture_dir(), self.cfg["captures_to_keep"], prefix="lock")
            except (OSError, cv2.error) as exc:
                self.log.warning("Кадр при блокировке не сохранён: %s", exc)
        if self.dry_run:
            self.absence_since = None
            self.unknown_since = None
            self._last_frame_at = now
        elif self.locker.os_type != "windows":
            self.shutdown(False)

    def _record_lock(self, reason: str) -> None:
        self.stats["last_event"] = f"блокировка: {reason}"
        self.stats["locks"] += 1
        self.log.warning("БЛОКИРОВКА: %s%s", reason, " (имитация)" if self.dry_run else "")

    # ------------------------------------------------------------ сбор образцов
    MIN_REGISTRATION = 3    # меньше — владельца не узнать, но и запереть человека нельзя

    def request_mode(self, mode: str) -> None:
        with self._mode_lock:
            self._mode = mode
            self.replay.reset()
            self._collect_cancelled = False
            if mode == "register":
                self._collect_target = 15
                self._collect_replace = True
                self._collect_vectors = []
                self._collect_done = threading.Event()
                self.liveness.reset()
                self.log.info("Регистрация владельца: смотрите в камеру и медленно "
                              "поворачивайте голову (нужно образцов: до %d, минимум %d)",
                              self._collect_target, self.MIN_REGISTRATION)
            elif mode == "collect":
                self.log.info("Сбор дополнительных образцов: %d", self._collect_target)

    def finish_registration_early(self) -> tuple[bool, str]:
        """Досрочно закончить запись владельца по кнопке.

        Возвращает (успех, сообщение). Если образцов слишком мало, ничего не
        сохраняем и объясняем, почему: иначе владельца потом не узнать.
        """
        with self._mode_lock:
            if self._mode not in ("register", "collect"):
                return False, "Запись владельца сейчас не идёт"
            collected = len(self._collect_vectors)
            minimum = self.MIN_REGISTRATION if self._mode == "register" else 1
            if collected < minimum:
                if self.too_dark:
                    return False, ("Слишком темно: включите свет и попробуйте снова. "
                                   f"Уже записано {collected} из {minimum}.")
                return False, (f"Записано всего {collected} образцов, нужно хотя бы {minimum}. "
                               "Смотрите в камеру прямо и держите лицо в кадре.")
            self._finish_collection()
        return True, f"Регистрация завершена: сохранено {self.db.count} образцов"

    def cancel_registration(self) -> None:
        """Отменить запись без сохранения (кнопка «Отмена»)."""
        with self._mode_lock:
            if self._mode not in ("register", "collect"):
                return
            self._collect_vectors = []
            self._collect_cancelled = True
            self._mode = "monitor"
            self._last_collected = 0
            self.tracker.clear()
            self.liveness.reset()
            self.absence_since = None
            self.log.warning("Запись владельца отменена — база не изменена")
            if self._collect_done:
                self._collect_done.set()

    def collect_samples(self, count: int, replace: bool = False) -> bool:
        """Блокирующий сбор N образцов (используется меню и тестами)."""
        with self._mode_lock:
            if self._mode == "monitor":
                self._mode = "collect"
            self.replay.reset()
            self._collect_target = count
            self._collect_replace = replace
            self._collect_vectors = []
            self._collect_cancelled = False
            self._collect_done = threading.Event()
            self.tracker.clear()
            self._last_scan = 0.0
        # сбор идёт в главном цикле; ждём его завершения или таймаута
        finished = self._collect_done.wait(timeout=max(10.0, count * 2.0))
        if not finished:
            with self._mode_lock:
                self._finish_collection()
        return self._last_collected > 0

    def _collect_from(self, frame: np.ndarray) -> None:
        """Добавить один образец владельца (вызывается под _mode_lock).

        Образец берётся только с достаточно крупного и чёткого лица, иначе
        в базу попадут мелкие/размытые кропы, и владельца потом не узнать.
        """
        faces = self.detector.detect(frame)
        tracks, _ = self.tracker.update(faces)
        self._labels = {id(t.face): ("REGISTER", 0.0) for t in tracks}
        usable, why = facemod.frame_quality(frame)
        if not usable:
            self.too_dark = why == "темно"
            self._collect_note = ("Слишком темно — включите свет" if why == "темно"
                                  else "Нет контраста — протрите камеру или включите свет")
            return
        self.too_dark = False
        if not tracks:
            self._collect_note = "Лицо не найдено — сядьте ближе к камере"
            return
        track = max(tracks, key=lambda t: t.face.w * t.face.h)
        # ложные боксы Haar мелькают на 1–2 кадра, поэтому требуем устойчивый трек
        if track.age < 0.3:
            self._collect_note = "Держите лицо в кадре"
            return
        # записываем только крупное лицо: иначе в базу попадёт ложный бокс Haar
        need = int(self.cfg["register_min_face_size"])
        if min(track.face.w, track.face.h) < need:
            self._collect_note = (f"Подойдите ближе: лицо {min(track.face.w, track.face.h)} px, "
                                  f"нужно не меньше {need} px")
            return
        crop = track.face.crop(frame)
        if crop.size == 0:
            return
        usable, why = facemod.crop_quality(crop)
        if not usable:
            # кадр в целом светлый, просто область лица тёмная/плоская: флаг «темно»
            # не ставим, иначе одна неудачная область залипнет до перезапуска
            self._collect_note = ("Лицо в тени — повернитесь к свету" if why == "темно"
                                  else "Лицо без контраста — повернитесь к свету")
            return
        descriptor = facemod.describe_face(frame, track.face)
        if descriptor is None:
            return
        # один образец не чаще 5 раз в секунду: даёт разброс ракурсов/освещения
        now = time.time()
        if self._collect_vectors and now - self._collect_last < 0.2:
            return
        self._collect_last = now
        self._collect_vectors.append(descriptor)
        self._collect_note = ""
        self.log.info("Образец %d/%d", len(self._collect_vectors), self._collect_target)
        if len(self._collect_vectors) >= self._collect_target:
            self._finish_collection()

    def _finish_collection(self) -> None:
        if not self._collect_vectors:
            self._mode = "monitor"
            self._last_collected = 0
            if self._collect_done:
                self._collect_done.set()
            return

        valid = [v for v in self._collect_vectors if v is not None]
        aligned = self.detector.backend == "YuNet" and facemod.backend_name() == "SFace"
        if self._collect_replace:
            backup_dir = Path(self.base_dir) / "backup" if self.base_dir is not None else LOG_DIR / "backup"
            self.db.backup(backup_dir)
            self.db.clear()
        added = 0
        for vector in valid:
            try:
                self.db.add(vector, source="registration", aligned=aligned)
                added += 1
            except ValueError as exc:
                # старые образцы другого формата — начинаем базу заново
                self.log.warning("%s — база перезаписана", exc)
                self.db.clear()
                self.db.add(vector, source="registration", aligned=aligned)
                added = 1
        self.db.save()
        self._last_collected = added
        self._collect_vectors = []
        self._mode = "monitor"
        self._reset_presence()
        self._note = ""
        self.cfg["setup_complete"] = True
        cfgmod.save(self.cfg, self.base_dir)
        self.log.info("База сохранена: %d образцов (%s), распознавание: %s",
                      self.db.count, self.db.path, facemod.backend_name())
        if self._collect_done:
            self._collect_done.set()

    # ------------------------------------------------------------ калибровка
    def calibrate(self) -> tuple[bool, list[str]]:
        report: list[str] = []
        ok, frame = self.camera.read()
        if not ok or frame is None:
            return False, ["Нет кадра с камеры"]
        h, w = frame.shape[:2]
        report.append(f"Кадр: {w}x{h}")

        t0 = time.perf_counter()
        faces = self.detector.detect(frame)
        detect_ms = (time.perf_counter() - t0) * 1000
        report.append(f"Детекция: {len(faces)} лиц за {detect_ms:.0f} мс")

        if not faces:
            report.append("Лицо не найдено: подойдите ближе/включите свет")
            return False, report

        face = max(faces, key=lambda f: f.w * f.h)
        t0 = time.perf_counter()
        descriptor = facemod.describe_face(frame, face)
        report.append(f"Дескриптор: {(time.perf_counter() - t0) * 1000:.0f} мс")
        if descriptor is None:
            return False, report

        if self.db.initialized:
            score, _ = self.db.match(descriptor)
            report.append(f"Сходство с базой: {score:.3f} (порог {self.cfg['recognition_threshold']})")
            report.append("OK — владелец узнан" if score >= self.cfg["recognition_threshold"]
                          else "Ниже порога: попробуйте другой ракурс/свет или перерегистрируйтесь")
        else:
            report.append("База пуста — сначала зарегистрируйте владельца")

        live, signals = self._calibrate_liveness(face)
        live_text = {True: "OK", False: "НЕ ПРОЙДЕН", None: "мало данных (подвигайтесь)"}[live]
        report.append(f"Liveness: {live_text} {signals}")
        report.append(f"Распознавание: {facemod.backend_name()} ({facemod.descriptor_dim()} чисел)")
        return True, report

    def _calibrate_liveness(self, face, seconds: float = 2.5) -> tuple[bool | None, dict]:
        """Живой пользователь двигается — даём liveness время набрать историю.

        Сэмплируем так же часто, как в основном цикле: не реже ~10 раз в секунду.
        """
        start = time.time()
        track_id = -1
        self.liveness.reset()
        while time.time() - start < seconds:
            ok, frame = self.camera.read()
            if ok and frame is not None:
                faces = self.detector.detect(frame)
                if faces:
                    face = max(faces, key=lambda f: f.w * f.h)
                    self.liveness.sample(track_id, face, frame)
            time.sleep(0.05)
        ok, frame = self.camera.read()
        if not ok or frame is None:
            return None, {"no_frame": True}
        return self.liveness.verdict(track_id, face, frame)

    # ------------------------------------------------------------ рендер
    def _render(self, frame: np.ndarray) -> np.ndarray:
        now = time.time()
        countdown = None
        absence = None
        if self.absence_since is not None:
            absence = now - self.absence_since
            countdown = float(self.cfg["lock_after_seconds"]) - absence

        if self._mode != "monitor":
            status = (f"ЗАПИСЬ ВЛАДЕЛЬЦА {len(self._collect_vectors)}/{self._collect_target}"
                      f"  (минимум {self.MIN_REGISTRATION})")
            color = ui.GOLD
        elif self.presentation_mode:
            status, color = "РЕЖИМ ПРЕЗЕНТАЦИИ — БЛОКИРОВКА ВЫКЛ", ui.GOLD
        elif self.replay_notice:
            status, color = "ПРОВЕРКА ЖИВОСТИ", ui.ORANGE
        elif self.too_dark:
            status, color = "ТЕМНО: ВКЛЮЧИТЕ СВЕТ", ui.ORANGE
        elif self.owner_visible:
            status, color = "ВЛАДЕЛЕЦ В КАДРЕ", ui.GREEN
        elif self.unknown_since is not None:
            status, color = "ЧУЖОЙ ЧЕЛОВЕК", ui.RED
        elif len(self.tracker):
            status, color = f"ЛИЦО НЕ ОПОЗНАНО ({len(self.tracker)})", ui.ORANGE
        else:
            status, color = "В КАДРЕ НЕТ ЛИЦ", ui.GRAY

        if not self.db.initialized:
            live_text = "нет базы лиц"
        elif not self.db.compatible(self.detector.backend):
            live_text = "база несовместима"
        elif not self.cfg.get("liveness_enabled", True):
            live_text = "живость: выкл."
        elif self.last_liveness is None:
            live_text = "живость: проверяется"
        else:
            live_text = "живость: пройдена" if self.last_liveness else "живость: НЕ пройдена"

        return ui.draw(
            frame,
            status=status,
            status_color=color,
            faces=[t.face for t in self.tracker],
            labels=self._labels,
            absence=absence,
            countdown=countdown,
            db_count=self.db.count,
            fps=self._fps.value,
            note=self.replay_notice or self._note,
            scale=float(self.cfg["window_scale"]),
            liveness_text=live_text,
        )

    # ------------------------------------------------------------ остановка
    def shutdown(self, gui: bool = False) -> None:
        self._running.clear()
        try:
            if self.camera is not None:
                self.camera.close()
        except Exception:  # noqa: BLE001 - на выходе не должно ничего падать
            pass
        if gui:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        self.log.info("Guardian Lock остановлен")
