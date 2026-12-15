"""Single owner of the recognizer. Qt consumes only the most recent snapshot."""
import logging
import math
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Lock
import time

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from . import config, ui
from .app import GuardianApp
from .logging_setup import get
from .storage import LOGS


def status(app):
    now = time.time()
    left = None
    duration = app.cfg["lock_after_seconds"]
    phase = "waiting"
    tip = ""
    if app.session_locked or app.lock_pending:
        title = "Сеанс заблокирован" if app.session_locked else "Блокировка сеанса"
        tip = "Наблюдение продолжится после входа в Windows."
    elif app.camera_unavailable:
        title, tip = "Нет сигнала", "Повторное подключение камеры…"
        left = app.camera_lock_time_left(time.monotonic())
        duration = app.CAMERA_LOSS_TIMEOUT
    elif app._mode != "monitor":
        phase, title = "record", "Запись владельца"
        tip = app._collect_note or "Медленно поворачивайте голову."
    elif app.presentation_mode:
        phase, title = "pause", "Презентация"
        tip = "Автоблокировка приостановлена."
    else:
        if app.replay_notice:
            title, tip = "Проверка живости", app.replay_notice
        elif app.owner_visible:
            phase, title = "ok", "Владелец в кадре"
            tip = "Присутствие подтверждено"
        elif not app.db.initialized:
            title = "Нет образцов" if app.cfg["setup_complete"] else "Первый запуск"
            tip = ("Восстановите базу или запишите лицо заново." if app.cfg["setup_complete"]
                   else "Проверьте освещение и запишите лицо для включения защиты.")
        elif app.too_dark:
            title, tip = "Темно в кадре", "Включите свет перед собой."
        elif app.unknown_since is not None:
            title, tip = "Чужое лицо", "Владелец не подтверждён"
        elif len(app.tracker):
            title, tip = "Проверяем лицо", "Слегка поверните голову."
        else:
            title, tip = "Вне кадра", "Ожидаем владельца"
        if app.absence_since is not None:
            left = max(0, duration - (now - app.absence_since))
        if app.unknown_since is not None and app.cfg["lock_on_unknown"]:
            grace = app.cfg["unknown_grace_seconds"]
            other = max(0, grace - (now - app.unknown_since))
            if left is None or other < left:
                left, duration = other, grace
    count = len(app._collect_vectors)
    fraction = None if left is None else left / max(duration, 1)
    if phase == "record":
        fraction = count / max(app._collect_target, 1)
    live = ("Выключена" if not app.cfg["liveness_enabled"] else
            "Пройдена" if app.last_liveness is True else "Ожидание")
    return dict(title=title, phase=phase, tip=tip, fraction=fraction, live=live,
                recording=app._mode != "monitor", minimum=app.MIN_REGISTRATION,
                paused=app.presentation_mode,
                timer="—" if left is None else f"{math.ceil(left)} с",
                count=app.db.count, samples=count, target=app._collect_target,
                replay=app.replay_notice, progress=app.replay.progress,
                stats=app.stats.copy(), fps=round(app._fps.value, 1),
                blocked=app.camera_unavailable or app.session_locked or app.lock_pending)


class Monitor(QThread):
    notice = Signal(str)
    failure = Signal(str)
    saved = Signal(dict)
    save_failed = Signal()

    def __init__(self, cfg, demo, dry_run, base=None):
        super().__init__()
        self.cfg = cfg.copy()
        self.demo, self.dry_run, self.base = demo, dry_run, base
        self.actions = SimpleQueue()
        self.guard = Lock()
        self.latest = None
        self.preview = True

    def take(self):
        with self.guard:
            frame, self.latest = self.latest, None
        return frame

    def send(self, name, value=None):
        self.actions.put((name, value))

    def _act(self, app, name, value, frame):
        if name == "start" and app._mode == "monitor":
            app.request_mode("register")
        elif name == "finish" and app._mode != "monitor":
            _, message = app.finish_registration_early()
            self.notice.emit(message)
        elif name == "cancel" and app._mode != "monitor":
            app.cancel_registration()
        elif name == "presentation":
            app.set_presentation_mode(value)
        elif name == "capture":
            path = None if frame is None else ui.save_capture(
                frame, app._capture_dir(), app.cfg["captures_to_keep"])
            self.notice.emit(f"Снимок сохранён в {path}" if path else "Нет доступного кадра")
        elif name == "clear" and app._mode == "monitor":
            app.db.backup((Path(self.base) if self.base else LOGS) / "backup")
            app.db.clear()
            app.db.save()
            app.tracker.clear()
            app._reset_presence()
            get().warning("База лиц очищена")
        elif name == "save":
            updated = {**app.cfg, **value}
            config.save(updated, self.base)
            if set(value) == {"password_hash"}:
                app.cfg.update(value)
            else:
                app.apply_config(updated)
            self.saved.emit(app.cfg.copy())
            self.notice.emit("Изменения сохранены")

    def run(self):
        app = None
        frame = image = None
        errors = 0
        try:
            app = GuardianApp(self.cfg, dry_run=self.dry_run, demo=self.demo, base_dir=self.base)
            app.prepare()
            while app._running.is_set() and not self.isInterruptionRequested():
                try:
                    while True:
                        try:
                            action, value = self.actions.get_nowait()
                        except Empty:
                            break
                        self._act(app, action, value, frame)
                except Exception as exc:
                    if action == "save":
                        self.save_failed.emit()
                    get().exception("Не удалось выполнить действие")
                    self.notice.emit(str(exc))
                if self.isInterruptionRequested():
                    break
                try:
                    current = app.step()
                    errors = 0
                except Exception:
                    errors += 1
                    if errors >= 3:
                        raise
                    get().exception("Сбой обработки кадра")
                    self.notice.emit("Ошибка обработки кадра. Повторяем проверку…")
                    self.msleep(150)
                    continue
                state = status(app)
                if state["blocked"]:
                    frame = image = None
                elif current is not None:
                    frame = current
                if not self.preview or not app.cfg["show_preview"]:
                    image = None
                elif frame is not None and (current is not None or image is None):
                    h, w = frame.shape[:2]
                    painted = ui.draw_preview(frame, (w, h), [t.face for t in app.tracker if not t.misses],
                                              app._labels)
                    image = QImage(painted.data, w, h, painted.strides[0], QImage.Format_BGR888).copy()
                with self.guard:
                    self.latest = (state, image)
                self.msleep(40 if app._mode != "monitor" else 85)
        except Exception as exc:
            logging.getLogger("guardian").exception("Остановка наблюдения")
            self.failure.emit(str(exc))
        finally:
            if app is not None:
                app.shutdown(False)
