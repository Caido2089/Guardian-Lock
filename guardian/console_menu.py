"""Терминальное меню: статус, пароль, регистрация базы, настройки, калибровка."""

from __future__ import annotations

import getpass

from . import config as cfgmod
from .logging_setup import get
from .paths import LOG_DIR

_SEP = "-" * 62


def _ask(prompt: str, default: str = "") -> str:
    try:
        suffix = f" [{default}]" if default != "" else ""
        answer = input(f"  {prompt}{suffix}: ").strip()
        return answer if answer else default
    except (EOFError, KeyboardInterrupt):
        print()
        return default


def _ask_int(prompt: str, default: int) -> int:
    while True:
        raw = _ask(prompt, str(default))
        if raw == str(default):
            return default
        try:
            return int(raw)
        except ValueError:
            print("  Нужно целое число")


def _ask_float(prompt: str, default: float) -> float:
    while True:
        raw = _ask(prompt, str(default))
        if raw == str(default):
            return default
        try:
            return float(raw.replace(",", "."))
        except ValueError:
            print("  Нужно число, например 0.62")


class Menu:
    def __init__(self, app, cfg: dict):
        self.app = app
        self.cfg = cfg
        self.authenticated = False

    # ---------------- общие действия ----------------
    def _need_password(self, action: str) -> bool:
        if self.authenticated or not cfgmod.has_password(self.cfg):
            return True
        try:
            password = getpass.getpass(f"  Пароль для '{action}': ")
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if cfgmod.verify_password(password, self.cfg["password_hash"]):
            self.authenticated = True
            return True
        get().warning("Неверный пароль")
        return False

    def _save(self) -> None:
        cfgmod.save(self.cfg)
        self.app.apply_config(self.cfg)
        get().info("Настройки сохранены в %s", cfgmod.config_path())

    # ---------------- меню ----------------
    def show(self) -> None:
        actions = {
            "1": ("Статус и статистика", self.status),
            "2": ("Регистрация владельца (перезаписать базу)", self.register_owner),
            "3": ("Добавить образцы владельца", self.add_samples),
            "4": ("Сброс базы лиц", self.reset_database),
            "5": ("Порог распознавания", self.tune_threshold),
            "6": ("Таймеры и интервалы", self.tune_timers),
            "7": ("Параметры камеры и детекции", self.tune_detection),
            "8": ("Liveness (анти-фото)", self.tune_liveness),
            "9": ("Режим презентации (приостановить блокировку)", self.toggle_presentation),
            "0": ("Калибровка и проверка базы", self.calibrate),
            "p": ("Сменить/убрать пароль меню", self.tune_password),
        }
        while True:
            print("\n" + "=" * 62)
            print(" GUARDIAN LOCK 2.0 — МЕНЮ" + ("  [админ]" if self.authenticated else ""))
            print("=" * 62)
            for key, (title, _) in actions.items():
                print(f"  {key}. {title}")
            print("  Q. Назад к мониторингу (меню продолжит работать в фоне)")
            choice = _ask("Выбор").lower()
            if choice in ("q", "", "й"):
                break
            # русская раскладка цифр не нужна, но буквы-дубликаты обрабатываем
            if choice in actions:
                try:
                    actions[choice][1]()
                except (KeyboardInterrupt, EOFError):
                    print()
            else:
                print("  Нет такого пункта")

    # ---------------- пункты ----------------
    def status(self) -> None:
        stats = self.app.stats
        print(_SEP)
        print(f"  Образцов в базе:      {self.app.db.count}")
        print(f"  Порог распознавания:  {self.cfg['recognition_threshold']}")
        print(f"  Подтверждений подряд: {self.cfg['required_hits']}")
        print(f"  Сканирование:         {self.cfg['scan_interval']} c")
        print(f"  Блокировка через:     {self.cfg['lock_after_seconds']} c без владельца")
        print(f"  Чужое лицо:           {'блокировать сразу' if self.cfg['lock_on_unknown'] else 'ждать ' + str(self.cfg['unknown_grace_seconds']) + ' c'}")
        print(f"  Liveness:             {'вкл' if self.cfg['liveness_enabled'] else 'выкл'} ({self.cfg['liveness_strictness']})")
        print(f"  Режим презентации:    {'ВКЛЮЧЁН (блокировка выкл)' if self.app.presentation_mode else 'выключен'}")
        print(f"  Пароль меню:          {'задан' if cfgmod.has_password(self.cfg) else 'НЕ задан (рекомендую задать)'}")
        print(f"  Камера:               {self.app.camera_name}")
        print(_SEP)
        print(f"  Сканов:               {stats['scans']}")
        print(f"  Кадров обработано:    {stats['frames']}")
        print(f"  Владелец виден:       {stats['owner_visible']}")
        print(f"  Чужое лицо замечено:  {stats['unknown_count']}")
        print(f"  Блокировок:           {stats['locks']}")
        print(f"  Последнее событие:    {stats['last_event']}")
        print(_SEP)

    def register_owner(self) -> None:
        if not self._need_password("регистрация владельца"):
            return
        print(_SEP)
        print("  Смотрите в камеру прямо, спокойно меняйте положение головы.")
        print("  Регистрация через 'r' во время мониторинга, здесь — сбор из текущего кадра.")
        count = _ask_int("Сколько образцов собрать", 10)
        if not self.app.collect_samples(count, replace=True):
            print("  Не удалось собрать образцы — лицо не найдено")
        self.status()

    def add_samples(self) -> None:
        if not self._need_password("добавление образцов"):
            return
        count = _ask_int("Сколько образцов добавить", 5)
        if not self.app.collect_samples(count, replace=False):
            print("  Не удалось собрать образцы")

    def reset_database(self) -> None:
        if not self._need_password("сброс базы"):
            return
        if _ask("Точно удалить все образцы? (yes/no)", "no").lower() not in ("yes", "y", "да"):
            print("  Отменено")
            return
        backup = self.app.db.backup(LOG_DIR / "backup")
        self.app.db.clear()
        self.app.db.save()
        self.app.tracker.clear()
        get().warning("База лиц очищена%s", f" (бэкап: {backup.name})" if backup else "")
        if _ask("Перейти к регистрации владельца сейчас? (yes/no)", "yes").lower() in ("yes", "y", "да"):
            self.app.request_mode("register")

    def tune_threshold(self) -> None:
        if not self._need_password("изменение порога"):
            return
        print(_SEP)
        print("  Ниже — легче пускать владельца, выше — строже. 0.50–0.75 практично.")
        self.cfg["recognition_threshold"] = _ask_float("Порог", self.cfg["recognition_threshold"])
        self.cfg["required_hits"] = _ask_int("Подтверждений подряд", self.cfg["required_hits"])
        self._save()

    def tune_timers(self) -> None:
        if not self._need_password("изменение таймеров"):
            return
        print(_SEP)
        self.cfg["lock_after_seconds"] = _ask_int("Блокировать без владельца, сек", self.cfg["lock_after_seconds"])
        self.cfg["unknown_grace_seconds"] = _ask_int("Ждать при чужом лице, сек", self.cfg["unknown_grace_seconds"])
        self.cfg["lock_on_unknown"] = _ask("Блокировать сразу при чужом? (yes/no)",
                                           "yes" if self.cfg["lock_on_unknown"] else "no").lower() in ("yes", "y", "да")
        self.cfg["scan_interval"] = _ask_float("Интервал сканирования, сек", self.cfg["scan_interval"])
        self._save()

    def tune_detection(self) -> None:
        if not self._need_password("изменение детекции"):
            return
        print(_SEP)
        print("  Для слабых ПК: ширина 480–640, min_face 60–80, neighbors 5.")
        self.cfg["camera_source"] = _ask("Источник камеры (0, 1, путь к видео, demo)", str(self.cfg["camera_source"]))
        if str(self.cfg["camera_source"]).isdigit():
            self.cfg["camera_source"] = int(self.cfg["camera_source"])
        self.cfg["detect_max_width"] = _ask_int("Ширина кадра для детекции", self.cfg["detect_max_width"])
        self.cfg["min_face_size"] = _ask_int("Мин. размер лица, px", self.cfg["min_face_size"])
        self.cfg["register_min_face_size"] = _ask_int("Мин. лицо для записи, px",
                                                     self.cfg["register_min_face_size"])
        self.cfg["recognition_min_face_size"] = _ask_int("Мин. лицо для узнавания, px",
                                                        self.cfg["recognition_min_face_size"])
        self.cfg["yunet_score_threshold"] = _ask_float("Уверенность детектора YuNet (0.3–0.99)",
                                                       self.cfg["yunet_score_threshold"])
        self.cfg["haar_min_neighbors"] = _ask_int("Haar minNeighbors", self.cfg["haar_min_neighbors"])
        self.cfg["show_preview"] = _ask("Показывать окно превью? (yes/no)",
                                        "yes" if self.cfg["show_preview"] else "no").lower() in ("yes", "y", "да")
        self.cfg["window_scale"] = _ask_float("Масштаб окна (0.5–1.5)", self.cfg["window_scale"])
        self._save()

    def tune_liveness(self) -> None:
        if not self._need_password("изменение liveness"):
            return
        print(_SEP)
        print("  medium: нужен микродвижение + текстура. high: ещё и нежесткое движение (медленнее).")
        self.cfg["liveness_enabled"] = _ask("Liveness вкл? (yes/no)",
                                            "yes" if self.cfg["liveness_enabled"] else "no").lower() in ("yes", "y", "да")
        self.cfg["liveness_strictness"] = _ask("Строгость (low/medium/high)", self.cfg["liveness_strictness"]).lower()
        self.cfg["liveness_motion_threshold"] = _ask_float("Порог движения", self.cfg["liveness_motion_threshold"])
        self.cfg["liveness_texture_threshold"] = _ask_float("Порог текстуры (энтропия)", self.cfg["liveness_texture_threshold"])
        self._save()

    def toggle_presentation(self) -> None:
        """Режим презентации: блокировка приостанавливается (включение — по паролю)."""
        if self.app.presentation_mode:
            self.app.set_presentation_mode(False)
            print("  Режим презентации выключен — защита возобновлена")
            return
        if not self._need_password("включение режима презентации"):
            return
        self.app.set_presentation_mode(True)
        print("  Режим презентации включён: блокировка приостановлена, пока не выключите")

    def tune_password(self) -> None:
        if cfgmod.has_password(self.cfg) and not self._need_password("смена пароля"):
            return
        print(_SEP)
        try:
            first = getpass.getpass("  Новый пароль (пусто — убрать пароль): ")
            if not first:
                self.cfg["password_hash"] = ""
                self._save()
                get().warning("Пароль меню снят")
                return
            second = getpass.getpass("  Повторите пароль: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if first != second:
            print("  Пароли не совпадают")
            return
        self.cfg["password_hash"] = cfgmod.hash_password(first)
        self._save()
        print("  Пароль установлен")

    def calibrate(self) -> None:
        print(_SEP)
        print("  Проверяю: камера, качество кадров, распределение сходства...")
        ok, report = self.app.calibrate()
        for line in report:
            print("  " + line)
        if not ok:
            print("  Калибровка не завершена")
            return
        print(_SEP)