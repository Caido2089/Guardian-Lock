"""Qt desktop application. All widget operations stay on the GUI thread."""
from collections import deque
from datetime import datetime
import logging
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from threading import Thread
from tempfile import TemporaryDirectory
import time

from PySide6.QtCore import Qt, QTimer, QPropertyAnimation, QEasingCurve, QSize
from PySide6.QtGui import QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QGraphicsOpacityEffect,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu,
                               QMessageBox, QStackedWidget, QSystemTrayIcon, QWidget, QSizePolicy)

from . import autostart, config
from .logging_setup import setup, get
from .qt_dialogs import Password, Settings
from .qt_monitor import Monitor
from .qt_widgets import STYLE, Activity, Gauge, Preview, button, card, label, layout, line
from .storage import LOGS

ASSETS = Path(__file__).resolve().parents[1] / "assets"


class Events(logging.Handler):
    def __init__(self):
        super().__init__()
        self.pending = SimpleQueue()

    def emit(self, record):
        self.pending.put((record.created, record.levelno, record.getMessage()))


class Window(QMainWindow):
    def __init__(self, cfg, demo=False, dry_run=False, base=None):
        super().__init__()
        self.cfg = cfg.copy()
        self.demo, self.dry_run = demo, dry_run
        self.setWindowTitle("GuardianLock")
        self.setWindowIcon(QIcon(str(ASSETS / "guardian.ico")))
        screen = self.screen().availableGeometry()
        self.normal_min = QSize(min(940, screen.width()-20), min(640, screen.height()-48))
        self.setMinimumSize(self.normal_min)
        self.resize(min(1170, screen.width()-40), min(770, screen.height()-60))
        self.compact = self.closing = self.authorizing = False
        self.tray = None
        self.state = {}
        self.started = time.monotonic()
        self.previous = (0, 0, 0)
        self.events = Events()
        self.messages = deque(maxlen=800)
        self.jobs = SimpleQueue()
        self.monitor = Monitor(cfg, demo, dry_run, base)
        self.saving = False
        self.failed = False
        self.monitor.notice.connect(self.notify)
        self.monitor.saved.connect(self._saved)
        self.monitor.save_failed.connect(self._save_failed)
        self.monitor.failure.connect(self._failed)
        self.monitor.finished.connect(self._stopped)
        self._build()
        get().addHandler(self.events)
        self.refresh = QTimer(self)
        self.refresh.timeout.connect(self._refresh)
        self.refresh.start(50)
        self.clock = QTimer(self)
        self.clock.timeout.connect(self._second)
        self.clock.start(1000)
        self.monitor.start()

    def _build(self):
        root = QWidget()
        root.setObjectName("base")
        self.setCentralWidget(root)
        shell = layout(root, horizontal=True, gap=0)
        self.rail, rail = card(13, 6, "rail")
        self.rail.setFixedWidth(190)
        shell.addWidget(self.rail)
        brand = layout(horizontal=True, gap=6)
        logo = label()
        logo.setPixmap(self.windowIcon().pixmap(35,35))
        brand.addWidget(logo)
        brand.addWidget(label("GuardianLock", "brand"))
        brand.addStretch()
        rail.addSpacing(8)
        rail.addLayout(brand)
        rail.addSpacing(34)
        rail.addWidget(label("   УПРАВЛЕНИЕ", "section"))
        rail.addSpacing(3)
        self.tabs = []
        self.titles = ["Обзор", "Журнал событий", "Профиль"]
        for i, (name, glyph) in enumerate((("Обзор","monitor"),("Журнал","journal"),("Профиль","profile"))):
            tab = button("  "+name, lambda checked=False, n=i: self.navigate(n), "nav", glyph)
            tab.setCheckable(True)
            self.tabs.append(tab)
            rail.addWidget(tab)
        self.tabs[0].setChecked(True)
        rail.addWidget(button("  Настройки", self.settings, "nav", "settings"))
        rail.addStretch()
        self.mini = button("  Мини-режим", self.toggle_compact, "nav", "compact")
        rail.addWidget(self.mini)
        self.hide_button = button("  В трей", self.to_tray, "nav", "tray")
        rail.addWidget(self.hide_button)
        rail.addWidget(line())
        self.exit_button = button("  Выход", self.close, "nav", "exit")
        rail.addWidget(self.exit_button)
        self.content = layout(pad=22, gap=14)
        shell.addLayout(self.content, 1)
        self.header = QWidget()
        header = layout(self.header, horizontal=True)
        self.heading = label(self.titles[0], "title")
        header.addWidget(self.heading)
        header.addStretch()
        self.badge = label("Запуск…","chip")
        header.addWidget(self.badge)
        self.elapsed = label("00:00:00","muted")
        header.addWidget(self.elapsed)
        self.content.addWidget(self.header)
        self.toast = label("", "notice")
        self.toast.setWordWrap(True)
        self.toast.hide()
        self.content.addWidget(self.toast)
        self.toast_clock = QTimer(self)
        self.toast_clock.setSingleShot(True)
        self.toast_clock.timeout.connect(self.toast.hide)
        self.command = label("", "notice", True)
        self.command.setWordWrap(True)
        self.command.hide()
        self.content.addWidget(self.command)
        self.pages = QStackedWidget()
        self.content.addWidget(self.pages, 1)
        self._overview()
        self._journal()
        self._profile()
        self.effect = QGraphicsOpacityEffect(self.pages)
        self.pages.setGraphicsEffect(self.effect)
        self.effect.setEnabled(False)
        self.fade = QPropertyAnimation(self.effect, b"opacity", self)
        self.fade.setDuration(190)
        self.fade.setStartValue(.35)
        self.fade.setEndValue(1.)
        self.fade.setEasingCurve(QEasingCurve.OutCubic)
        self.fade.finished.connect(lambda: self.effect.setEnabled(False))
        for keys, action in (("F11",self.fullscreen),("Esc",self.escape),
                             ("Ctrl+M",self.toggle_compact),("Ctrl+Q",self.close)):
            QShortcut(QKeySequence(keys), self).activated.connect(action)

    def _overview(self):
        page = QWidget()
        self.pages.addWidget(page)
        outer = layout(page, gap=14)
        top = layout(horizontal=True, gap=14)
        outer.addLayout(top, 3)
        self.camera, cam = card(14)
        top.addWidget(self.camera, 5)
        head = layout(horizontal=True)
        head.addWidget(label("Камера", "head"))
        self.fps = label("— кадр/с", "muted")
        head.addWidget(self.fps)
        head.addStretch()
        self.snapshot = button(" Снимок", lambda: self.monitor.send("capture"), glyph="camera")
        head.addWidget(self.snapshot)
        cam.addLayout(head)
        self.preview = Preview()
        cam.addWidget(self.preview, 1)
        self.panel, panel = card(16, 8)
        self.panel.setMinimumWidth(276)
        top.addWidget(self.panel, 3)
        self.panel_title = label("СОСТОЯНИЕ ЗАЩИТЫ", "section", True)
        panel.addWidget(self.panel_title)
        self.restore = button(" Развернуть", self.toggle_compact, glyph="expand")
        self.restore.hide()
        panel.addWidget(self.restore)
        self.gauge = Gauge()
        panel.addWidget(self.gauge, 1)
        self.status = label("Запуск…", "head", True)
        self.tip = label("Загружаем модели", "muted", True)
        for text in (self.status, self.tip):
            text.setWordWrap(True)
            panel.addWidget(text)
        panel.addWidget(line())
        self.detail = {}
        for key, title in (("timer","До блокировки"), ("live","Проверка живости")):
            row = layout(horizontal=True)
            row.addWidget(label(title, "muted"))
            row.addStretch()
            self.detail[key] = label("—")
            row.addWidget(self.detail[key])
            panel.addLayout(row)
        self.register = button("Записать владельца", self.enroll, "primary")
        self.finish = button("Завершить запись", lambda: self.monitor.send("finish"), "primary")
        self.cancel = button("Отменить запись", self.cancel_recording)
        self.pause = button("Режим презентации", self.presentation)
        for b in (self.register, self.finish, self.cancel, self.pause):
            panel.addWidget(b)
        for b in (self.register,self.finish,self.cancel):
            b.hide()
        self.activity, area = card(16, 5)
        outer.addWidget(self.activity, 1)
        header = layout(horizontal=True)
        header.addWidget(label("Активность", "head"))
        header.addWidget(label("60 секунд", "muted"))
        header.addStretch()
        self.metric_select = QComboBox()
        self.metric_select.addItems(["Кадры в секунду","Проверки в секунду","Блокировки в секунду"])
        header.addWidget(self.metric_select)
        area.addLayout(header)
        bottom = layout(horizontal=True, gap=25)
        self.plot = Activity()
        self.metric_select.currentIndexChanged.connect(self._metric)
        bottom.addWidget(self.plot, 1)
        self.totals = {}
        numbers = layout(gap=5)
        for key, name in (("frames","Кадры"),("scans","Проверки"),("locks","Блокировки")):
            row = layout(horizontal=True, gap=14)
            row.addWidget(label(name,"muted"))
            row.addStretch()
            self.totals[key] = label("0")
            row.addWidget(self.totals[key])
            numbers.addLayout(row)
        bottom.addLayout(numbers)
        area.addLayout(bottom, 1)

    def _journal(self):
        page, box = card()
        self.pages.addWidget(page)
        row = layout(horizontal=True)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск по событиям")
        self.search.textChanged.connect(self._filter)
        self.important = QCheckBox("Только важные")
        self.important.toggled.connect(self._filter)
        row.addWidget(self.search, 1)
        row.addWidget(self.important)
        box.addLayout(row)
        self.log = QListWidget()
        self.log.setWordWrap(True)
        box.addWidget(self.log)

    def _profile(self):
        page, box = card(24, 14)
        self.pages.addWidget(page)
        box.addWidget(label("Владелец компьютера", "value"))
        self.samples = label("Проверяем профиль…", "muted")
        box.addWidget(self.samples)
        row = layout(horizontal=True)
        self.replace = button("Записать лицо", self.enroll, "primary")
        self.clear = button("Очистить базу", self.clear_database)
        row.addWidget(self.replace)
        row.addWidget(self.clear)
        row.addStretch()
        box.addLayout(row)
        box.addSpacing(10)
        box.addWidget(line())
        box.addWidget(label("Управление приложением", "head"))
        self.password = button("Пароль приложения", self.change_password)
        box.addWidget(self.password, 0, Qt.AlignLeft)
        self.auto = QCheckBox("Запускать при входе в Windows")
        self.auto.clicked.connect(self._autostart)
        self.auto.setEnabled(False)
        self.auto_busy = False
        box.addWidget(self.auto)
        box.addStretch()
        box.addWidget(label("База лиц и настройки хранятся в локальном профиле Windows.", "muted"))

    def _autostart(self, value=None):
        if self.auto_busy:
            return
        self.auto_busy = True
        self.auto.setEnabled(False)
        def run():
            try:
                if value is None:
                    result = autostart.status(), ""
                else:
                    ok, message = autostart.install() if value else autostart.remove()
                    result = (value if ok else autostart.status()), message
            except Exception as exc:
                result = False, str(exc)
            self.jobs.put(result)
        Thread(target=run, daemon=True).start()

    def navigate(self, index):
        for i, tab in enumerate(self.tabs):
            tab.setChecked(i == index)
        if self.pages.currentIndex() == index:
            return
        if index == 2 and not self.demo:
            self._autostart()
        self.heading.setText(self.titles[index])
        self.pages.setCurrentIndex(index)
        self.fade.stop()
        self.effect.setEnabled(True)
        self.fade.start()

    def fullscreen(self):
        if self.compact:
            self.toggle_compact()
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def escape(self):
        if self.isFullScreen():
            self.showNormal()
        elif self.compact:
            self.toggle_compact()

    def toggle_compact(self):
        if self.isFullScreen():
            self.showNormal()
        self.compact = not self.compact
        if self.compact:
            self.previous_geometry = self.saveGeometry()
            self.navigate(0)
            self.showNormal()
        for item in (self.header, self.rail, self.camera, self.activity, self.panel_title):
            item.setVisible(not self.compact)
        self.restore.setVisible(self.compact)
        pad = 9 if self.compact else 22
        self.content.setContentsMargins(pad,pad,pad,pad)
        self.content.setSpacing(6 if self.compact else 14)
        self.setMinimumSize(QSize(330,490) if self.compact else self.normal_min)
        if self.compact:
            self.resize(350,530)
        else:
            self.restoreGeometry(self.previous_geometry)

    def _metric(self, index):
        self.plot.metric_index = index + 1
        self.plot.update()

    def notify(self, text):
        self.toast.setText(text)
        self.toast.show()
        self.toast_clock.start(4200)

    def _filter(self):
        self.log.clear()
        for entry in reversed(self.messages):
            self._add_event(entry)

    def _add_event(self, entry):
        stamp, level, text = entry
        if self.important.isChecked() and level < logging.WARNING:
            return
        if self.search.text().casefold() not in text.casefold():
            return
        prefix = "Ошибка   " if level >= logging.ERROR else "Внимание   " if level >= logging.WARNING else ""
        item = QListWidgetItem(datetime.fromtimestamp(stamp).strftime("%H:%M:%S") + "      " + prefix + text)
        self.log.insertItem(0, item)
        if self.log.count() > 800:
            self.log.takeItem(800)

    def _second(self):
        elapsed = int(time.monotonic() - self.started)
        self.elapsed.setText(f"{elapsed//3600:02}:{elapsed//60%60:02}:{elapsed%60:02}")
        if not self.state:
            return
        stats = self.state["stats"]
        for key, text in self.totals.items():
            text.setText(f"{stats[key]:,}".replace(",", " "))
        frames, scans, locks = (stats[k] for k in ("frames", "scans", "locks"))
        self.plot.append(frames-self.previous[0], scans-self.previous[1], locks-self.previous[2])
        self.previous = frames,scans,locks

    def _refresh(self):
        self.monitor.preview = self.preview.isVisible() and not self.isMinimized()
        if not self.jobs.empty():
            value, msg = self.jobs.get_nowait()
            self.auto_busy = False
            self.auto.setChecked(value)
            self.auto.setEnabled(True)
            if msg:
                self.notify(msg)
        for _ in range(50):
            try:
                entry = self.events.pending.get_nowait()
            except Empty:
                break
            self.messages.append(entry)
            self._add_event(entry)
        latest = self.monitor.take()
        if latest is None:
            return
        data, image = latest
        was_recording = self.state.get("recording")
        self.state = data
        recording = data["recording"]
        paused = data["paused"]
        if was_recording and not recording:
            self.notify(f"Образцов в базе: {data['count']}")
        self.status.setText(data["title"])
        self.gauge.set_state(data["phase"], data["fraction"])
        self.tip.setText(data["tip"])
        self.detail["timer"].setText(data["timer"])
        self.detail["live"].setText(data["live"])
        self.fps.setText("Нет сигнала" if data["blocked"] else f"{data['fps']:.0f} кадр/с")
        self.preview.image = image
        self.preview.message = (data["title"] if data["blocked"] else
                                "Превью выключено" if not self.cfg["show_preview"] else "Ожидаем кадр…")
        self.preview.update()
        self.snapshot.setEnabled(image is not None)
        text = ("Демо · без блокировки" if self.demo else "Без блокировки" if self.dry_run
                else "На паузе" if paused else data["title"] if data["blocked"] else
                "Запись лица" if recording else "Наблюдение" if data["count"] else "Нет образцов")
        self.badge.setText("●  " + text)
        self.restore.setText(" Развернуть · без блокировки" if self.dry_run else " Развернуть")
        self.register.setVisible(not recording and not data["count"])
        self.finish.setVisible(recording)
        self.finish.setEnabled(data["samples"] >= data["minimum"])
        self.cancel.setVisible(recording)
        self.pause.setVisible((not recording and bool(data["count"])) or paused)
        self.pause.setText("Возобновить защиту" if paused else "Режим презентации")
        self.samples.setText(f"Сохранено образцов лица: {data['count']}")
        self.replace.setEnabled(not recording)
        self.clear.setEnabled(bool(data["count"]) and not recording)
        self.replace.setText("Перезаписать лицо" if data["count"] else "Записать лицо")
        notice = ""
        if recording:
            notice = f"Запись  ·  {data['samples']} из {data['target']}    {data['tip']}"
        elif data["replay"] and not paused and not data["blocked"]:
            notice = f"{data['progress']}    {data['replay']}".strip()
        elif self.pages.currentIndex() and data["timer"] != "—":
            notice = f"{data['title']}  ·  До блокировки {data['timer']}"
        self.command.setText(notice)
        self.command.setVisible(bool(notice))

    def _allow(self, title):
        if not config.has_password(self.cfg):
            return True
        form = Password(self, title)
        if not form.exec():
            return False
        if config.verify_password(form.fields[0].text(), self.cfg["password_hash"]):
            return True
        self.notify("Неверный пароль")
        return False

    def confirm(self, title, text):
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(text)
        yes = box.addButton("Продолжить", QMessageBox.AcceptRole)
        cancel = box.addButton("Отмена", QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() == yes

    def _saved(self, cfg):
        self.cfg = cfg
        self.saving = False

    def _save_failed(self):
        self.saving = False

    def _save(self, updates):
        if self.failed or not self.monitor.isRunning():
            self.notify("Сохранение недоступно. Перезапустите GuardianLock.")
            return
        self.saving = True
        self.monitor.send("save", updates)

    def settings(self):
        if self._allow("Настройки"):
            form = Settings(self, self.cfg)
            if form.exec():
                self._save(form.updates)

    def enroll(self):
        if not self._allow("Запись владельца"):
            return
        self.navigate(0)
        text = "Смотрите прямо в камеру, затем медленно поверните голову. Будет записано до 15 образцов."
        if self.state.get("count"):
            text += "\n\nСтарая база будет заменена после записи. Сохранится резервная копия."
        if self.confirm("Запись владельца", text):
            self.monitor.send("start")

    def cancel_recording(self):
        if self._allow("Отмена записи") and self.confirm("Отмена записи", "Прервать запись без сохранения?"):
            self.monitor.send("cancel")

    def presentation(self):
        paused = self.state.get("paused", False)
        if paused or self._allow("Режим презентации"):
            self.monitor.send("presentation", not paused)

    def change_password(self):
        if self._allow("Изменение пароля"):
            form = Password(self, "Пароль приложения", change=True)
            if form.exec():
                value = form.fields[0].text()
                self._save({"password_hash":config.hash_password(value) if value else ""})

    def clear_database(self):
        if self._allow("Очистка базы") and self.confirm(
                "Очистка базы", "Удалить записанные лица? Защита останется включённой. "
                "До следующей блокировки потребуется заново записать владельца."):
            self.monitor.send("clear")

    def to_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.notify("Системный трей недоступен")
            return
        if self.tray is None:
            self.tray = QSystemTrayIcon(self.windowIcon(), self)
            self.tray.setToolTip("GuardianLock")
            self.menu = QMenu(self)
            self.menu.addAction("Открыть GuardianLock", self.restore_window)
            self.menu.addAction("Выход", self.quit_from_tray)
            self.tray.setContextMenu(self.menu)
            self.tray.activated.connect(self._activate)
        self.tray.show()
        if self.tray.isVisible():
            self.hide()

    def _activate(self, reason):
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self.restore_window()

    def restore_window(self):
        self.show()
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def quit_from_tray(self):
        self.restore_window()
        self.close()

    def _failed(self, message):
        self.failed = True
        self.saving = False
        self.refresh.stop()
        self.clock.stop()
        if self.closing:
            return
        self.restore_window()
        self.navigate(0)
        self.badge.setText("Наблюдение остановлено")
        self.status.setText("Ошибка")
        self.tip.setText(message)
        self.gauge.set_state("waiting", None)
        self.preview.image = None
        self.preview.message = "Наблюдение остановлено"
        self.preview.update()
        for control in (self.snapshot, self.replace, self.clear, self.password, self.register,
                        self.finish, self.cancel, self.pause):
            control.setEnabled(False)
        self.command.setText("Наблюдение остановлено. Перезапустите GuardianLock.")
        self.command.show()
        get().error(message)

    def _stopped(self):
        if self.closing:
            self.close()
        elif not self.failed:
            self._failed("Наблюдение завершено")

    def closeEvent(self, event):
        if not self.closing:
            if self.authorizing or (self.saving and self.monitor.isRunning()):
                event.ignore()
                return
            self.authorizing = True
            try:
                if not self._allow("Выход из GuardianLock"):
                    event.ignore()
                    return
            finally:
                self.authorizing = False
            self.closing = True
            get().removeHandler(self.events)
            self.refresh.stop()
            self.clock.stop()
            if self.tray:
                self.tray.hide()
            self.monitor.requestInterruption()
        if self.monitor.isRunning():
            event.ignore()
            self.setEnabled(False)
            self.badge.setText("Завершение…")
            return
        event.accept()


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    qt = QApplication.instance() or QApplication(["GuardianLock"])
    qt.setStyle("Fusion")
    qt.setStyleSheet(STYLE)
    demo = "--demo" in args
    sandbox = TemporaryDirectory() if demo else None
    base = Path(sandbox.name) if demo else None
    cfg = config.normalize({"camera_source": "demo"}) if demo else config.load()
    setup(LOGS / "guardian.log", to_file=not demo and cfg.get("log_to_file", True))
    win = Window(cfg, demo=demo, dry_run=demo or "--dry-run" in args, base=base)
    win.show()
    try:
        return qt.exec()
    finally:
        win.monitor.requestInterruption()
        win.monitor.wait()
        if sandbox:
            sandbox.cleanup()
