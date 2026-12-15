"""Графический интерфейс GuardianLock (tkinter) — без консольного окна.

Всё управление в одном окне: видеопревью, статус, проверка живости,
журнал сообщений (вместо cmd) и настройки на русском языке.
"""

from __future__ import annotations

import logging
import math
import queue
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from threading import Thread

from . import preferences, prompts as messagebox
from typing import Any

import cv2
from PIL import Image, ImageTk

from . import autostart, config as cfgmod
from . import ui
from .app import GuardianApp
from .logging_setup import get
from .paths import LOG_DIR
from .tray import Tray

from .dashboard import Seal, card, theme, symbol
from .palette import (BG, BG_PANEL, BG_INPUT, EDGE, FG, FG_DIM, ACCENT, CANVAS,
                      NOTICE, ALERT, PENDING)


class _QueueHandler(logging.Handler):
    """Логи -> очередь -> текстовое поле окна (вместо консоли)."""

    def __init__(self, log_queue: queue.Queue[tuple[str, str]]):
        super().__init__()
        self.log_queue = log_queue
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.log_queue.put((record.levelname, self.format(record)))
        except Exception:  # noqa: BLE001 - логирование не должно ломать приложение
            pass


class GuardianWindow:
    def __init__(self, app: GuardianApp, cfg: dict[str, Any]):
        self.app = app
        self.cfg = cfg
        self.log = get()
        self.log_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        handler = _QueueHandler(self.log_queue)
        self.log.addHandler(handler)

        self.root = tk.Tk()
        self.root.title("GuardianLock 3.0  •  Контроль присутствия")
        icon_path = Path(__file__).resolve().parent.parent / "assets" / "guardian.ico"
        self._brand_icon: ImageTk.PhotoImage | None = None
        try:
            with Image.open(icon_path) as icon:
                self._brand_icon = ImageTk.PhotoImage(
                    icon.resize((42, 42), Image.Resampling.LANCZOS), master=self.root
                )
        except (OSError, tk.TclError):
            pass
        if self._brand_icon is not None:
            try:
                self.root.iconbitmap(str(icon_path))
            except tk.TclError:
                self.root.iconphoto(True, self._brand_icon)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.minsize(880, 660)
        width = min(1230, self.root.winfo_screenwidth() - 48)
        height = min(840, self.root.winfo_screenheight() - 88)
        self.root.geometry(f"{width}x{height}")
        self._started_at = time.monotonic()
        self._stats_second = -1
        self._tray = None
        self._tray_ready = False
        self._hidden = False
        self._guide_step = 0

        self._photo: ImageTk.PhotoImage | None = None
        self._video_item: int | None = None
        self._last_draw = 0.0
        self._timer_active = None
        self._closing = False
        self._info_cache: dict[str, str] = {}
        self._status_cache: tuple[str, str] = ("", "")
        self._hint_cache: tuple[str, str] = ("", "")
        self._command_cache: tuple[str, str, str] | None = None
        self._command_wrap = 0
        self._reg_buttons_shown = False

        self._build_layout()
        self._start()

    # ------------------------------------------------------------ интерфейс
    def _build_layout(self) -> None:
        theme(self.root)
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=22, pady=(17, 16))
        if self._brand_icon:
            tk.Label(header, image=self._brand_icon, bg=BG, bd=0).pack(side="left", padx=(0, 9))
        tk.Label(header, text="GuardianLock", bg=BG, fg=FG,
                 font=("Segoe UI", -23, "bold")).pack(side="left", padx=(0, 22))
        self.tabs = []
        for index, name in enumerate(("Камера", "Журнал")):
            button = ttk.Button(header, text=name, command=lambda i=index: self._tab(i))
            button.pack(side="left", padx=2)
            self.tabs.append(button)
        self.autostart_var = tk.BooleanVar(value=False)
        self._autostart_busy = False
        self._profile = None
        self.exit_button = ttk.Button(header, text="Выход", command=self._on_close)
        self.exit_button.pack(side="right", padx=(6, 0))
        self.root.bind("<ButtonPress-1>", self._dismiss_profile, add="+")
        self.root.bind("<Unmap>", self._window_changed, add="+")
        self.root.bind("<Configure>", self._window_changed, add="+")
        self.root.bind("<Escape>", self._escape)
        self.root.bind("<F11>", self._fullscreen)
        self.profile_button = ttk.Button(header, text="Профиль  ▾", command=self._profile_popup)
        self.profile_button.pack(side="right")
        ttk.Button(header, text="Настройки", style="Quiet.TButton",
                   command=self._settings).pack(side="right", padx=4)
        self.tray_button = ttk.Button(header, text="В трей", style="Quiet.TButton", command=self._to_tray)
        if sys.platform == "win32":
            self.tray_button.pack(side="right")
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=22, pady=(0, 12))
        self.info_vars = {key: tk.StringVar(value="—") for key in
                          ("liveness", "db", "timer", "fps", "camera")}
        side = tk.Frame(body, bg=BG, width=326)
        side.pack(side="right", fill="y", padx=(16, 0))
        side.pack_propagate(False)
        side_card, info = card(side, 19)
        side_card.pack(fill="both", expand=True)
        heading = tk.Frame(info, bg=BG_PANEL)
        heading.pack(fill="x")
        tk.Label(heading, text="СОСТОЯНИЕ ЗАЩИТЫ", bg=BG_PANEL, fg=FG_DIM,
                 font=("Segoe UI", -12, "bold")).pack(side="left")
        if self.app.dry_run:
            tk.Label(heading, text="Без блокировки", fg=PENDING, bg=BG_PANEL,
                     font=("Segoe UI", -12)).pack(side="right")
        buttons = tk.Frame(info, bg=BG_PANEL)
        buttons.pack(side="bottom", fill="x", pady=(10, 0))
        self.register_btn = ttk.Button(buttons, text="Записать владельца", style="Accent.TButton",
                                       command=self._register)
        self.register_btn.pack(fill="x", pady=(1, 6))
        self.finish_btn = ttk.Button(buttons, text="Закончить сейчас", style="Accent.TButton",
                                     command=self._finish_registration)
        self.cancel_btn = ttk.Button(buttons, text="Отменить запись", style="Danger.TButton",
                                     command=self._cancel_registration)
        self.present_btn = ttk.Button(buttons, text="Режим презентации", command=self._toggle_presentation)
        self.present_btn.pack(fill="x")
        rows = tk.Frame(info, bg=BG_PANEL)
        rows.pack(side="bottom", fill="x")
        for key, title, icon in (("timer", "До блокировки", 0xE916),
                                 ("liveness", "Проверка живости", 0xE9D9), ("db", "Образцы лица", 0xE77B)):
            tk.Frame(rows, bg=EDGE, height=1).pack(fill="x")
            row = tk.Frame(rows, bg=BG_PANEL)
            row.pack(fill="x", pady=7)
            symbol(row, icon, 16, FG_DIM).pack(side="left", padx=(1, 8))
            tk.Label(row, text=title, bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", -14)).pack(side="left")
            value = tk.Label(row, textvariable=self.info_vars[key], bg=BG_PANEL, fg=FG,
                             font=("Segoe UI", -14, "bold"))
            value.pack(side="right")
            if key == "timer":
                self.timer_label = value
        hero = tk.Frame(info, bg=BG_PANEL)
        hero.pack(fill="both", expand=True)
        self.hint = tk.Label(hero, bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", -14),
                             justify="center", wraplength=278)
        self.hint.pack(side="bottom", fill="x", pady=(4, 12))
        self.status_label = tk.Label(hero, text="Запуск…", bg=BG_PANEL, fg=FG,
                                     font=("Segoe UI", -21, "bold"), wraplength=282)
        self.status_label.pack(side="bottom", fill="x")
        self.seal = Seal(hero)
        self.seal.pack(expand=True, fill="y")
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        stats, strip = card(left, 12)
        stats.pack(side="bottom", fill="x", pady=(14, 0))
        self.metrics = {}
        for col, (key, title, icon) in enumerate((("time", "Сеанс", 0xE917), ("scans", "Проверки", 0xE8FE),
                                                  ("frames", "Кадры", 0xE8B9), ("locks", "Блокировки", 0xE72E))):
            strip.columnconfigure(col, weight=1, uniform="stats")
            box = tk.Frame(strip, bg=BG_PANEL)
            box.grid(row=0, column=col, sticky="ew", padx=4, pady=3)
            label = tk.Frame(box, bg=BG_PANEL)
            label.pack(anchor="w")
            symbol(label, icon, 14).pack(side="left", padx=(0, 5))
            tk.Label(label, text=title, bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", -13)).pack(side="left")
            self.metrics[key] = tk.Label(box, text="—", bg=BG_PANEL, fg=FG, font=("Segoe UI", -19, "bold"))
            self.metrics[key].pack(anchor="w")
        self.preview_panes = tk.Frame(left, bg=BG)
        self.preview_panes.pack(fill="both", expand=True)
        self.command_panel = tk.Frame(left, bg=BG_PANEL, padx=14, pady=8)
        self.command_progress = tk.Label(self.command_panel, bg=BG_PANEL, fg=FG_DIM,
                                         font=("Segoe UI", -13, "bold"), anchor="w")
        self.command_progress.pack(fill="x")
        self.command_text = tk.Label(self.command_panel, bg=BG_PANEL, fg=FG,
                                     font=("Segoe UI", -22, "bold"), anchor="w", justify="left")
        self.command_text.pack(fill="x")
        self.command_text.bind("<Configure>", self._wrap_command)
        self.camera_page, camera = card(self.preview_panes)
        self.events_page, events = card(self.preview_panes)
        event_header = tk.Frame(events, bg=BG_PANEL)
        event_header.pack(fill="x", pady=(0, 12))
        tk.Label(event_header, text="Журнал событий", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", -19, "bold")).pack(side="left")
        self.important = tk.BooleanVar(value=False)
        tk.Checkbutton(event_header, text="Только важные", variable=self.important,
                       bg=BG_PANEL, fg=FG_DIM, activebackground=BG_PANEL, activeforeground=FG,
                       selectcolor=BG_INPUT, command=self._filter_log, font=("Segoe UI", -14)).pack(side="right")
        log_frame = tk.Frame(events, bg=BG_PANEL)
        log_frame.pack(fill="both", expand=True)
        self.log_box = tk.Text(log_frame, bg=BG_PANEL, fg=FG, insertbackground=FG, bd=0,
                               padx=3, pady=3, font=("Segoe UI", -15), wrap="word", height=7,
                               spacing3=9, state="disabled", highlightthickness=0)
        scroll = ttk.Scrollbar(log_frame, command=self.log_box.yview)
        scroll.pack(side="right", fill="y")
        self.log_box.pack(side="left", fill="both", expand=True)
        self.log_box.configure(yscrollcommand=scroll.set)
        self._paint_tags()
        video_header = tk.Frame(camera, bg=BG_PANEL)
        video_header.pack(fill="x", pady=(0, 10))
        symbol(video_header, 0xE714, 20).pack(side="left", padx=(2, 8))
        tk.Label(video_header, textvariable=self.info_vars["camera"], bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", -17, "bold")).pack(side="left")
        self.snapshot_btn = ttk.Button(video_header, text="Снимок", command=self._snapshot)
        self.snapshot_btn.pack(side="right")
        tk.Label(video_header, textvariable=self.info_vars["fps"], bg=BG_PANEL, fg=FG_DIM,
                 font=("Segoe UI", -13)).pack(side="right", padx=12)
        self.video = tk.Canvas(camera, bg=CANVAS, highlightthickness=0)
        self.video.pack(fill="both", expand=True)
        self.video_hint = self.video.create_text(0, 0, fill=FG_DIM, font=("Segoe UI", -15))
        self._resize_job = None
        self.video.bind("<Configure>", self._on_resize)
        self._tab(0)
        self.feedback = tk.Label(self.root, text="Инициализация…", bg=BG, fg=FG_DIM,
                                 font=("Segoe UI", -13), anchor="w")
        self.feedback.pack(side="bottom", fill="x", padx=24, pady=(0, 12), before=header)
        self.guide = tk.Frame(camera, bg=BG_PANEL, padx=4, pady=6)
        self.guide_action = ttk.Button(self.guide, style="Accent.TButton", command=self._advance)
        self.guide_action.pack(side="right", padx=(10, 0))
        self.guide_title = tk.Label(self.guide, bg=BG_PANEL, fg=ACCENT,
                                    font=("Segoe UI", 11, "bold"), anchor="w")
        self.guide_title.pack(fill="x", pady=(4, 3))
        self.guide_note = tk.Label(self.guide, bg=BG_PANEL, fg=FG, justify="left",
                                   anchor="w", font=("Segoe UI", 10))
        self.guide_note.pack(fill="x")
        self.guide_note.bind("<Configure>", self._wrap_guide)
        ttk.Button(self.guide, text="К журналу", command=lambda: self._tab(1)).pack(anchor="w", pady=6)

    def _close_profile(self):
        if self._profile is not None:
            self._profile.destroy()
            self._profile = None

    def _dismiss_profile(self, event):
        if self._profile is None or event.widget is self.profile_button:
            return
        widget = event.widget
        while widget is not None:
            if widget is self._profile:
                return
            widget = widget.master
        self._close_profile()

    def _window_changed(self, event):
        if event.widget is self.root:
            self._close_profile()

    def _fullscreen(self, event=None):
        self._close_profile()
        self.root.attributes("-fullscreen", not self.root.attributes("-fullscreen"))
        return "break"

    def _escape(self, event=None):
        if self._profile is not None:
            self._close_profile()
        elif self.root.attributes("-fullscreen"):
            self.root.attributes("-fullscreen", False)
        return "break"

    def _profile_popup(self):
        if self._profile is not None:
            self._close_profile()
            return
        # A child frame leaves the native Windows title bar and keyboard available.
        panel = self._profile = tk.Frame(self.root, bg=BG_PANEL, padx=10, pady=10,
                                         highlightthickness=1, highlightbackground=EDGE)

        def invoke(action):
            self._close_profile()
            action()

        for text, action in (("Изменить пароль", self._set_password),
                             ("Очистить базу лиц…", self._reset_db), ("Выход", self._on_close)):
            ttk.Button(panel, text=text, style="Small.TButton",
                       command=lambda f=action: invoke(f)).pack(fill="x")
        self._autostart_check = tk.Checkbutton(
            panel, text="Запускать при входе в Windows", state="disabled", variable=self.autostart_var,
            command=self._toggle_autostart, bg=BG_PANEL, fg=FG, disabledforeground=FG_DIM,
            activebackground=BG_INPUT, activeforeground=FG, selectcolor=BG_INPUT, font=("Segoe UI", -14))
        self._autostart_check.pack(fill="x", pady=6)
        panel.place(in_=self.profile_button, relx=1, rely=1, y=4, anchor="ne")
        panel.lift()
        self._autostart_task(None)

    def _autostart_task(self, enabled):
        # schtasks can wait for up to 30 seconds. Access Tk only in the main loop.
        if self._autostart_busy:
            return
        self._autostart_busy = True
        self._autostart_check.configure(state="disabled")
        results = queue.SimpleQueue()

        def run():
            try:
                if enabled is None:
                    results.put((autostart.status(), True, ""))
                else:
                    ok, message = autostart.install() if enabled else autostart.remove()
                    results.put((enabled if ok else autostart.status(), ok, message))
            except Exception as exc:
                results.put((None, False, str(exc)))

        def poll():
            if results.empty():
                self.root.after(80, poll)
                return
            self._autostart_busy = False
            state, ok, message = results.get()
            if state is not None:
                self.autostart_var.set(state)
                if self._autostart_check.winfo_exists():
                    self._autostart_check.configure(state="normal")
            if message:
                self._push_message("INFO" if ok else "WARNING", message)

        Thread(target=run, daemon=True, name="autostart-status").start()
        self.root.after(80, poll)

    def _tab(self, index):
        self._page = index
        for i, page in enumerate((self.camera_page, self.events_page)):
            self.tabs[i].configure(style="Chosen.TButton" if index == i else "Quiet.TButton")
            if i != index:
                page.pack_forget()
        (self.camera_page, self.events_page)[index].pack(fill="both", expand=True)
        if index == 0:
            self._redraw()
        else:
            self.log_box.see("end")

    def _filter_log(self):
        for tag in ("INFO", "DEBUG"):
            self.log_box.tag_configure(tag, elide=self.important.get())
        self.log_box.see("end")

    def _guide(self, step):
        self._guide_step = step
        if not step:
            self.guide.pack_forget()
            return
        title, note, action = {
            1: ("1 / 3    Проверьте камеру", "Убедитесь, что лицо видно целиком. Включите свет перед собой.", "Далее"),
            2: ("2 / 3    Запишите лицо", "Смотрите прямо, затем медленно поверните голову. Образцы сохранятся на этом ПК.", "Начать запись"),
            3: ("3 / 3    Наблюдение включено", "Образцы сохранены. В настройках можно изменить время до блокировки.", "Готово"),
        }[step]
        self.guide_title.configure(text=title)
        self.guide_note.configure(text=note)
        self.guide_action.configure(text=action)
        self.guide.pack(side="bottom", fill="x", before=self.video)
        self.guide.lift()

    def _advance(self):
        if self._guide_step == 1:
            if getattr(self, "_frame", None) is None or self.app.camera_unavailable:
                self.guide_note.configure(text="Нет кадра. Подключите камеру и повторите проверку.")
                return
            self._guide(2)
        elif self._guide_step == 2:
            self._register()
        else:
            self._guide(0)

    def _to_tray(self):
        if self._tray_ready:
            self._hidden = True
            self.root.withdraw()
        elif self._tray is None:
            self._tray = Tray()
            self.tray_button.state(["disabled"])
            self._tray.start()
            self.root.after(80, self._poll_tray)

    def _poll_tray(self):
        if self._closing or not self._tray:
            return
        while not self._tray.events.empty():
            event = self._tray.events.get()
            if event == "ready":
                self._tray_ready = True
                self.tray_button.state(["!disabled"])
                self._to_tray()
            elif event in ("show", "quit", "stopped"):
                self._hidden = False
                self.root.deiconify()
                self.root.lift()
                self._redraw()
                if event == "quit":
                    self._on_close()
                    if self._closing:
                        return
                elif event == "stopped":
                    self._tray = None
                    self._tray_ready = False
                    self.tray_button.state(["!disabled"])
                    return
            else:
                self._push_message("ERROR", f"Трей недоступен. {event}")
        self.root.after(120, self._poll_tray)

    def _update_stats(self):
        elapsed = int(time.monotonic() - self._started_at)
        if elapsed == self._stats_second:
            return
        self._stats_second = elapsed
        hours, rem = divmod(elapsed, 3600)
        self.metrics["time"].configure(text=f"{hours:02}:{rem // 60:02}:{rem % 60:02}")
        for key in ("scans", "frames", "locks"):
            self.metrics[key].configure(text=f"{self.app.stats[key]:,}".replace(",", " "))

    def _wrap_guide(self, event):
        width = max(140, event.width - 6)
        if self.guide_note.winfo_pixels(self.guide_note.cget("wraplength")) != width:
            self.guide_note.configure(wraplength=width)

    def _wrap_command(self, event: tk.Event) -> None:
        width = max(1, event.width - 6)
        if self._command_wrap != width:
            self._command_wrap = width
            self.command_text.configure(wraplength=width)

    def _show_command(self, text: str, progress: str, color: str) -> None:
        state = (text, progress, color)
        if state == self._command_cache:
            return
        self._command_cache = state
        if not text:
            self.command_panel.pack_forget()
            return
        self.command_progress.configure(text=progress)
        self.command_text.configure(text=text, fg=color)
        if not self.command_panel.winfo_manager():
            self.command_panel.pack(fill="x", pady=(0, 11), before=self.preview_panes)

    def _paint_tags(self) -> None:
        self.log_box.tag_config("INFO", foreground=FG)
        self.log_box.tag_config("WARNING", foreground=NOTICE)
        self.log_box.tag_config("ERROR", foreground=ALERT)
        self.log_box.tag_config("DEBUG", foreground=FG_DIM)

    # ------------------------------------------------------------ запуск
    def _start(self) -> None:
        self.app.prepare()
        if not self.app.db.initialized:
            self._push_message("INFO", "Для начала запишите лицо владельца.")
            if not self.cfg.get("setup_complete"):
                self._guide(1)
        self.root.after(10, self._tick)

    def _on_resize(self, event) -> None:
        if self._resize_job is None:
            self._resize_job = self.root.after(40, self._resize_preview)

    def _resize_preview(self):
        self._resize_job = None
        if not self._closing and not self._hidden and self._page == 0:
            self._redraw()

    # ------------------------------------------------------------ главный такт
    def _tick(self) -> None:
        if self._closing:
            return
        if not self.app._running.is_set():
            self._on_lock_shutdown()
            return
        try:
            previous_state = self._camera_state()
            frame = self.app.step()
            if self._camera_state() != previous_state:
                self._frame = None
                self._redraw()
            if frame is not None:
                self._frame = frame
                now = time.perf_counter()
                if not self._hidden and self._page == 0 and self.app.cfg.get("show_preview", True) and now - self._last_draw >= 0.12:
                    # превью ~8 кадр/с: для контроля присутствия этого достаточно,
                    # а на слабых ПК экономит заметную долю CPU
                    self._last_draw = now
                    self._redraw()
            self._update_info()
            self._drain_log()
        except Exception as exc:  # noqa: BLE001 - окно не должно падать из-за одного кадра
            self._push_message("ERROR", f"Сбой цикла: {exc}")
        # при записи владельца нужен более частый такт, иначе 15 образцов собираются долго
        fast = self.app._mode != "monitor"
        self.root.after(40 if fast else 100, self._tick)

    def _camera_state(self) -> str:
        if self.app.session_locked:
            return "Сеанс Windows заблокирован"
        if self.app.lock_pending:
            return "Windows блокирует сеанс"
        if self.app.camera_unavailable:
            return "Нет сигнала камеры"
        return ""

    def _redraw(self) -> None:
        state = self._camera_state()
        frame = getattr(self, "_frame", None)
        cw = self.video.winfo_width()
        ch = self.video.winfo_height()
        if state or frame is None or not self.app.cfg.get("show_preview", True):
            if self._video_item is not None:
                self.video.itemconfigure(self._video_item, state="hidden")
            message = state or ("Превью выключено" if not self.app.cfg.get("show_preview", True)
                                else "Ожидаем кадр камеры…")
            self.video.coords(self.video_hint, cw // 2, ch // 2)
            self.video.itemconfigure(self.video_hint, text=message, width=max(160, cw - 30))
            return
        self.video.itemconfigure(self.video_hint, text="")
        h, w = frame.shape[:2]
        scale = min(cw / w, ch / h)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        resized = ui.draw_preview(frame, size, [track.face for track in self.app.tracker if not track.misses],
                                  self.app._labels)
        image = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        if self._photo is None or self._photo.width() != size[0] or self._photo.height() != size[1]:
            self._photo = ImageTk.PhotoImage(image)
        else:
            # переиспользуем Tk-картинку: создание PhotoImage каждый кадр заметно дороже
            self._photo.paste(image)
        if self._video_item is None:
            self._video_item = self.video.create_image(cw // 2, ch // 2, image=self._photo)
        else:
            self.video.itemconfigure(self._video_item, image=self._photo, state="normal")
            self.video.coords(self._video_item, cw // 2, ch // 2)

    def _set(self, key: str, value: str) -> None:
        """Обновляем StringVar только при изменении: лишние вызовы Tk стоят CPU."""
        if self._info_cache.get(key) != value:
            self._info_cache[key] = value
            self.info_vars[key].set(value)

    def _update_info(self) -> None:
        self._update_stats()
        app = self.app
        camera_state = self._camera_state()
        left = None
        duration = float(app.cfg["lock_after_seconds"])
        message = ""
        command = progress = ""

        if app.session_locked or app.lock_pending:
            status, color = camera_state, NOTICE
            message = "Наблюдение продолжится после входа в сеанс."
        elif app.camera_unavailable:
            status, color = "Нет сигнала камеры", NOTICE
            duration = app.CAMERA_LOSS_TIMEOUT
            left = app.camera_lock_time_left(time.monotonic())
            message = "Проверьте подключение камеры. GuardianLock пытается восстановить сигнал."
        elif app._mode != "monitor":
            status, color = "Запись владельца", PENDING
            collected = len(app._collect_vectors)
            note = app._collect_note
            if not note:
                note = ("Можно закончить сейчас." if collected >= app.MIN_REGISTRATION
                        else "Смотрите в камеру и медленно поворачивайте голову.")
            message = f"Образцы: {collected} из {app._collect_target}. {note}"
        elif app.presentation_mode:
            status, color = "Режим презентации", PENDING
            message = "Автоматическая блокировка приостановлена."
        elif app.replay_notice:
            status, color = "Подтвердите присутствие", NOTICE
            command = app.replay_notice
            progress = app.replay.progress or "Проверка живости"
        elif app.owner_visible:
            status, color = "Владелец подтверждён", ACCENT
            if app.replay.enabled and app.last_liveness is True and app.replay.track_id is not None:
                command, progress = "Проверка живости пройдена", "Результат проверки"
        elif not app.db.initialized:
            status, color = "Нужна запись владельца", NOTICE
            message = ("Восстановите базу из резервной копии или запишите владельца заново."
                       if app.cfg.get("setup_complete") else "Нажмите «Записать владельца» для включения наблюдения.")
        elif app.too_dark:
            status, color = "В кадре слишком темно", NOTICE
            message = "Включите свет, чтобы камера могла распознать лицо."
        elif app.unknown_since is not None:
            status, color = "Чужое лицо в кадре", ALERT
        elif len(app.tracker):
            status, color = "Лицо проверяется", NOTICE
            if any(label == "LIVE" for label, _ in app._labels.values()):
                command, progress = "Слегка поверните голову", "Проверка живости"
        else:
            status, color = "Владелец вне кадра", FG_DIM

        if not camera_state and app._mode == "monitor" and not app.presentation_mode:
            if app.absence_since is not None:
                left = max(0.0, duration - (time.time() - app.absence_since))
            if app.unknown_since is not None and app.cfg["lock_on_unknown"]:
                grace = float(app.cfg["unknown_grace_seconds"])
                unknown_left = max(0.0, grace - (time.time() - app.unknown_since))
                if left is None or unknown_left < left:
                    left, duration = unknown_left, grace
        if self._status_cache != (status, color):
            self._status_cache = (status, color)
            self.status_label.configure(text=status, fg=color)
            self.seal.fit()
        if not message and status == "Владелец подтверждён":
            message = ("Проверка без блокировки компьютера." if app.dry_run
                       else "Автоматическая блокировка включена.")
        self._hint(message, color)
        self._show_command(command, progress, color)
        self._set("timer", f"{math.ceil(left)} с" if left is not None else "—")
        bar = round(left / duration * 100) if left is not None and duration > 0 else 0
        self.seal.paint(color, bar if left is not None else None)
        if self._timer_active != (left is not None):
            self._timer_active = left is not None
            self.timer_label.configure(fg=NOTICE if left is not None else FG)

        live = app.last_liveness
        if not app.cfg.get("liveness_enabled", True):
            self._set("liveness", "выключена")
        elif app.replay_notice:
            self._set("liveness", "ожидает ответа")
        elif live is None:
            self._set("liveness", "—")
        else:
            self._set("liveness", "пройдена" if live else "не пройдена")

        self._set("db", str(app.db.count))
        source = app.cfg["camera_source"]
        self._set("camera", f"Камера {source}" if isinstance(source, int) else ("Демо" if source == "demo" else "Видео"))
        self._set("fps", "—" if camera_state or not app.stats["frames"] else f"{app._fps.value:.0f} кадр/с")
        self._sync_registration_buttons()
        self._sync_presentation_button()

    def _hint(self, text: str, color: str) -> None:
        if self._hint_cache != (text, color):
            self._hint_cache = (text, color)
            self.hint.configure(text=text, fg=FG_DIM)
            self.seal.fit()

    # ------------------------------------------------------------ журнал
    def _drain_log(self) -> None:
        at_end = self.log_box.yview()[1] >= 0.999
        changed = False
        while True:
            try:
                level, message = self.log_queue.get_nowait()
            except queue.Empty:
                break
            self._push_message(level, message)
            changed = True
        if changed and at_end:
            self.log_box.see("end")

    def _push_message(self, level: str, message: str) -> None:
        prefix = {"ERROR": "Ошибка  •  ", "WARNING": "Внимание  •  "}.get(level, "")
        message = prefix + message
        self.feedback.configure(text="  ".join(message.splitlines()),
                                fg={"ERROR": ALERT, "WARNING": NOTICE}.get(level, FG_DIM))
        self.log_box.configure(state="normal")
        self.log_box.insert("end", message + "\n", level if level in ("INFO", "WARNING", "ERROR", "DEBUG") else "INFO")
        lines = int(self.log_box.index("end-1c").split(".")[0])
        if lines > 800:
            self.log_box.delete("1.0", "200.0")
        self.log_box.configure(state="disabled")

    # ------------------------------------------------------------ действия
    def _register(self) -> None:
        if self.app._mode != "monitor":
            self._push_message("WARNING", "Запись владельца уже идёт")
            return
        if not self._check_password("запись владельца"):
            return
        answer = self._guide_step == 2 or messagebox.askyesno(
            "Запись владельца",
            "Смотрите в камеру прямо и медленно поворачивайте голову.\n\n"
            f"Нужно до {15} образцов (минимум {self.app.MIN_REGISTRATION}). "
            "Закончить можно раньше кнопкой «Закончить сейчас».\n\n"
            "Текущая база заменится (старая сохранится в резервной копии).\n\n"
            "Продолжить?",
        )
        if not answer:
            return
        self._tab(0)
        self._guide(0)
        self.app.request_mode("register")
        self._sync_registration_buttons()
        self._push_message("INFO", "Регистрация началась: смотрите в камеру, поворачивайте голову медленно.")
        self.root.after(200, self._watch_registration)

    def _sync_registration_buttons(self) -> None:
        """Показываем «Закончить сейчас»/«Отменить» только во время записи."""
        active = self.app._mode != "monitor"
        if active == self._reg_buttons_shown:
            return
        self._reg_buttons_shown = active
        if active:
            self._first_recording = not self.app.db.initialized and not self.cfg.get("setup_complete")
            self._guide(0)
        elif getattr(self, "_first_recording", False):
            self._guide(3 if self.app.db.initialized else 1)
        if active:
            self.register_btn.pack_forget()
            self.finish_btn.pack(fill="x", pady=(1, 4), before=self.present_btn)
            self.cancel_btn.pack(fill="x", pady=(0, 4), before=self.present_btn)
        else:
            self.finish_btn.pack_forget()
            self.cancel_btn.pack_forget()
            self.register_btn.pack(fill="x", pady=(1, 4), before=self.present_btn)

    def _finish_registration(self) -> None:
        ok, message = self.app.finish_registration_early()
        if not ok:
            self._push_message("WARNING", message)
            messagebox.showwarning("Регистрация", message)
            return
        self._push_message("INFO", message)
        self._sync_registration_buttons()

    def _cancel_registration(self) -> None:
        if not self._check_password("отмена записи"):
            return
        if not messagebox.askyesno("Отменить запись",
                                   "Прервать запись владельца без сохранения?"):
            return
        self.app.cancel_registration()
        self._push_message("WARNING", "Запись владельца отменена.")
        self._sync_registration_buttons()

    def _watch_registration(self) -> None:
        if self._closing:
            return
        if self.app._mode == "monitor":
            if self.app.db.initialized:
                self._push_message("INFO", f"Образцов в базе: {self.app.db.count}")
            self._sync_registration_buttons()
            return
        self.root.after(200, self._watch_registration)

    def _snapshot(self) -> None:
        frame = getattr(self, "_frame", None)
        path = ui.save_capture(frame, LOG_DIR / "captures", self.cfg["captures_to_keep"])
        if path:
            self._push_message("INFO", f"Снимок сохранён: {path}")
        else:
            self._push_message("WARNING", "Снимок не сохранён")

    def _toggle_presentation(self) -> None:
        """Вкл/выкл режима презентации. Включать — только по паролю (он снимает защиту)."""
        if self.app.presentation_mode:
            self.app.set_presentation_mode(False)
            self._push_message("INFO", "Режим презентации выключен — защита возобновлена.")
            return
        if not self._check_password("включение режима презентации"):
            return
        self.app.set_presentation_mode(True)
        self._push_message("WARNING", "Режим презентации включён: блокировка приостановлена.")

    def _sync_presentation_button(self) -> None:
        text = "Режим презентации: ВКЛ" if self.app.presentation_mode else "Режим презентации"
        if self.present_btn.cget("text") != text:
            self.present_btn.configure(text=text)

    def _set_password(self) -> None:
        if cfgmod.has_password(self.cfg) and not self._check_password("смена пароля"):
            return
        dialog = _SetPasswordDialog(self.root)
        password = dialog.show()
        if password is None:
            return
        if password == "":
            self.cfg["password_hash"] = ""
            cfgmod.save(self.cfg)
            self._push_message("WARNING", "Пароль снят. Любой сможет остановить программу.")
            return
        self.cfg["password_hash"] = cfgmod.hash_password(password)
        cfgmod.save(self.cfg)
        self._push_message("INFO", "Пароль установлен. Выход и настройки теперь под паролем.")

    def _reset_db(self) -> None:
        if not self._check_password("очистка базы"):
            return
        if not messagebox.askyesno("Очистить базу лиц",
                                   "Удалить все записанные лица?\n\n"
                                   "Внимание: защита сразу включится. Если не записать владельца "
                                   "и не смотреть в камеру, компьютер заблокируется."):
            return
        backup = self.app.db.backup(LOG_DIR / "backup")
        self.app.db.clear()
        self.app.db.save()
        self.app.tracker.clear()
        self._push_message("WARNING", f"База очищена. Резервная копия: {backup.name if backup else 'нет'}")
        self._push_message("WARNING", "Защита включится сразу: запишите владельца, иначе ПК заблокируется.")

    def _toggle_autostart(self) -> None:
        self._autostart_task(self.autostart_var.get())

    def _check_password(self, action: str) -> bool:
        if not cfgmod.has_password(self.cfg):
            return True
        dialog = _PasswordDialog(self.root, action)
        password = dialog.show()
        if password is None:
            return False
        if cfgmod.verify_password(password, self.cfg["password_hash"]):
            return True
        messagebox.showerror("Пароль", "Неверный пароль")
        return False

    def _settings(self) -> None:
        if not self._check_password("настройки"):
            return
        dialog = _SettingsDialog(self.root, self.cfg)
        result = dialog.show()
        if result is None:
            return
        try:
            cfgmod.save(result, self.app.base_dir)
        except OSError as exc:
            messagebox.showerror("Настройки", f"Не удалось сохранить настройки. {exc}", parent=self.root)
            return
        self.cfg.update(result)
        self.app.apply_config(self.cfg)
        self._redraw()
        self._push_message("INFO", "Настройки сохранены и применены.")

    # ------------------------------------------------------------ закрытие
    def _on_lock_shutdown(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._tray:
            self._tray.stop()
        self._push_message("WARNING", "Guardian Lock заблокировал сеанс.")
        messagebox.showinfo("Guardian Lock",
                            "Guardian Lock заблокировал сеанс.\n"
                            "После разблокировки запустите Guardian Lock снова.")
        self.root.after(100, self.root.destroy)

    def _on_close(self) -> None:
        if self._closing:
            return
        self._close_profile()
        if not self._check_password("выход"):
            return
        self._closing = True
        self.root.withdraw()
        try:
            if self._tray:
                self._tray.stop()
        finally:
            try:
                self.app.shutdown(False)
            finally:
                self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


class _PasswordDialog:
    def __init__(self, parent: tk.Misc, action: str):
        self.parent = parent
        self.action = action
        self.result: str | None = None
        self.top = tk.Toplevel(parent)
        self.top.title("Требуется пароль")
        self.top.configure(bg=BG_PANEL)
        self.top.transient(parent)
        self.top.resizable(False, False)
        self.top.grab_set()
        tk.Label(self.top, text=f"Пароль для действия «{action}»", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 10)).pack(padx=18, pady=(16, 6))
        self.entry = tk.Entry(self.top, show="•", bg=BG_INPUT, fg=FG, insertbackground=FG,
                              bd=0, font=("Segoe UI", 11), width=26)
        self.entry.pack(padx=18, pady=6, ipady=5)
        self.entry.bind("<Return>", lambda _e: self._ok())
        row = tk.Frame(self.top, bg=BG_PANEL)
        row.pack(padx=18, pady=(6, 16), fill="x")
        ttk.Button(row, text="Отмена", command=self._cancel).pack(side="right", padx=4)
        ttk.Button(row, text="ОК", style="Accent.TButton", command=self._ok).pack(side="right")
        self.top.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width() - self.top.winfo_width()) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - self.top.winfo_height()) // 3
        self.top.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.entry.focus_set()

    def _ok(self) -> None:
        self.result = self.entry.get()
        self.top.destroy()

    def _cancel(self) -> None:
        self.result = None
        self.top.destroy()

    def show(self) -> str | None:
        self.parent.wait_window(self.top)
        return self.result


class _SetPasswordDialog:
    """Установка/смена пароля: два поля + подтверждение."""

    def __init__(self, parent: tk.Misc):
        self.parent = parent
        self.result: str | None = None
        self.top = tk.Toplevel(parent)
        self.top.title("Пароль")
        self.top.configure(bg=BG_PANEL)
        self.top.transient(parent)
        self.top.resizable(False, False)
        self.top.grab_set()
        tk.Label(self.top, text="Пароль защищает выход, настройки и запись.\n"
                                "Пустое поле — убрать пароль.",
                 bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 9),
                 justify="left").pack(padx=18, pady=(16, 6), anchor="w")
        tk.Label(self.top, text="Новый пароль", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 10)).pack(padx=18, anchor="w")
        self.entry = tk.Entry(self.top, show="•", bg=BG_INPUT, fg=FG, insertbackground=FG,
                              bd=0, font=("Segoe UI", 11), width=26)
        self.entry.pack(padx=18, pady=(2, 6), ipady=5)
        tk.Label(self.top, text="Повторите пароль", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 10)).pack(padx=18, anchor="w")
        self.confirm = tk.Entry(self.top, show="•", bg=BG_INPUT, fg=FG, insertbackground=FG,
                                bd=0, font=("Segoe UI", 11), width=26)
        self.confirm.pack(padx=18, pady=(2, 6), ipady=5)
        self.confirm.bind("<Return>", lambda _e: self._ok())
        row = tk.Frame(self.top, bg=BG_PANEL)
        row.pack(padx=18, pady=(6, 16), fill="x")
        ttk.Button(row, text="Отмена", command=self._cancel).pack(side="right", padx=4)
        ttk.Button(row, text="ОК", style="Accent.TButton", command=self._ok).pack(side="right")
        self.top.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width() - self.top.winfo_width()) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - self.top.winfo_height()) // 3
        self.top.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.entry.focus_set()

    def _ok(self) -> None:
        first = self.entry.get()
        second = self.confirm.get()
        if first != second:
            messagebox.showerror("Пароль", "Пароли не совпадают", parent=self.top)
            return
        self.result = first
        self.top.destroy()

    def _cancel(self) -> None:
        self.result = None
        self.top.destroy()

    def show(self) -> str | None:
        self.parent.wait_window(self.top)
        return self.result


class _SettingsDialog:
    FIELDS = preferences.FIELDS

    def __init__(self, parent: tk.Misc, cfg: dict[str, Any]):
        self.parent = parent
        self.cfg = cfg
        self.entries: dict[str, tk.Entry] = {}
        self.bools: dict[str, tk.BooleanVar] = {}
        self.strict = tk.StringVar(value=cfg["liveness_strictness"])
        self.top = tk.Toplevel(parent)
        self.top.title("Настройки Guardian Lock")
        self.top.configure(bg=BG_PANEL)
        self.top.transient(parent)
        self.top.grab_set()
        self.saved = False
        self.result: dict | None = None

        tk.Label(self.top, text="Настройки", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=18, pady=(14, 8))

        grid = tk.Frame(self.top, bg=BG_PANEL)
        grid.pack(fill="x", padx=18)
        for row, (key, title) in enumerate(self.FIELDS):
            tk.Label(grid, text=title, bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 9),
                     anchor="w").grid(row=row, column=0, sticky="w", pady=3, padx=(0, 12))
            entry = tk.Entry(grid, bg=BG_INPUT, fg=FG, insertbackground=FG, bd=0,
                             font=("Segoe UI", 10), width=12)
            entry.insert(0, str(cfg[key]))
            entry.grid(row=row, column=1, sticky="w", pady=3, ipady=3)
            self.entries[key] = entry

            lo, hi = cfgmod.numeric_range(key)
            tk.Label(grid, text=f"{lo:g}–{hi:g}", bg=BG_PANEL, fg=FG_DIM,
                     font=("Segoe UI", 9)).grid(row=row, column=2, sticky="w", padx=8)

        row = len(self.FIELDS)
        tk.Label(grid, text="Строгость проверки живости", bg=BG_PANEL, fg=FG_DIM,
                 font=("Segoe UI", 9), anchor="w").grid(row=row, column=0, sticky="w", pady=3)
        combo = ttk.Combobox(grid, values=["low", "medium", "high"], textvariable=self.strict,
                             width=10, state="readonly")
        combo.grid(row=row, column=1, sticky="w", pady=3)

        checks = tk.Frame(self.top, bg=BG_PANEL)
        checks.pack(fill="x", padx=18, pady=(10, 4))
        for key, title in preferences.CHECKS:
            var = tk.BooleanVar(value=bool(cfg.get(key)))
            self.bools[key] = var
            tk.Checkbutton(checks, text=title, variable=var, bg=BG_PANEL, fg=FG,
                           selectcolor=BG_INPUT, activebackground=BG_PANEL,
                           activeforeground=FG, font=("Segoe UI", 9), bd=0,
                           highlightthickness=0).pack(anchor="w")

        tk.Label(self.top, text="Настройки хранятся в локальном профиле Windows",
                 bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 8)).pack(anchor="w", padx=18, pady=(8, 0))
        row_btns = tk.Frame(self.top, bg=BG_PANEL)
        row_btns.pack(fill="x", padx=18, pady=14)
        ttk.Button(row_btns, text="Отмена", command=self._cancel).pack(side="right", padx=4)
        ttk.Button(row_btns, text="Сохранить", style="Accent.TButton",
                   command=self._save).pack(side="right")

    def _save(self) -> None:
        result = self.cfg.copy()
        for key, title in self.FIELDS:
            entry = self.entries[key]
            try:
                result[key] = cfgmod.parse_number(key, entry.get())
            except ValueError:
                lo, hi = cfgmod.numeric_range(key)
                kind = "целое число" if isinstance(cfgmod.DEFAULTS[key], int) else "число"
                messagebox.showerror("Настройки", f"«{title}» — введите {kind} от {lo:g} до {hi:g}.",
                                     parent=self.top)
                entry.focus_set()
                entry.selection_range(0, tk.END)
                return
        for key, var in self.bools.items():
            result[key] = bool(var.get())
        result["liveness_strictness"] = self.strict.get()
        self.result = result
        self.top.destroy()

    def _cancel(self) -> None:
        self.result = None
        self.top.destroy()

    def show(self) -> dict | None:
        self.top.update_idletasks()
        x = self.parent.winfo_rootx() + (self.parent.winfo_width() - self.top.winfo_width()) // 2
        y = self.parent.winfo_rooty() + 60
        self.top.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.parent.wait_window(self.top)
        return self.result


def main(argv: list[str] | None = None) -> int:
    """Запуск GUI. Консоли нет, поэтому stdout/stderr перенаправляем в файл."""
    from .config import load
    from .logging_setup import setup

    argv = list(sys.argv[1:] if argv is None else argv)
    demo = "--demo" in argv
    dry_run = "--dry-run" in argv

    cfg = load()
    setup(LOG_DIR / "guardian.log", to_file=bool(cfg.get("log_to_file", True)))
    app = GuardianApp(cfg, dry_run=dry_run, demo=demo)
    GuardianWindow(app, cfg).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
