"""GUI: окно, такт цикла, регистрация, журнал, закрытие (без показа окна пользователю)."""

from __future__ import annotations

import sys
import tempfile
import time
import tkinter
from unittest.mock import patch
from queue import SimpleQueue
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging

from guardian import config as cfgmod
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

    if not tkinter.TkVersion:
        print("tkinter недоступен — пропуск")
        return 0

    from guardian.gui import GuardianWindow

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        cfg = cfgmod.normalize({
            "camera_source": "demo", "show_preview": True, "scan_interval": 0.15,
            "liveness_enabled": False, "required_hits": 2, "lock_after_seconds": 3600,
            "recognition_threshold": 0.40, "log_to_file": False,
        })
        cfgmod.save(cfg, base)
        app = GuardianApp(cfg, dry_run=True, demo=True, base_dir=base)
        app.db.path = base / "data" / "faces.npz"

        win = GuardianWindow(app, cfg)
        # A withdrawn Tk window skips painting and cannot catch slow tiled backgrounds.
        screen = win.root.winfo_vrootwidth() + 200
        win.root.geometry(f"1120x735+{screen}+100")
        errors = []
        win.root.report_callback_exception = lambda kind, value, tb: errors.append(str(value))
        started = time.monotonic()
        win.root.after(500, win.root.quit)
        win.root.mainloop()
        elapsed = time.monotonic() - started
        check("отрисовка окна не задерживает таймер на несколько секунд",
              elapsed < 3, f"{elapsed:.2f} с")
        with patch("guardian.gui.autostart.status", return_value=False):
            win._profile_popup()
            win.root.after(180, win.root.quit)
            win.root.mainloop()
            check("профиль открывается", win._profile.winfo_exists() == 1)
            check("профиль не захватывает мышь", win.root.grab_current() is None)
            win.tabs[1].event_generate("<ButtonPress-1>", x=5, y=5)
            win.tabs[1].event_generate("<ButtonRelease-1>", x=5, y=5)
            check("один клик закрывает профиль и переключает вкладку", win._profile is None and win._page == 1)
            win._tab(0)
            win._profile_popup()
            win._escape()
            check("Esc закрывает профиль", win._profile is None)
        win.root.geometry(f"880x660+{screen}+100")
        win.root.update_idletasks()
        check("индикатор помещается при изменении размера",
              win.seal.winfo_height() >= win.seal.size)
        win.root.withdraw()
        check("окно создано", win.root.winfo_exists() == 1)
        check("элементы интерфейса", hasattr(win, "video") and hasattr(win, "log_box"))

        for _ in range(12):
            win.root.update()
            time.sleep(0.06)
        check("кадры обрабатываются", app.stats["frames"] > 3, f"frames={app.stats['frames']}")
        check("кадр нарисован", win._video_item is not None)
        check("таймер видим", win.timer_label.winfo_manager() == "pack")
        check("журнал рассчитан на семь строк", int(win.log_box.cget("height")) == 7)

        check("мастер первого запуска", win._guide_step == 1)
        win._advance()
        check("проверка камеры", win._guide_step == 2)
        check("статистика сеанса", win.metrics["time"].cget("text") != "—")
        win.tabs[1].invoke()
        check("журнал открыт", win.events_page.winfo_manager() == "pack" and not win.camera_page.winfo_manager())
        win.important.set(True)
        win._filter_log()
        check("фильтр журнала", win.log_box.tag_cget("INFO", "elide") == "1"
              and not win.log_box.tag_cget("WARNING", "elide"))
        win.important.set(False)
        win._filter_log()
        win.tabs[0].invoke()
        check("возврат к камере сохраняет шаг мастера", win._guide_step == 2
              and win.camera_page.winfo_manager() == "pack")
        with patch("guardian.gui.Tray") as tray:
            events = tray.return_value.events = SimpleQueue()
            win._to_tray()
            check("до готовности трея окно не скрывается", not win._hidden)
            events.put("ready")
            win.root.after(175, win.root.quit)
            win.root.mainloop()
            check("сворачивание в трей", win._hidden)
            events.put("show")
            events.put("stopped")
            with patch.object(win.root, "deiconify") as restore:
                win.root.after(260, win.root.quit)
                win.root.mainloop()
                check("возврат из трея", restore.called and not win._hidden)
        win._advance()
        deadline = time.time() + 12
        while time.time() < deadline and app._mode != "monitor":
            win.root.update()
            time.sleep(0.05)
        check("регистрация через GUI", app.db.count > 0, f"{app.db.count} образцов")
        win._update_info()
        check("мастер завершил запись", win._guide_step == 3)
        win._advance()
        check("возврат к журналу", win._guide_step == 0)

        # кнопка досрочного завершения: во время записи она должна быть видна
        app.request_mode("register")
        win.root.update()
        win._update_info()
        check("кнопка «Закончить сейчас» показана", win._reg_buttons_shown)
        deadline = time.time() + 8
        while time.time() < deadline and len(app._collect_vectors) < 3:
            win.root.update()
            time.sleep(0.05)
        win._finish_registration()
        win.root.update()
        check("досрочное завершение из GUI", app._mode == "monitor" and app.db.count >= 3,
              f"{app.db.count} образцов")
        check("кнопка «Закончить сейчас» скрыта", not win._reg_buttons_shown)

        win._update_info()
        check("панель статуса обновилась", win.info_vars["db"].get() != "—", win.info_vars["db"].get())

        cfg["show_preview"] = False
        app.replay.enabled = True
        app.replay.observe(1, None, time.monotonic())
        win._update_info()
        check("задание видно при выключенном превью",
              win.command_panel.winfo_manager() == "pack"
              and "Посмотрите прямо" in win.command_text.cget("text"))
        app.owner_visible = True
        app.last_liveness = True
        app.replay.reset()
        app.replay.track_id = 1
        win._update_info()
        check("результат отображается крупным текстом",
              "пройдена" in win.command_text.cget("text"))
        app.owner_visible = False
        app.replay.reset()
        app.replay.enabled = False
        win._update_info()
        check("панель скрывается без задания", not win.command_panel.winfo_manager())

        win._push_message("INFO", "тестовая строка")
        win.log_box.configure(state="normal")
        content = win.log_box.get("1.0", "end")
        win.log_box.configure(state="disabled")
        check("журнал вместо консоли", "тестовая строка" in content)

        # настройки: сохранение на диск (в тесте — во временную папку)
        cfg["lock_after_seconds"] = 120
        cfgmod.save(cfg, base)
        reloaded = cfgmod.load(base)
        check("настройки сохраняются", reloaded["lock_after_seconds"] == 120)

        check("нет ошибок обработчиков Tk", not errors, str(errors))
        with patch.object(win, "_check_password", return_value=False):
            win.root.tk.call(win.root.protocol("WM_DELETE_WINDOW"))
            check("отмена выхода оставляет программу открытой", not win._closing)
        win.exit_button.invoke()
        check("кнопка выхода останавливает программу", win._closing and not app._running.is_set())

    print(f"\nИтог: {'все проверки пройдены' if failures == 0 else str(failures) + ' ошибок'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
