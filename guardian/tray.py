"""Windows tray callbacks communicate with Tk only through a queue."""
from pathlib import Path
from queue import SimpleQueue
from threading import Thread


class Tray:
    def __init__(self):
        self.events = SimpleQueue()
        self.icon = None
        self.closed = False

    def start(self):
        Thread(target=self._run, daemon=True, name="GuardianTray").start()

    def _run(self):
        try:
            import pystray
            from PIL import Image

            def send(action):
                return lambda icon, item: self.events.put(action)

            menu = pystray.Menu(
                pystray.MenuItem("Открыть GuardianLock", send("show"), default=True),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Выйти", send("quit")),
            )
            with Image.open(Path(__file__).resolve().parents[1] / "assets/guardian.png") as image:
                self.icon = pystray.Icon("GuardianLock", image.copy(), "GuardianLock", menu)
            self.icon.run(self._ready)
        except Exception as exc:
            self.events.put(str(exc))
        finally:
            self.events.put("stopped")

    def _ready(self, icon):
        try:
            icon.visible = True
            if self.closed:
                icon.stop()
            else:
                self.events.put("ready")
        except Exception as exc:
            self.events.put(str(exc))
            icon.stop()

    def stop(self):
        self.closed = True
        if self.icon:
            self.icon.stop()
