"""Exercise actual Qt widgets, a temporary profile and the synthetic camera."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QEventLoop, QTimer, Qt
from PySide6.QtWidgets import QApplication
from guardian import config
from guardian.logging_setup import setup, get
from guardian.qt_gui import Window, STYLE
from guardian.qt_dialogs import Settings


def pump(ms=70):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


class TestQt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication(["test"])
        cls.qt.setQuitOnLastWindowClosed(False)
        cls.qt.setStyle("Fusion")
        cls.qt.setStyleSheet(STYLE)
        setup(None)

    def until(self, condition, timeout=10):
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            pump()
        self.assertTrue(condition())

    def test_window(self):
        errors = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                sys, "excepthook", lambda cls, exc, tb: errors.append(repr(exc))):
            cfg = config.normalize({"camera_source":"demo", "show_preview":True, "scan_interval":0.3})
            win = Window(cfg, True, True, Path(tmp))
            win.setAttribute(Qt.WA_DontShowOnScreen)
            try:
                win.show()
                self.until(lambda: win.preview.image is not None)
                self.assertFalse(win.grab().isNull())
                win.resize(940, 640)
                win.tabs[1].click()
                get().warning("Тест фильтра")
                win.search.setText("фильтра")
                win.important.setChecked(True)
                self.until(lambda: win.log.count() == 1)
                before = win.state["stats"]["frames"]
                win.tabs[2].click()
                self.assertEqual(win.pages.currentIndex(), 2)
                win.mini.click()
                self.until(lambda: win.state["stats"]["frames"] > before)
                self.assertTrue(win.compact)
                self.assertLess(win.width(), 450)
                self.assertTrue(win.camera.isHidden())
                win.restore.click()
                win.fullscreen()
                self.assertTrue(win.isFullScreen())
                win.escape()
                self.assertFalse(win.isFullScreen())
                win.metric_select.setCurrentIndex(1)
                self.assertEqual(win.plot.metric_index, 2)
                with patch.object(win, "confirm", return_value=True):
                    win.register.click()
                    self.until(lambda: win.finish.isEnabled() and win.state["recording"])
                    win.finish.click()
                    self.until(lambda: win.state["count"] >= 3)
                self.assertTrue((Path(tmp)/"data"/"faces.npz").exists())
                win.pause.click()
                self.until(lambda: win.state["paused"])
                win.pause.click()
                self.until(lambda: not win.state["paused"])
                form = Settings(win, win.cfg)
                form.setAttribute(Qt.WA_DontShowOnScreen)
                form.edits["required_hits"].setText("1.5")
                form.accept()
                self.assertFalse(form.error.isHidden())
                form.edits["required_hits"].setText("3")
                form.accept()
                win._save(form.updates)
                self.until(lambda: not win.saving)
                self.assertEqual(config.load(Path(tmp))["required_hits"],3)
                win._save({"password_hash":config.hash_password("sample")})
                self.until(lambda: not win.saving)
                with patch("guardian.qt_gui.Password") as dialog:
                    dialog.return_value.exec.return_value = True
                    field = dialog.return_value.fields[0]
                    field.text.return_value = "wrong"
                    win.close()
                    self.assertFalse(win.closing)
                    field.text.return_value = "sample"
                    win.exit_button.click()
                    self.until(lambda: not win.isVisible() and not win.monitor.isRunning())
                self.assertTrue(win.plot.history)
                self.assertFalse(errors, errors)
            finally:
                win.monitor.requestInterruption()
                win.monitor.wait()
                win.refresh.stop()
                win.clock.stop()
                get().removeHandler(win.events)
                win.deleteLater()
                pump()


if __name__ == "__main__":
    unittest.main()
