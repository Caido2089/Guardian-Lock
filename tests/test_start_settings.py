import runpy
import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guardian import config
from guardian.gui import GuardianWindow, _SettingsDialog


from guardian.storage import migrate

class TestSettings(unittest.TestCase):
    def test_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            target = source / "profile/data"
            (source / "settings.json").write_text("{}")
            (source / "faces.npz").write_bytes(b"sample")
            (source / "extra").write_text("extra")
            self.assertTrue(migrate(source, target))
            self.assertEqual((target / "faces.npz").read_bytes(), b"sample")
            self.assertFalse((target / "extra").exists())
            (target / "faces.npz").unlink()
            (target / "settings.json").write_text("updated")
            self.assertFalse(migrate(source, target))
            self.assertFalse((target / "faces.npz").exists())
            self.assertEqual((target / "settings.json").read_text(), "updated")

    def test_numeric_fields(self):
        for key, title in _SettingsDialog.FIELDS:
            lo, hi = config.numeric_range(key)
            for value in (lo, hi, config.DEFAULTS[key]):
                self.assertEqual(config.parse_number(key, str(value)), value, title)
            for bad in ("", "nan", "inf", "abc", str(lo - 1), str(hi + 1)):
                with self.assertRaises(ValueError):
                    config.parse_number(key, bad)
        self.assertEqual(config.parse_number("scan_interval", "0,7"), 0.7)
        self.assertEqual(config.normalize({"scan_interval": float("nan")})["scan_interval"],
                         config.DEFAULTS["scan_interval"])

    @patch("guardian.gui.messagebox.showerror")
    def test_invalid_input_is_atomic(self, error):
        dialog = object.__new__(_SettingsDialog)
        dialog.cfg = config.DEFAULTS.copy()
        dialog.entries = {key: Mock() for key, _ in dialog.FIELDS}
        for key, entry in dialog.entries.items():
            entry.get.return_value = str(dialog.cfg[key])
        dialog.entries["lock_after_seconds"].get.return_value = "123"
        dialog.entries["required_hits"].get.return_value = "2.5"
        dialog.top, dialog.strict, dialog.bools = Mock(), Mock(), {}
        dialog._save()
        error.assert_called_once()
        dialog.top.destroy.assert_not_called()
        self.assertEqual(dialog.cfg, config.DEFAULTS)
        dialog.entries["required_hits"].get.return_value = "2"
        dialog._save()
        self.assertEqual(dialog.result["lock_after_seconds"], 123)
        dialog.top.destroy.assert_called_once()

    @patch("guardian.gui.messagebox.showerror")
    @patch("guardian.gui.cfgmod.save")
    @patch("guardian.gui._SettingsDialog")
    def test_apply_after_save(self, dialog, save, error):
        window = Mock()
        window.cfg = config.DEFAULTS.copy()
        changed = dict(window.cfg, required_hits=17)
        dialog.return_value.show.return_value = changed
        save.side_effect = OSError("read only")
        GuardianWindow._settings(window)
        error.assert_called_once()
        window.app.apply_config.assert_not_called()
        self.assertEqual(window.cfg, config.DEFAULTS)
        save.side_effect = None
        GuardianWindow._settings(window)
        save.assert_called_with(changed, window.app.base_dir)
        window.app.apply_config.assert_called_once_with(changed)
        self.assertEqual(window.cfg, changed)

    def test_launcher(self):
        start = runpy.run_path(str(ROOT / "GuardianStart.pyw"))
        self.assertEqual(start["find_project"](), ROOT)
        gui = runpy.run_path(str(ROOT / "GuardianGUI.pyw"))
        with patch.object(sys, "platform", "win32"), patch.object(sys, "prefix", "external"), \
                patch.object(sys, "executable", "pythonw.exe"), patch.object(Path, "is_file", return_value=True), \
                patch.object(sys, "argv", ["GuardianGUI.pyw", "--demo", "--dry-run"]), \
                patch("subprocess.Popen") as launch:
            self.assertEqual(gui["main"](), 0)
            launch.assert_called_once_with([str(ROOT / ".venv/Scripts/pythonw.exe"),
                                            str(ROOT / "GuardianGUI.pyw"), "--demo", "--dry-run"], cwd=ROOT)


if __name__ == "__main__":
    unittest.main()
