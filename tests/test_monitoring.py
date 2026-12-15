"""Потеря кадров и повторная блокировка с имитацией сеанса Windows."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from guardian.app import GuardianApp
from guardian.camera import Camera
from guardian.config import normalize


class MonitoringTests(unittest.TestCase):
    def setUp(self) -> None:
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = normalize({"camera_source": "demo", "setup_complete": True})
        self.app = GuardianApp(cfg, base_dir=base)
        self.app.camera = Mock(sequence=0, error=None)
        self.app.camera.read.return_value = (False, None)
        self.app.locker = Mock(os_type="windows")
        self.app.locker.session_is_locked.return_value = False
        self.app.locker.lock.return_value = True
        self.scan = self.enterContext(patch.object(self.app, "_maybe_scan"))
        self.clock = self.enterContext(patch("guardian.app.time.monotonic", return_value=100.0))
        self.app.prepare()

    def step_at(self, seconds: float) -> None:
        self.clock.return_value = 100.0 + seconds
        self.app.step()

    def send_frame(self) -> None:
        self.app.camera.sequence += 1
        self.app.camera.read.return_value = (True, np.zeros((8, 8, 3), dtype=np.uint8))

    def test_short_camera_outage_recovers(self) -> None:
        self.send_frame()
        self.step_at(0.0)
        self.app.owner_visible = True
        self.step_at(2.0)
        self.assertTrue(self.app.camera_unavailable)
        self.assertFalse(self.app.owner_visible)
        self.send_frame()
        self.step_at(4.0)
        self.step_at(5.5)
        self.app.locker.lock.assert_not_called()
        self.assertEqual(self.scan.call_count, 2)

    def test_camera_loss_locks_again_after_unlock(self) -> None:
        self.send_frame()
        self.step_at(0.0)
        self.step_at(4.9)
        self.app.locker.lock.assert_not_called()
        self.step_at(5.0)
        self.assertTrue(self.app.lock_pending)
        self.assertEqual(self.app.stats["locks"], 0)

        self.app.locker.session_is_locked.return_value = True
        self.step_at(5.5)
        self.assertTrue(self.app.session_locked)
        self.assertEqual(self.app.stats["locks"], 1)
        self.send_frame()
        self.step_at(18.0)
        self.assertEqual(self.scan.call_count, 1)
        self.app.locker.lock.assert_called_once()

        self.app.locker.session_is_locked.return_value = False
        self.step_at(19.0)
        self.assertFalse(self.app.session_locked)
        self.assertTrue(self.app._running.is_set())
        self.assertEqual(self.scan.call_count, 1)  # кадр, полученный в закрытом сеансе, отброшен
        self.send_frame()
        self.step_at(20.0)
        self.assertEqual(self.scan.call_count, 2)
        self.step_at(24.9)
        self.app.locker.lock.assert_called_once()
        self.step_at(25.0)
        self.assertEqual(self.app.locker.lock.call_count, 2)
        self.app.locker.session_is_locked.return_value = True
        self.step_at(25.5)
        self.assertEqual(self.app.stats["locks"], 2)

    def test_no_lock_during_setup_or_presentation(self) -> None:
        self.app.cfg["setup_complete"] = False
        self.step_at(7.0)
        self.app.locker.lock.assert_not_called()
        self.app.cfg["setup_complete"] = True
        self.app.set_presentation_mode(True)
        self.step_at(15.0)
        self.app.locker.lock.assert_not_called()
        self.app.set_presentation_mode(False)
        self.step_at(19.9)
        self.app.locker.lock.assert_not_called()
        self.step_at(20.0)
        self.app.locker.lock.assert_called_once()

    def test_failed_or_unconfirmed_request_retries(self) -> None:
        self.app.locker.lock.side_effect = [False, True, True]
        self.step_at(5.0)
        self.assertFalse(self.app.lock_pending)
        self.step_at(7.0)
        self.app.locker.lock.assert_called_once()
        self.step_at(8.0)
        self.assertTrue(self.app.lock_pending)
        self.step_at(8.5)
        self.step_at(10.5)
        self.assertEqual(self.app.locker.lock.call_count, 2)
        self.step_at(11.0)
        self.assertEqual(self.app.locker.lock.call_count, 3)
        self.assertEqual(self.app.stats["locks"], 0)

    def test_unlock_allows_time_to_repair_missing_database(self) -> None:
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        self.app.locker.session_is_locked.return_value = True
        self.step_at(0.0)
        self.app.locker.session_is_locked.return_value = False
        self.step_at(1.0)
        self.app._check_absence(time.time(), frame)
        self.app.locker.lock.assert_not_called()
        self.clock.return_value += self.app.cfg["lock_after_seconds"]
        self.app._check_absence(time.time(), frame)
        self.app.locker.lock.assert_called_once()


class CameraTests(unittest.TestCase):
    def test_reopens_device_after_read_failures(self) -> None:
        disconnected = Mock()
        disconnected.read.return_value = (False, None)
        restored = Mock()
        restored.read.return_value = (True, np.zeros((8, 8, 3), dtype=np.uint8))
        camera = Camera()
        with patch("guardian.camera._open_capture", side_effect=[disconnected, restored]):
            camera.open()
            try:
                deadline = time.monotonic() + 6.0
                while camera.sequence == 0 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertGreater(camera.sequence, 0)
                self.assertTrue(camera.read()[0])
            finally:
                camera.close()
        disconnected.release.assert_called_once()
        restored.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
