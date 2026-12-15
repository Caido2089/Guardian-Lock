"""Проверка команд поворота и привязки результата к распознанному лицу."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from guardian.app import GuardianApp
from guardian.config import normalize
from guardian.detector import Face
from guardian.replay import ReplayCheck


def landmarks(yaw: float) -> np.ndarray:
    return np.array([[180, 160], [240, 160], [210 + 60 * yaw, 185],
                     [188, 208], [232, 208]], dtype=np.float32)


class ReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.choice = self.enterContext(patch("guardian.replay.secrets.choice",
                                              side_effect=[-1, 1, -1] * 4))

    def test_motion_in_another_direction_does_not_pass(self) -> None:
        check = ReplayCheck(True)
        self.assertFalse(check.observe(7, landmarks(0), 0.0))
        check.observe(7, landmarks(0), 0.4)
        check.observe(7, landmarks(0), 0.8)
        self.assertIn("правому плечу", check.prompt)
        self.assertFalse(check.observe(7, landmarks(0.35), 1.2))
        self.assertIsNone(check.track_id)

    def test_static_face_and_expired_sequence_do_not_pass(self) -> None:
        check = ReplayCheck(True)
        for step in range(55):
            self.assertFalse(check.observe(1, landmarks(0), step * 0.4))
        self.assertEqual(self.choice.call_count, 6)

    def test_app_requires_full_challenge_and_discards_it_when_face_leaves(self) -> None:
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg = normalize({"camera_source": "demo", "required_hits": 1,
                         "liveness_replay_protection": True, "lock_after_seconds": 30})
        app = GuardianApp(cfg, dry_run=True, base_dir=base)
        self.assertTrue(app.replay.enabled)
        self.enterContext(patch.object(type(app.detector), "backend", new="YuNet"))
        self.enterContext(patch.object(app.db, "compatible", return_value=True))
        self.enterContext(patch.object(app.db, "match", return_value=(0.96, 0)))
        self.enterContext(patch("guardian.app.facemod.describe_face", return_value=np.ones(128)))
        passive = self.enterContext(patch.object(app.liveness, "verdict", return_value=(True, {})))
        clock = self.enterContext(patch("guardian.app.time.monotonic", return_value=100.0))
        detect = self.enterContext(patch.object(app.detector, "detect"))
        frame = np.random.default_rng(42).integers(50, 180, size=(480, 640, 3), dtype=np.uint8)
        frame[:240] //= 2

        def scan(pose: float) -> None:
            detect.return_value = [Face(125, 100, 175, 200, landmarks=landmarks(pose))]
            app.scan(frame)
            clock.return_value += 0.4

        scan(0)
        self.assertIn("прямо", app.replay_notice)
        for pose in (0.0, -0.35, 0.0, 0.35, 0.0, -0.35, 0.0):
            self.assertFalse(app.owner_visible)
            scan(pose)
            scan(pose)
        passive.assert_called_once()
        self.assertTrue(app.owner_visible)
        self.assertFalse(app.replay_notice)

        detect.return_value = []
        app.scan(frame)
        self.assertFalse(app.owner_visible)
        scan(0)
        self.assertIn("прямо", app.replay_notice)
        self.assertFalse(app.owner_visible)


if __name__ == "__main__":
    unittest.main()
