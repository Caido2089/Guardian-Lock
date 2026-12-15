"""Offline diagnostic for the frozen executable. Uses an isolated demo profile."""
from pathlib import Path
from tempfile import TemporaryDirectory


def check():
    import pystray._win32
    from .app import GuardianApp
    from .config import normalize
    from .gui import GuardianWindow
    from .face import backend_name

    with TemporaryDirectory() as tmp:
        cfg = normalize({"camera_source": "demo", "log_to_file": False})
        app = GuardianApp(cfg, dry_run=True, demo=True, base_dir=Path(tmp))
        window = GuardianWindow(app, cfg)
        window.root.withdraw()
        try:
            window.root.after(3200, window.root.quit)
            window.run()
            return 0 if (window._brand_icon and window._video_item and app.stats["frames"]
                         and window._guide_step == 1 and backend_name() == "SFace") else 2
        finally:
            window._on_close()
