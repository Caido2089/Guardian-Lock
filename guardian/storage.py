"""User files live outside the installation and the temporary PyInstaller bundle."""
import os
from pathlib import Path
import shutil
import tempfile

HOME = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local/share") / "GuardianLock"
DATA = HOME / "data"
LOGS = HOME / "logs"


def migrate(source: Path, target: Path = DATA) -> bool:
    """Publish a complete profile once. Never mix profiles or revive a deleted database."""
    if target.exists() or not (source / "settings.json").is_file():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "data"
        staged.mkdir()
        for name in ("settings.json", "faces.npz"):
            original = source / name
            if original.is_file():
                shutil.copyfile(original, staged / name)
        try:
            staged.rename(target)
        except FileExistsError:
            return False
    return True
