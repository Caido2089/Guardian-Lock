"""Install the two OpenCV Zoo weights used by GuardianLock."""
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / "data" / "models"
BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
MODELS = {
    "face_detection_yunet/face_detection_yunet_2023mar.onnx":
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "face_recognition_sface/face_recognition_sface_2021dec.onnx":
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
}


def install(source, digest):
    dest = ROOT / Path(source).name
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Unexpected SHA-256. Move aside before retrying: {dest}")
        print("Verified", dest.name)
        return
    print("Downloading", dest.name)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        temp = Path(folder) / dest.name
        with urlopen(f"{BASE}/{source}", timeout=60) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Download failed SHA-256 check: {dest.name}")
        temp.replace(dest)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    for path, sha in MODELS.items():
        install(path, sha)
