"""Download one patient's MRI scan and prepare it the way the model was trained."""

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from skimage.exposure import rescale_intensity
from skimage.transform import resize

DATASET = "Ehsan-rmz/lgg-mri-segmentation-research"
VERSION = "abb4b77652eb70734d4bbb5634726e01af05185b"
SITE = "https://huggingface.co"
FOLDER = Path("data/scans")
SIZE = 256


@dataclass(frozen=True)
class Scan:
    patient: str
    ready: np.ndarray  # slices x 256 x 256 x 3, normalised for the model
    picture: np.ndarray  # slices x 256 x 256, 0 to 1, to look at
    doctor: np.ndarray  # slices x 256 x 256, where the hand-drawn mask is


def get(url: str) -> requests.Response:
    reply = requests.get(url, timeout=60)
    reply.raise_for_status()
    return reply


def unseen_patients() -> list[str]:
    """The 10 patients the model's authors held back, so it has never trained on them. Same draw as their code."""
    listing = FOLDER / "patients.txt"
    if not listing.exists():
        rows = get(f"{SITE}/api/datasets/{DATASET}/tree/{VERSION}/data").json()
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text("\n".join(sorted(Path(r["path"]).name for r in rows if r["type"] == "directory")))
    return random.Random(42).sample(listing.read_text().split(), k=10)


def download(patient: str) -> Path:
    folder = FOLDER / patient
    if (folder / "done").exists():
        return folder
    print(f"Downloading {patient} (about 14 MB)")
    folder.mkdir(parents=True, exist_ok=True)
    rows = get(f"{SITE}/api/datasets/{DATASET}/tree/{VERSION}/data/{patient}").json()

    def fetch(path: str) -> None:
        (folder / Path(path).name).write_bytes(get(f"{SITE}/datasets/{DATASET}/resolve/{VERSION}/{path}").content)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, (r["path"] for r in rows if r["path"].endswith(".tif"))))
    (folder / "done").touch()
    return folder


def read(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """All slices from the bottom of the head to the top, and the masks drawn by hand."""
    slices = sorted((p for p in folder.glob("*.tif") if "mask" not in p.name), key=lambda p: int(p.stem.split("_")[-1]))
    if len(slices) < 3:
        raise SystemExit(f"No scan found in {folder}")
    masks = [p.with_name(f"{p.stem}_mask.tif") for p in slices]
    volume = np.stack([np.array(Image.open(p)) for p in slices])[1:-1]
    return volume, np.stack([np.array(Image.open(p).convert("L")) for p in masks])[1:-1]


def crop(volume: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cut away the empty space around the head, then pad back to a square."""
    volume = np.where(volume < volume.max() * 0.1, 0, volume)
    z, y, x = (np.flatnonzero(volume.any(axis=other)) for other in ((1, 2, 3), (0, 2, 3), (0, 1, 3)))
    box = tuple(slice(a.min(), a.max() + 1) for a in (z, y, x))
    volume, mask = volume[box], mask[box]
    side = max(volume.shape[1:3])
    spare = [((side - n) // 2, side - n - (side - n) // 2) for n in volume.shape[1:3]]
    return np.pad(volume, [(0, 0), *spare, (0, 0)]), np.pad(mask, [(0, 0), *spare])


def normalise(volume: np.ndarray) -> np.ndarray:
    volume = rescale_intensity(volume, in_range=tuple(np.percentile(volume, (10, 99))), out_range=(0.0, 1.0))
    return (volume - volume.mean((0, 1, 2))) / (volume.std((0, 1, 2)) + 1e-8)


def prepare(patient: str) -> Scan:
    volume, mask = crop(*read(download(patient)))
    count = len(volume)
    volume = resize(volume, (count, SIZE, SIZE, 3), order=2, mode="constant", anti_aliasing=False)
    mask = resize(mask, (count, SIZE, SIZE), order=0, mode="constant", anti_aliasing=False) > 0
    picture = volume[..., 1] / np.percentile(volume[..., 1], 99.7)
    return Scan(patient, normalise(volume).astype(np.float32), picture.clip(0, 1).astype(np.float32), mask)


def load(patient: str) -> Scan:
    """Preparing a scan takes a while, so the result is kept for next time."""
    kept = FOLDER / patient / "prepared.npz"
    if kept.exists():
        saved = np.load(kept)
        return Scan(patient, saved["ready"].astype(np.float32), saved["picture"].astype(np.float32), saved["doctor"])
    scan = prepare(patient)
    np.savez(kept, ready=scan.ready.astype(np.float16), picture=scan.picture.astype(np.float16), doctor=scan.doctor)
    return scan
