"""python -m brain_scan: watch the model go through a brain scan slice by slice and outline the tumour."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import explore

from . import model, scans

HEAD_HEIGHT = 0.8  # the files don't say how thick each slice is, so the 3D height is a guess
SMALLER = 4
RED, GREEN = "#ff5a4a", "#5fe08a"


@dataclass(frozen=True)
class Settings:
    patient: int = explore.knob(7, 1, 10, "Patient")
    noise: float = explore.knob(0.0, 0.0, 2.0, "Noise added to the scan")
    blur: float = explore.knob(0.0, 0.0, 6.0, "Blur added to the scan")
    sure: float = explore.knob(0.5, 0.05, 0.95, "How sure it has to be")
    biggest: int = explore.knob(1, 0, 1, "Keep only the biggest area")


load_model = lru_cache(maxsize=1)(model.load)


@lru_cache(maxsize=3)
def open_scan(number: int) -> scans.Scan:
    return scans.load(scans.unseen_patients()[number - 1])


@lru_cache(maxsize=8)
def look(number: int, noise: float, blur: float) -> tuple[np.ndarray, np.ndarray]:
    """The scan after you've damaged it, and how sure the model is about every pixel."""
    scan = open_scan(number)
    rough = np.random.default_rng(0).normal(0, 1, scan.ready.shape).astype(np.float32)
    soften = lambda a: gaussian_filter(a, (0, blur, blur, 0)[: a.ndim]) if blur else a
    seen = soften(scan.ready + noise * rough)
    picture = soften(scan.picture + 0.25 * noise * rough[..., 1]).clip(0, 1)
    return picture, model.find_tumour(load_model(), seen)


def surface(solid: np.ndarray, level: float) -> np.ndarray:
    """Triangles around a 3D shape, as triangle x corner x (x, y, height)."""
    if solid.max() <= level:
        return np.zeros((0, 3, 3))
    padded = np.pad(solid, 1)
    points, corners, *_ = marching_cubes(padded, level)
    points = (points - 1) / np.array(solid.shape)
    return np.stack([points[:, 2], 1 - points[:, 1], points[:, 0] * HEAD_HEIGHT], axis=1)[corners]


class Scene:
    def __init__(self, figure, settings: Settings):
        scan = open_scan(settings.patient)
        self.picture, sure = look(settings.patient, round(settings.noise, 2), round(settings.blur, 1))
        marked, self.doctor = sure > settings.sure, scan.doctor
        self.found = model.biggest_area(marked) if settings.biggest else marked
        self.score = model.overlap(self.found, self.doctor)
        self.frames = 2 * len(self.picture)
        self.best_frame = 2 * int(self.found.sum((1, 2)).argmax())

        self.flat, self.solid = figure.add_subplot(1, 2, 1), figure.add_subplot(1, 2, 2, projection="3d")
        self.image = self.flat.imshow(self.picture[0], cmap="gray", vmin=0, vmax=1)
        self.flat.set(xticks=[], yticks=[])
        self.flat.set_xlabel("red: the model     green: a doctor", color="#b8bcc4")
        self.lines = []

        shrink = (slice(None), slice(None, None, SMALLER), slice(None, None, SMALLER))
        head = surface(gaussian_filter(scan.picture, (0.5, 3, 3))[shrink], 0.12)
        self.tumour = surface(gaussian_filter(self.found.astype(np.float32), (0.5, 1.5, 1.5))[shrink], 0.4)
        self.solid.add_collection3d(Poly3DCollection(head, facecolor="#9fb4d6", alpha=0.045))
        self.built = Poly3DCollection([], facecolor=RED, edgecolor="none")
        self.solid.add_collection3d(self.built)
        self.solid.set(xlim=(0.1, 0.9), ylim=(0.1, 0.9), zlim=(0, HEAD_HEIGHT))
        self.solid.set_box_aspect((1, 1, HEAD_HEIGHT / 0.8), zoom=1.35)
        self.solid.set_axis_off()

    def draw(self, frame: int) -> None:
        i = frame // 2
        self.image.set_data(self.picture[i])
        for line in self.lines:
            line.remove()
        self.lines = [
            self.flat.contour(mask[i], [0.5], colors=[colour], linewidths=width)
            for mask, colour, width in ((self.doctor, GREEN, 1.2), (self.found, RED, 2.2))
            if mask[i].any()
        ]
        self.flat.set_title(f"Slice {i + 1} of {len(self.picture)}")
        height = (i + 1) / len(self.picture) * HEAD_HEIGHT
        self.built.set_verts(self.tumour[self.tumour[:, :, 2].mean(1) <= height])
        self.solid.view_init(elev=14, azim=-70 + 0.9 * frame)
        self.solid.set_title(f"Matches the doctor's outline: {self.score:.0%}")


if __name__ == "__main__":
    explore.main(Scene, Settings, "Brain scan checker", __doc__)
