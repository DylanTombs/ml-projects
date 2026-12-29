import numpy as np
import pytest

from brain_scan import model, scans
from brain_scan.__main__ import surface


def test_weights_load_and_answer_between_0_and_1():
    sure = model.find_tumour(model.load(), np.zeros((2, 64, 64, 3), np.float32))
    assert sure.shape == (2, 64, 64) and 0 <= sure.min() <= sure.max() <= 1


def test_overlap():
    a, b = np.zeros((4, 4), bool), np.zeros((4, 4), bool)
    assert model.overlap(a, b) == 1
    a[:2], b[1:3] = True, True
    assert model.overlap(a, b) == pytest.approx(0.5)


def test_crop_makes_a_square_and_keeps_the_mask_lined_up():
    volume, mask = np.zeros((5, 40, 60, 3)), np.zeros((5, 40, 60))
    volume[1:4, 10:20, 5:45], mask[2, 12:15, 10:20] = 200, 255
    small, marked = scans.crop(volume, mask)
    assert small.shape == (3, 40, 40, 3) and marked.sum() == mask.sum()
    assert small[marked > 0].min() == 200


def test_surface_of_nothing_is_empty():
    assert len(surface(np.zeros((4, 8, 8)), 0.5)) == 0
    solid = np.zeros((6, 8, 8))
    solid[2:4, 2:6, 2:6] = 1
    assert surface(solid, 0.5).shape[1:] == (3, 3)


def test_bad_folder(tmp_path):
    with pytest.raises(SystemExit):
        scans.read(tmp_path)


def test_only_the_biggest_area_is_kept():
    found = np.zeros((4, 10, 10), bool)
    found[0, 0, 0], found[1:3, 5:8, 5:8] = True, True
    assert model.biggest_area(found).sum() == 18
    assert not model.biggest_area(np.zeros((2, 4, 4), bool)).any()
