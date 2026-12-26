import cv2
import pytest

import edges
from make_samples import FOLDER, SAMPLES


@pytest.mark.parametrize("name", SAMPLES)
def test_the_saved_samples_are_the_drawn_ones(name):
    saved, drawn = edges.read(FOLDER / name), SAMPLES[name]()
    assert saved.shape == drawn.shape
    assert cv2.absdiff(saved, drawn).mean() < 6  # JPEG changes the colours a little
