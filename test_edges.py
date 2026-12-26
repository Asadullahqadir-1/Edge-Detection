import cv2
import numpy as np
import pytest

import edges


@pytest.fixture
def square():
    """A white square on black, from 30 to 69."""
    image = np.zeros((100, 100, 3), np.uint8)
    image[30:70, 30:70] = 255
    return image


@pytest.mark.parametrize("method", edges.METHODS.values(), ids=list(edges.METHODS))
def test_edges_are_found_only_at_the_border(method, square):
    found = method(square)
    assert found.dtype == np.uint8 and found.shape == (100, 100)
    assert found[28:32, 50].max() > 100 and found[50, 68:72].max() > 100  # corners are even stronger
    assert found[50, 50] == 0 and found[5, 5] == 0


@pytest.mark.parametrize("method", edges.METHODS.values(), ids=list(edges.METHODS))
def test_a_plain_picture_has_no_edges(method):
    assert not method(np.full((20, 20), 90, np.uint8)).any()


def test_dark_and_light_lines_count_the_same():
    """A black line on white must be as clear as a white line on black."""
    line = np.zeros((50, 50), np.uint8)
    line[25] = 255
    assert np.array_equal(edges.laplacian(line), edges.laplacian(255 - line))


def test_pictures_with_urdu_names_can_be_read(tmp_path, square):
    path = tmp_path / "\u062a\u0635\u0648\u06cc\u0631.png"
    path.write_bytes(cv2.imencode(".png", square)[1].tobytes())
    assert np.array_equal(edges.read(path), square)


def test_files_that_are_not_pictures_are_explained(tmp_path):
    (tmp_path / "a.png").write_text("hello")
    (tmp_path / "empty.png").touch()
    for name, message in (("a.png", "not a picture"), ("empty.png", "not a picture"), ("b.png", "no file")):
        with pytest.raises(ValueError, match=message):
            edges.read(tmp_path / name)


def test_canny_adapts_to_a_dark_photo(square):
    dark = np.where(square > 0, 60, 40).astype(np.uint8)
    dark = cv2.GaussianBlur(dark, (3, 3), 0)
    assert not cv2.Canny(edges.gray(dark), 100, 200).any()  # the fixed numbers of the notebook find nothing
    assert edges.canny(dark)[27:33, 50].any() and not edges.canny(dark)[40:60, 40:60].any()


def test_noise_is_removed_and_the_square_stays(square):
    noise = np.random.default_rng(1).normal(0, 15, square.shape)
    noisy = np.clip(square * 0.6 + 50 + noise, 0, 255).astype(np.uint8)
    inside = np.s_[38:62, 38:62]
    before, after = (np.count_nonzero(edges.canny(p, high=60)[inside]) for p in (noisy, edges.denoise(noisy, 8)))
    assert before > 20 and after == 0
    assert edges.canny(edges.denoise(noisy, 8))[27:33, 40:60].any(axis=0).all()
