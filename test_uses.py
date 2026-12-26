import cv2
import numpy as np
import pytest

import edges
import uses
from make_samples import COINS, FOLDER


def sample(name):
    return edges.read(FOLDER / name)


def test_both_lanes_are_found_where_they_were_drawn():
    left, right = (uses.lanes(sample("road.jpg"))[side] for side in ("left", "right"))
    assert left[0] == pytest.approx(95, abs=20) and right[0] == pytest.approx(708, abs=20)
    # Higher up, the lines come closer to each other
    assert 0 < right[2] - left[2] < (right[0] - left[0]) / 2


def test_an_empty_picture_has_no_lanes():
    plain = np.full((480, 800, 3), 90, np.uint8)
    assert uses.lanes(plain) == {}
    assert "no lane" in uses.draw_lanes(plain)[1]


def test_results_are_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    uses.main(["lanes", str(FOLDER / "road.jpg")])
    assert cv2.imread("results/road.jpg-lanes.png").shape == (480, 800, 3)
    assert "left, right" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no file"):
        uses.main(["lanes", "missing.jpg"])
    with pytest.raises(SystemExit, match="Usage"):
        uses.main(["fly", "road.jpg"])


def test_the_corners_of_the_paper_are_found():
    corners = uses.paper_corners(sample("paper.jpg"))
    assert np.abs(corners - [(230, 40), (590, 110), (500, 560), (120, 470)]).max() < 6


def test_the_scanned_paper_is_straight():
    page, _ = uses.scan(sample("paper.jpg"))
    # Paper up to the border: without the turn, the brown table would show in the corners
    corners = [page[y, x].min() for y in (8, -8) for x in (8, -8)]
    assert min(corners) > 200


def test_a_photo_without_paper_is_explained():
    with pytest.raises(ValueError, match="darker table"):
        uses.scan(np.full((300, 300, 3), 120, np.uint8))


def test_every_coin_is_counted_once():
    found = uses.things(sample("coins.jpg"))
    assert len(found) == len(COINS)
    for x, y, _ in COINS:
        assert sum(cv2.pointPolygonTest(outline, (x, y), False) > 0 for outline in found) == 1
    assert uses.count(np.full((200, 200, 3), 90, np.uint8))[1] == "Counted 0"
