import cv2
import numpy as np

import detect


def test_a_folder_is_compared_and_bad_files_are_skipped(tmp_path, capsys):
    photos = tmp_path / "photos"
    photos.mkdir()
    cv2.imwrite(str(photos / "wide.jpg"), np.full((500, 2000, 3), 80, np.uint8))
    cv2.imwrite(str(photos / "wide.png"), np.full((40, 30, 3), 80, np.uint8))
    (photos / "broken.png").write_text("x")
    (photos / "notes.txt").write_text("x")
    out = tmp_path / "out"

    assert detect.main([str(photos), "--out", str(out)]) == 1
    assert sorted(p.name for p in out.iterdir()) == ["wide.jpg-edges.png", "wide.png-edges.png"]
    assert "broken.png" in capsys.readouterr().err
    # Four parts next to each other, each made smaller but never larger
    assert cv2.imread(str(out / "wide.jpg-edges.png")).shape == (160 + 46, 4 * (640 + 12), 3)
    assert cv2.imread(str(out / "wide.png-edges.png")).shape == (40 + 46, 4 * (30 + 12), 3)
