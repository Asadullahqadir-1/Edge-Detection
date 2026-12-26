"""Runs the code of the notebook, with a stand-in for the upload button of Google Colab."""
import json
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).parent


def test_the_notebook_works_with_a_file_of_any_name(tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    (tmp_path / "my own photo.jpg").write_bytes((HERE / "samples" / "road.jpg").read_bytes())
    monkeypatch.chdir(tmp_path)
    files = types.SimpleNamespace(upload=lambda: {"my own photo.jpg": b""})
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", types.SimpleNamespace(files=files))
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(len(plt.gcf().axes)) or plt.close("all"))

    names = {}
    for cell in json.loads((HERE / "Edge_Detection.ipynb").read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), names)
    assert shown == [4] * 5
