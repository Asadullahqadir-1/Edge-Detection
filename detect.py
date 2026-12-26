"""Usage: python detect.py photo.jpg [more pictures or folders] [--out results] [--clean 5]

Saves one picture for each photo, with the original and the edges from three methods side by side."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

import edges

TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
SIZE = 640  # of the longest side of each part


def smaller(image: np.ndarray) -> np.ndarray:
    scale = SIZE / max(image.shape[:2])
    return image if scale >= 1 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def part(image: np.ndarray, title: str) -> np.ndarray:
    """The picture with a white bar and its title on top."""
    colour = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    colour = cv2.copyMakeBorder(colour, 40, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return cv2.putText(colour, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)


def sheet(image: np.ndarray, clean: int = 0) -> np.ndarray:
    image = smaller(image)
    cleaned = edges.denoise(image, clean)
    parts = [part(image, "Original")] + [part(method(cleaned), name) for name, method in edges.METHODS.items()]
    return np.hstack(parts)


def pictures(names: list[str]) -> list[Path]:
    """The files as they are, and the pictures inside folders."""
    found = []
    for path in map(Path, names):
        found += sorted(p for p in path.iterdir() if p.suffix.lower() in TYPES) if path.is_dir() else [path]
    return found


def save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode(".png", image)[1].tobytes())


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description="Compare three ways to find edges.")
    parser.add_argument("pictures", nargs="+", help="pictures, or folders with pictures")
    parser.add_argument("--out", type=Path, default=Path("results"), help="folder for the results")
    parser.add_argument("--clean", type=int, default=0, choices=range(11), metavar="0-10", help="remove noise first, for grainy photos")
    args = parser.parse_args(arguments)
    failed = 0
    for path in pictures(args.pictures):
        try:
            result = sheet(edges.read(path), args.clean)
        except ValueError as e:  # one bad file must not stop the others
            print(f"Skipped: {e}", file=sys.stderr)
            failed += 1
            continue
        # The type stays in the name, so that a.jpg and a.png do not replace each other
        output = args.out / f"{path.name}-edges.png"
        save(output, result)
        print(f"Saved {output}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
