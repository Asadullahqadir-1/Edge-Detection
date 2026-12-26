"""Three classic ways to find edges in a picture."""
from pathlib import Path

import cv2
import numpy as np


def read(path) -> np.ndarray:
    """Read a picture in colour. OpenCV's own reader fails on Windows if the path has Urdu or accented letters."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"There is no file called {path}.")
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR) if path.stat().st_size else None
    if image is None:
        raise ValueError(f"{path} is not a picture that OpenCV can read.")
    return image


def gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def stretch(values: np.ndarray) -> np.ndarray:
    """Spread the values over 0 to 255, so that weak edges can be seen too. A plain picture stays black."""
    highest = float(values.max())
    return (values * (255 / highest) if highest else values).round().astype(np.uint8)


def sobel(image: np.ndarray) -> np.ndarray:
    """How fast the brightness changes, from left to right and from top to bottom together."""
    picture = gray(image)
    return stretch(cv2.magnitude(cv2.Sobel(picture, cv2.CV_64F, 1, 0), cv2.Sobel(picture, cv2.CV_64F, 0, 1)))


def laplacian(image: np.ndarray) -> np.ndarray:
    """Where the change itself changes. Finds thin lines, and noise as well."""
    return stretch(np.abs(cv2.Laplacian(gray(image), cv2.CV_64F)))


def canny(image: np.ndarray, high: float | None = None) -> np.ndarray:
    """Thin, clean edges: strong ones, and weak ones that are connected to a strong one.

    `high` says how strong an edge must be. By default it is chosen for each picture with Otsu's method,
    because a fixed number finds nothing in a dark photo and far too much in a bright one."""
    picture = gray(image)
    if high is None:
        high = cv2.threshold(picture, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    return cv2.Canny(picture, high / 2, high)


def denoise(image: np.ndarray, strength: int) -> np.ndarray:
    """Remove noise but keep edges sharp. Strength 0 changes nothing, and 10 is strong."""
    if not 0 <= strength <= 10:
        raise ValueError("The strength must be from 0 to 10.")
    return cv2.bilateralFilter(image, 9, strength * 10, strength * 10) if strength else image


METHODS = {"Sobel": sobel, "Laplacian": laplacian, "Canny": canny}
