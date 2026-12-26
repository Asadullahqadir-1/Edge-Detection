"""Draws the pictures in samples/, so that everything can be tried without looking for photos.

They are invented and drawn by code, with some noise, like a photo. Run it again to get the same pictures."""
from pathlib import Path

import cv2
import numpy as np

FOLDER = Path(__file__).parent / "samples"


def grainy(image: np.ndarray, strength: float, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, strength, image.shape)
    return np.clip(cv2.GaussianBlur(image, (3, 3), 0) + noise, 0, 255).astype(np.uint8)


def road() -> np.ndarray:
    image = np.zeros((480, 800, 3), np.uint8)
    image[:200] = (210, 170, 120)  # sky
    image[200:] = (70, 110, 80)  # grass
    cv2.fillPoly(image, [np.array([(370, 200), (430, 200), (800, 480), (0, 480)])], (75, 75, 78))
    cv2.fillPoly(image, [np.array([(378, 215), (381, 215), (110, 480), (80, 480)])], (240, 240, 240))
    for top, bottom in ((230, 270), (300, 360), (400, 480)):  # the right line is broken
        x = lambda y: 419 + (y - 215) * 1.06
        cv2.fillPoly(image, [np.array([(x(top), top), (x(top) + 6, top), (x(bottom) + 16, bottom), (x(bottom), bottom)], np.int32)],
                     (240, 240, 240))
    return grainy(image, 6, 1)


def paper() -> np.ndarray:
    page = np.full((560, 400, 3), 250, np.uint8)
    cv2.putText(page, "INVOICE 2041", (40, 70), cv2.FONT_HERSHEY_DUPLEX, 1.1, (40, 40, 40), 2, cv2.LINE_AA)
    for line in range(9):
        cv2.line(page, (40, 130 + line * 38), (360 - line % 3 * 60, 130 + line * 38), (90, 90, 90), 5)
    corners = np.float32([(230, 40), (590, 110), (500, 560), (120, 470)])
    turn = cv2.getPerspectiveTransform(np.float32([(0, 0), (400, 0), (400, 560), (0, 560)]), corners)
    desk = np.full((600, 720, 3), (50, 75, 105), np.uint8)
    mask = cv2.warpPerspective(np.full((560, 400), 255, np.uint8), turn, (720, 600))
    desk[mask > 0] = cv2.warpPerspective(page, turn, (720, 600))[mask > 0]
    return grainy(desk, 5, 2)


COINS = [(120, 130, 60), (290, 110, 45), (450, 150, 62), (150, 320, 50), (330, 300, 66), (520, 340, 48), (640, 180, 40)]


def coins() -> np.ndarray:
    image = np.full((450, 720, 3), (150, 140, 60), np.uint8)
    for x, y, radius in COINS:
        cv2.circle(image, (x + 5, y + 6), radius, (110, 100, 40), -1, cv2.LINE_AA)  # shadow
        cv2.circle(image, (x, y), radius, (80, 190, 235), -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), radius - 9, (60, 160, 205), 3, cv2.LINE_AA)
    return grainy(image, 5, 3)


SAMPLES = {"road.jpg": road, "paper.jpg": paper, "coins.jpg": coins}

if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    for name, draw in SAMPLES.items():
        (FOLDER / name).write_bytes(cv2.imencode(".jpg", draw(), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        print(f"Saved samples/{name}")
