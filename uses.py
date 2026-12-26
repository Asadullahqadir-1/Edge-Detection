"""Usage: python uses.py lanes road.jpg        draws the lane lines of a road

Saves the result in results/."""
import sys
from pathlib import Path

import cv2
import numpy as np

import edges
from detect import save


def lanes(image: np.ndarray) -> dict[str, tuple[int, int, int, int]]:
    """The left and right lane line as (x at the bottom, y, x at the top, y), if they can be seen."""
    height, width = image.shape[:2]
    top = int(height * 0.55)
    mask = np.zeros((height, width), np.uint8)  # only the road in front of the car
    cv2.fillPoly(mask, [np.array([(0, height), (width * 2 // 5, top), (width * 3 // 5, top), (width, height)])], 255)
    # Lane paint is much brighter than the road, so weak edges are not needed
    found = cv2.bitwise_and(edges.canny(edges.denoise(image, 4), high=150), mask)
    parts = cv2.HoughLinesP(found, 1, np.pi / 180, threshold=25, minLineLength=height // 16, maxLineGap=height // 12)

    sides = {"left": [], "right": []}
    for x1, y1, x2, y2 in parts.reshape(-1, 4) if parts is not None else []:
        lean = (int(x2) - int(x1)) / (int(y2) - int(y1)) if y1 != y2 else 99
        if abs(lean) > 3:
            continue  # nearly flat, such as the shadow of a bridge
        side = "left" if lean < 0 else "right"
        length = float(np.hypot(int(x2) - int(x1), int(y2) - int(y1)))
        sides[side].append((lean, x1 + lean * (height - y1), length))
    lines = {}
    for side, pieces in sides.items():
        if pieces:  # one line from all pieces, where long pieces count more
            lean, bottom, _ = np.average(pieces, axis=0, weights=[p[2] for p in pieces])
            lines[side] = (round(bottom), height, round(bottom - lean * (height - top)), top)
    return lines


def draw_lanes(image: np.ndarray) -> tuple[np.ndarray, str]:
    result, lines = image.copy(), lanes(image)
    for x1, y1, x2, y2 in lines.values():
        cv2.line(result, (x1, y1), (x2, y2), (40, 60, 255), 6, cv2.LINE_AA)
    return result, f"Found: {', '.join(lines) or 'no'} lane line(s)"


USES = {"lanes": draw_lanes}


def main(arguments=None) -> None:
    args = sys.argv[1:] if arguments is None else arguments
    if len(args) != 2 or args[0] not in USES:
        sys.exit(__doc__)
    try:
        result, text = USES[args[0]](edges.read(args[1]))
    except ValueError as e:
        sys.exit(f"Error: {e}")
    output = Path("results") / f"{Path(args[1]).name}-{args[0]}.png"
    save(output, result)
    print(f"{text}\nSaved {output}")


if __name__ == "__main__":
    main()
