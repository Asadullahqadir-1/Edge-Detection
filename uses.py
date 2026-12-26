"""Usage: python uses.py lanes road.jpg        draws the lane lines of a road
       python uses.py scan paper.jpg        cuts out a sheet of paper and makes it straight
       python uses.py count coins.jpg       counts separate things, such as coins or fruit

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


def paper_corners(image: np.ndarray) -> np.ndarray | None:
    """The corners of the largest sheet: top left, top right, bottom right, bottom left. None if there is no sheet."""
    height, width = image.shape[:2]
    scale = min(1, 600 / max(height, width))  # small print disappears, and the border stays
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found = cv2.dilate(edges.canny(edges.denoise(small, 6)), np.ones((3, 3), np.uint8))
    outlines, _ = cv2.findContours(found, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for outline in sorted(outlines, key=cv2.contourArea, reverse=True)[:5]:
        shape = cv2.approxPolyDP(outline, 0.03 * cv2.arcLength(outline, True), True)
        if len(shape) == 4 and cv2.isContourConvex(shape) and cv2.contourArea(shape) > 0.1 * small.shape[0] * small.shape[1]:
            points = shape.reshape(4, 2).astype(np.float32) / scale
            total, difference = points.sum(axis=1), np.diff(points, axis=1).ravel()
            return points[[total.argmin(), difference.argmin(), total.argmax(), difference.argmax()]]
    return None


def scan(image: np.ndarray) -> tuple[np.ndarray, str]:
    corners = paper_corners(image)
    if corners is None:
        raise ValueError("No sheet of paper was found. Lay it on a darker table, with all four corners in the photo.")
    side = lambda a, b: float(np.linalg.norm(corners[a] - corners[b]))
    width, height = round(max(side(0, 1), side(3, 2))), round(max(side(0, 3), side(1, 2)))
    target = np.float32([(0, 0), (width, 0), (width, height), (0, height)])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, target), (width, height)), f"Paper of {width} x {height} pixels"


def things(image: np.ndarray) -> list[np.ndarray]:
    """The outlines of separate things on a plain background, largest first. Things that touch count as one."""
    found = edges.canny(edges.denoise(image, 6))
    closed = cv2.morphologyEx(found, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    outlines, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hulls = sorted(map(cv2.convexHull, outlines), key=cv2.contourArea, reverse=True)
    # Specks of dust and noise are far smaller than the largest thing
    return [h for h in hulls if cv2.contourArea(h) > max(100, 0.05 * cv2.contourArea(hulls[0]))]


def count(image: np.ndarray) -> tuple[np.ndarray, str]:
    result, found = image.copy(), things(image)
    for number, outline in enumerate(found, 1):
        cv2.drawContours(result, [outline], -1, (60, 40, 230), 3, cv2.LINE_AA)
        x, y, width, height = cv2.boundingRect(outline)
        cv2.putText(result, str(number), (x + width // 2 - 10, y + height // 2 + 10), cv2.FONT_HERSHEY_DUPLEX, 1, (30, 20, 120), 2, cv2.LINE_AA)
    return result, f"Counted {len(found)}"


USES = {"lanes": draw_lanes, "scan": scan, "count": count}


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
