"""Read the displayed minimap at the guest runner's 1276 x 720 resolution.

A dot on the map is only a navigation hint. It says nothing about whether
a character is visible through the world, or even on foot.
"""

from dataclasses import dataclass
from math import atan2, degrees, hypot

import cv2
import numpy as np

# Bottom 4 pixels of a clipped marker can be all that is visible.
SCREEN = (720, 1276, 3)
CX, CY = 1145, 630


@dataclass(frozen=True)
class Dot:
    x: int
    y: int
    team: str

    @property
    def radius(self):
        return hypot(self.x, self.y)

    @property
    def bearing(self):
        return degrees(atan2(self.x, -self.y))

    @property
    def edge(self):
        return abs(self.x) >= 100 or abs(self.y) >= 84


def flank_pair(marks, sign):
    """Two distinct forward bearings on one side, with no green alternative."""
    red = sorted(sign * d.bearing for d in marks if d.team == "red")
    if len(red) != 2 or not (20 <= red[0] <= 35 and red[0] + 8 <= red[1] <= 50):
        return None
    for d in marks:
        if d.team == "red" and abs(d.x) >= 100:
            return None
        if d.team != "green" or d.y > 0 or d.x * sign < 0:
            continue
        # A *side*-clamped arrow has a lower angular bound. The same
        # statement does not hold for top-edge or corner arrows.
        if abs(d.x) < 100 or d.y <= -84 or sign * d.bearing < red[1] + 12:
            return None
    return tuple(red)


def visible(image):
    if (
        not isinstance(image, np.ndarray)
        or image.shape != SCREEN
        or image.dtype != np.uint8
    ):
        return False
    # In a live minimap the origin is a small yellow disc. Avoid confusing
    # the background with the HUD when the player opens a menu.
    b, g, r = cv2.split(image[CY - 6 : CY + 6, CX - 6 : CX + 6])
    yellow = (b < 100) & (g > 195) & (r > 195)
    return bool(17 <= yellow.sum() <= 87 and yellow[4:8, 4:8].sum() >= 12)


def _red_core(pb, pg, pr, patch, area):
    raw = (pr >= 235) & (abs(pb - pg) <= 4) & (abs(pg - 64) <= 7)
    compressed = (pr >= 199) & (pb - pg >= 10) & (pg < 71)
    core = raw | compressed
    # 4:2:0 JPEG bleeds colour around the centre of a live arrow.
    # Require a substantial unshifted core before counting its rim.
    if (patch & raw).sum() >= area * 0.20:
        core |= (pr >= 225) & (abs(pb - pg) <= 10) & (abs(pg - 64) <= 12)
    return core


def _merged_arrow(b, g, r, labels, boxes):
    """Look for one saturated top arrow inside an oversized red map feature."""
    # The upper rim is at local y=8. Keep the whole marker in the strip.
    b, g, r = b[:24], g[:24], r[:24]
    raw = (r >= 235) & (abs(b - g) <= 4) & (abs(g - 64) <= 7)
    if raw.sum() < 37:
        return None
    _, ids, regions, centers = cv2.connectedComponentsWithStats(raw.astype(np.uint8))
    found = []
    for i, (x, y, w, h, area) in enumerate(regions[1:], 1):
        if not (7 <= w <= 13 and 7 <= h <= 13 and 37 <= area <= 78
                and 0.38 <= area / (w * h) <= 0.85):
            continue
        u, v = centers[i]
        marker = Dot(round(u + 1028 - CX), round(v + 530 - CY), "red")
        if abs(marker.x) >= 100 or not -94 <= marker.y <= -84:
            continue
        # Every raw core pixel passes the broader red threshold. The whole
        # connected core therefore belongs to one component of that mask.
        index = labels[y, x + np.argmax(ids[y, x:x + w] == i)]
        if index and (boxes[index, 4] > 111 or max(boxes[index, 2:4]) > 15):
            found.append(marker)
    return found[0] if len(found) == 1 else None


def dots(image, *, navigation=False):
    if not visible(image):
        return []
    x0, y0 = 1028, 530
    b, g, r = cv2.split(image[y0:, x0:1262].astype(np.int16))
    masks = (
        ("red", (r > 169) & (r - g > 95) & (r - b > 70) & (g < 105) & (b < 142)),
        ("green", (g > 182) & (g - r > 90) & (g - b > 60)),
    )
    result = []
    merged = None
    for team, mask in masks:
        _, labels, boxes, centers = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8)
        )
        if navigation and team == "red":
            merged = _merged_arrow(b, g, r, labels, boxes)
        for index, (x, y, w, h, area) in enumerate(boxes[1:], 1):
            partial = y + h == len(mask)
            if not (
                4 <= w <= 15
                and (2 if partial else 5) <= h <= 15
                and (13 if partial else 31) <= area <= 111
                and area >= 0.39 * w * h
            ):
                continue
            patch = labels[y : y + h, x : x + w] == index
            if team == "red":
                # The live canvas has #ff4040 arrows. VP8 changes their
                # colour in recordings. Avoid matching the dull containers.
                pb, pg, pr = (ch[y : y + h, x : x + w] for ch in (b, g, r))
                core = _red_core(pb, pg, pr, patch, area)
            else:
                core = (
                    (g[y : y + h, x : x + w] >= 214)
                    & (r[y : y + h, x : x + w] < 134)
                    & (b[y : y + h, x : x + w] < 131)
                )
            if (patch & core).sum() < area * 0.45:
                continue
            u, v = centers[index]
            marker = Dot(round(u + x0 - CX), round(v + y0 - CY), team)
            if abs(marker.x) <= 111 and abs(marker.y) <= 94 and marker.radius >= 8:
                result.append(marker)
    if merged and all(hypot(d.x - merged.x, d.y - merged.y) >= 12 for d in result):
        result.append(merged)
    return result


def wrap(deg):
    return (deg + 180) % 360 - 180


def motion(old, image, turn):
    """Estimate player travel (right, forward) in visible map pixels.

    Match a central patch after compensating for rotation. Reject low
    texture, ambiguous peaks and implausible shifts.
    """
    if not visible(old) or not visible(image) or abs(turn) > 80:
        return None

    def patch(a):
        return cv2.cvtColor(
            a[CY - 86 : CY + 86, CX - 102 : CX + 102], cv2.COLOR_BGR2GRAY
        )

    prev = patch(old)
    current = patch(image)
    matrix = cv2.getRotationMatrix2D((102, 86), turn, 1.0)
    rotated = cv2.warpAffine(prev, matrix, (204, 172))
    src = rotated[28:144, 44:160].copy()
    # The yellow HUD disc is stationary even when the map is moving.
    cv2.circle(src, (58, 58), 12, float(np.median(src)), -1)
    if src.std() < 12:
        return None
    response = cv2.matchTemplate(current, src, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(response)
    if best < 0.7 or abs(x - 44) > 40 or abs(y - 28) > 25:
        return None
    response[max(y - 7, 0) : y + 8, max(x - 7, 0) : x + 8] = -1.0
    if best - response.max() < 0.05:
        return None
    return 44 - x, y - 28
