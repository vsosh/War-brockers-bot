"""Read the native 1276×720 damage arc and local health display."""

import cv2
import numpy as np

from .feedback import _digit

# Unwrap the front of the annulus into columns spaced by half a degree.
# The displayed arc has radius 130 to 150 pixels and subtends about 28°.
_ANGLES = np.arange(-36, 36.5, 0.5)
_R = np.arange(123, 158)[:, None]
_X = np.rint(637.5 + np.sin(np.radians(_ANGLES)) * _R).astype(int)
_Y = np.rint(359.5 - np.cos(np.radians(_ANGLES)) * _R).astype(int)
_LOW = (0, 0, 148)
_HIGH = (48, 42, 217)


def _native(im):
    return (
        isinstance(im, np.ndarray)
        and im.shape == (720, 1276, 3)
        and im.dtype == np.uint8
    )


def frontal_damage(im: np.ndarray) -> bool:
    """Visible forward damage indicator. It can persist after zero HP."""
    if (
        not _native(im)
        or cv2.countNonZero(cv2.inRange(im[214:227, 630:646], _LOW, _HIGH)) < 24
    ):
        return False
    red = cv2.inRange(im[_Y, _X], _LOW, _HIGH) > 0
    full = red[10:24].sum(axis=0) >= 12
    edges = np.flatnonzero(np.diff(np.r_[False, full, False]))
    for left, right in edges.reshape(-1, 2):
        if not 50 <= right - left <= 60 or abs(_ANGLES[left] + _ANGLES[right - 1]) > 26:
            continue
        band = red[:, left + 3 : right - 3]
        if band[10:24].mean() < 0.94 or max(band[:6].mean(), band[-6:].mean()) > 0.10:
            continue
        # Both curved boundaries must follow the same circle. A rectangular
        # health bar has a larger apparent radius at its ends.
        inner = 123 + band.argmax(axis=0)
        outer = 157 - band[::-1].argmax(axis=0)
        if abs(inner.mean() - 130.5) > 1.5 or abs(outer.mean() - 148.5) > 1.5:
            continue
        radius = (inner + outer) * 0.5
        mid = len(radius) // 2
        centre = radius[mid - 4 : mid + 4].mean()
        ends = (radius[:7].mean() - centre, radius[-7:].mean() - centre)
        if min(ends) > -2 and max(ends) < 1.1:
            return True
    return False


def health(im: np.ndarray) -> int | None:
    """Read the centred white HP digits when the ammo separator is visible."""
    if not _native(im):
        return None
    ammo = im[632:648, 629:647].min(axis=2)
    if not any(
        1 <= w <= 3 and 11 <= h <= 14
        for x, y, w, h, n in cv2.connectedComponentsWithStats(
            (ammo > 170).astype(np.uint8)
        )[2][1:]
    ):
        return None
    band = im[605:623, 620:656].min(axis=2)
    stats = cv2.connectedComponentsWithStats((band > 170).astype(np.uint8))[2][1:]
    boxes = sorted((x, y, w, h) for x, y, w, h, n in stats if n >= 8)
    if not 1 <= len(boxes) <= 3:
        return None
    value = 0
    for i, (x, y, w, h) in enumerate(boxes):
        expected = 17 + 7.5 * (i - (len(boxes) - 1) / 2)
        if not (
            4 <= w <= 7
            and 8 <= h <= 10
            and 4 <= y <= 6
            and abs(x + w / 2 - expected) <= 1.2
        ):
            return None
        digit = _digit(band[y : y + h, x : x + w])
        if digit is None and h == 9:
            # Compression can move the dim bottom of a glyph below the
            # threshold. Retry adjacent alignments only if two agree.
            votes = [
                _digit(band[y + 1 : y + h, x : x + w]),
                _digit(band[y : y + h + 1, x : x + w]),
                _digit(band[y : y + h + 1, x - 1 : x + w + 1]),
            ]
            valid = [v for v in votes if v is not None]
            if len(valid) >= 2 and len(set(valid)) == 1:
                digit = valid[0]
        if digit is None or (not i and len(boxes) > 1 and not digit):
            return None
        value = value * 10 + digit
    return value
