"""Measure green reticle geometry and confirm its asymmetric range scale."""

from functools import lru_cache

import cv2
import numpy as np


def peak(a):
    i = int(a.argmax())
    ids = np.arange(max(0, i - 3), min(len(a), i + 4))
    return float(np.average(ids, weights=a[ids] + 0.01))


def _green_chroma(patch):
    """Keep the original bytes until subtraction. Preserve negative contrast."""
    b, g, r = cv2.split(patch)
    return g, cv2.subtract(g, cv2.max(r, b), dtype=cv2.CV_32F)


def green_center(im):
    h, w = im.shape[:2]
    x0, y0 = round(w * 0.24), round(h * 0.14)
    g, chroma = _green_chroma(im[y0 : h - y0, x0 : w - x0])
    # Subtract local colour to reject trees and uniformly green walls.
    delta = chroma - cv2.blur(chroma, (11, 11))
    mask = ((chroma > 13) & (delta > 10) & (g > 65)).astype("float32")
    cols = mask.sum(0)
    rows = mask.sum(1)
    if cols.max() < 0.18 * h or rows.max() < 0.16 * h:
        return None
    x = peak(cols)
    y = peak(rows)
    if not (0.18 * h < y < 0.56 * h and abs(x + x0 - w / 2) < 0.29 * h):
        return None
    return x + x0, y + y0


@lru_cache(maxsize=1)
def _ruler():
    # Coordinates relative to the intersection in a 720-high game viewport.
    # The 400 and 600 marks extend left. The other five extend right.
    ruler = np.zeros((161, 71), np.float32)
    for distance in (158, 83, 54, 41, 34, 27, 21):
        arm = slice(0, 36) if distance in (41, 27) else slice(35, 71)
        ruler[159 - distance : 162 - distance, arm] = 1
    ruler[:, 34:37] = 0.25
    return ruler


def _faint_center(im):
    h, w = im.shape[:2]
    dx, dy = round(0.24 * w), round(0.14 * h)
    _, chroma = _green_chroma(im[dy : h - dy, dx : w - dx])
    contrast = np.maximum(0, chroma - cv2.blur(chroma, (11, 11)))
    cols, rows = contrast.sum(0), contrast.sum(1)
    if min(cols.max(), rows.max()) < 1.5 * h:
        return None
    return dx + peak(cols), dy + peak(rows)


def measure_green(im, *, axes_checked=False):
    """Return reticle (x, y, game height / 720), or None without a ruler."""
    h, w = im.shape[:2]
    if h < 180 or w < h:
        return None
    # A dark map may hide most of the view inside the lens.
    gray = cv2.cvtColor(cv2.resize(im, (128, 72)), cv2.COLOR_BGR2GRAY)
    left = (gray[10:60, 10:31] < 20).mean()
    right = (gray[10:60, 97:118] < 20).mean()
    if min(left, right) < 0.35 or max(left, right) < 0.75:
        return None

    center = None if axes_checked else green_center(im)
    coarse = center or _faint_center(im)
    if coarse is None:
        return None
    x, y = coarse
    # Leave room for the entire 164 px strip above a high intersection.
    # The asymmetric seven-tick match below is still mandatory.
    if not (0.24 * h - 0.5 < y < 0.71 * h + 0.5 and abs(x - w / 2) < 0.29 * h):
        return None

    # Browser bars in older recordings can reduce the game area. The long
    # top tick is 158.5 pixels above centre at the reference resolution.
    s = h / 720
    top, bottom = round(y - 164 * s), round(y - 120 * s)
    strip = im[top:bottom, round(x + 3 * s) : round(x + 16 * s)]
    b, g, r = cv2.split(strip.astype("float32"))
    tick = top + int((g - np.maximum(b, r)).mean(1).argmax())
    scale = (y - tick) / 158.5

    # Weak axes can peak on a nearby digit. Check the entire asymmetric
    # pattern before accepting either the centre or the measured scale.
    to_ref = np.float32(
        [[1 / scale, 0, 85 - x / scale], [0, 1 / scale, 170 - y / scale]]
    )
    patch = cv2.warpAffine(im, to_ref, (171, 181))
    b, g, r = cv2.split(patch.astype("float32"))
    contrast = g - np.maximum(b, r)
    contrast -= cv2.blur(contrast, (13, 13))
    fit = cv2.matchTemplate(contrast, _ruler(), cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(fit)
    if score < 0.35:
        return None
    if center is None:
        x += (u - 50) * scale
        y += (v - 10) * scale
    return x, y, scale


def line_mask(patch):
    # Local contrast avoids replacing entire patches of green scenery.
    g, chroma = _green_chroma(patch)
    contrast = chroma - cv2.blur(chroma, (11, 11))
    mask = (chroma > 12) & (contrast > 9) & (g > 65)
    return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))


def grid(shape, x, y, scale):
    """Confine marker cleanup to the axes and printed ticks of the optic."""
    rows, cols = shape
    u = (np.arange(cols)[None, :] - x) / scale
    v = (np.arange(rows)[:, None] - y) / scale
    mask = (abs(u) <= 4) | (abs(v) <= 4)
    for tick in (-158, -83, -54, -41, -34, -27, -21, 20, 40, 60, 80):
        side = -u if tick in (-41, -27) else u
        length = 62 if tick < 0 else 28
        mask |= (abs(v - tick) < 7) & (side > 0) & (side < length)
    return mask


def green_window(im, ruler, fraction):
    """Prepare a square model input without altering the team marker image."""
    x, y, scale = ruler
    h, w = im.shape[:2]
    side = round(fraction * min(h, w, round(720 * scale)))
    left = max(0, min(w - side, round(x - side / 2)))
    top = max(0, min(h - side, round(y - side / 2)))
    area = im[top : top + side, left : left + side]
    mask = line_mask(area) * grid(area.shape[:2], x - left, y - top, scale)
    clean = cv2.inpaint(area, mask, 3, cv2.INPAINT_TELEA)
    return clean, left, top


def ruler_team(im, body, ruler, team):
    """Account for every green marker pixel in the wide team search window."""
    x, y, scale = ruler
    if team == "conflict" or scale < 0.8:
        return team  # A bar and a printed stroke can be just one pixel apart.
    h, w = im.shape[:2]
    cx, top = round((body[0] + body[2]) / 2), round(body[1])
    left, start = max(0, cx - round(0.08 * w)), max(0, top - round(0.125 * h))
    roi = im[start : top + round(0.04 * h), left : cx + round(0.08 * w)]
    if not roi.size:
        return team
    b, g, r = cv2.split(roi.astype("int16"))
    green = (g > 145) & (g - r > 65) & (g - b > 45)
    # A bar touching two ticks can merge into one tall connected component
    # and remove the original green vote. Keep a solid or saturated strip.
    kernel = np.ones((int(np.ceil(0.003 * h)), round(0.013 * w)), np.uint8)
    solid = cv2.erode(green.astype("uint8"), kernel).astype(bool)
    vivid = (g > 200) & (g - r > 140) & (g - b > 130)
    spread = cv2.dilate(roi, kernel) - cv2.erode(roi, kernel)
    if cv2.erode(vivid.astype("uint8"), kernel).any() or (
        spread[solid].max(axis=1) < 25
    ).any():
        return "conflict" if team == "enemy" else "ally"
    if team != "ally":
        return team
    rows, cols = np.nonzero(green)
    u, v = (cols + left - x) / scale, (rows + start - y) / scale
    # The inpainting grid is deliberately too broad for team decisions.
    # Keep the gaps between strokes, digits and adjacent ticks unmasked.
    printed = (abs(u) < 2.5) | (abs(v) < 1.8)
    printed |= (u > 8) & (u < 28) & (abs(v - 20) < 5.5)
    matched = False
    for tick in (158, 83, 54, 41, 34, 27, 21):
        side = -u if tick in (41, 27) else u
        stroke = (side > 0) & (side < 35) & (abs(v + tick) < 2.5)
        digits = (side >= 35) & (side < 57) & (abs(v + tick) < 6)
        printed |= stroke | digits
        matched |= stroke.sum() >= 20 * scale and digits.sum() >= 10 * scale
    return "unknown" if matched and printed.all() else team


def appearance(frame, head):
    # Is there a dark brim extending past both sides of the skull, with
    # a bright outline above it? Work in head-width units, not HUD pixels.
    x, y, X, _ = head[:4]
    w = X - x
    if w < 10:
        return False
    transform = np.float32([[w / 32, 0, x - w / 2], [0, w / 32, y - 0.25 * w]])
    region = cv2.warpAffine(
        frame,
        transform,
        (64, 44),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    outside = np.median(gray[:6, :])
    under = np.median(gray[12:22, 23:41])
    rim_sides = np.median(gray[23:31, [0, 1, 2, -3, -2, -1]])
    if outside < 100 or rim_sides < 110 or under > 65 or outside - under < 55:
        return False
    dark = gray[12:25] < outside - 38
    # Require the rim to be wider than the face, on both sides.
    left = dark[:, 11:17].mean(1)
    right = dark[:, 47:53].mean(1)
    return bool(((left > 0.36) & (right > 0.36)).sum() >= 2)
