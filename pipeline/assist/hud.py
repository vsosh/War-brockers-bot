"""Screen-space estimates for the War Brokers HUD. All distances use game units."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from pathlib import Path
from vision import scope_v3

from .optic import green_center, measure_green


@dataclass(frozen=True)
class View:
    weapon: str
    sight: str
    x: float
    y: float
    breath: float | None = None
    red_cross: bool = False

    @property
    def scoped(self):
        return self.sight != "hip"


@lru_cache(maxsize=1)
def zero_template():
    # A single hollow digit with space on both sides. A zero in "100"
    # must not count as a death.
    ref = np.zeros((16, 21), np.float32)
    ref[3:13, 8:13] = 1
    ref[5:11, 10] = 0
    return cv2.GaussianBlur(ref, (3, 3), 0.52)


def single_nine(im):
    """A centred 9 has a white middle stroke and an open lower left edge."""
    if im.shape != (720, 1276, 3):
        return False
    glyph = im[610:619, 634:639].min(axis=2)
    return bool(
        glyph[4, 1:4].min() >= 184
        and glyph[6, :2].max() < 150
        and glyph[6, 4] > 180
        and glyph[8, 1:4].min() > 185
        and glyph[2:4, 2].max() < 165
    )


def zero_health(im):
    """Require both the local health digit and the ammo separator below it."""
    h, w = im.shape[:2]
    if h < 0.12 * w:
        return False
    band = im[
        -round(0.10 * w) : -round(0.056 * w),
        round(0.455 * w) : round(0.545 * w),
    ]
    intensity = cv2.resize(band, (116, 56)).min(2).astype("float32")
    # A single remaining digit shifts the centered ammo counter four pixels left.
    separator = intensity[41:53, 50:62].mean(0)
    if np.ptp(separator) < 35:
        return False
    digits = intensity[10:35, 42:74]
    # Scenery remains visible under the translucent HUD. Suppress dark
    # edges as a second check when they pass directly under the number.
    return any(
        float(cv2.matchTemplate(plane, zero_template(), cv2.TM_CCOEFF_NORMED).max())
        > 0.82
        for plane in (digits, np.maximum(digits, 110))
    ) and not single_nine(im)


def teal(band):
    b, g, r = cv2.split(band.astype("int16"))
    mask = (
        (g > 94)
        & (g < 190)
        & (b > 85)
        & (r > 55)
        & (g - r > 18)
        & (b - r > 15)
        & (abs(b - g) < 35)
    )
    return mask.astype("float32")


def slots(im):
    h = im.shape[0]
    band = cv2.resize(im[round(0.904 * h) : round(0.972 * h)], (1280, 49))
    mask = teal(band)
    return [mask[:, 263 + 125 * j : 385 + 125 * j] for j in range(6)]


@lru_cache(maxsize=1)
def _templates():
    path = Path(__file__).with_name("hud_templates.npz")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@lru_cache(maxsize=1)
def ar_templates():
    reference = _templates()["ar"]
    return tuple(
        cv2.resize(reference, None, fx=scale, fy=scale)
        for scale in (0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05)
    )


def native_ar(mask):
    """Try the full-size icon near its native location in the first slot."""
    ref = ar_templates()[5]
    height, width = ref.shape
    patch = mask[29 : 33 + height, 46 : 50 + width]
    return patch.shape == (height + 4, width + 4) and bool(
        cv2.matchTemplate(patch, ref, cv2.TM_CCORR_NORMED).max() > 0.90
    )


def active_ar(im):
    # The current HUD scales with viewport width. Search both primary slots
    # without stretching their silhouettes to a fixed height.
    w = im.shape[1]
    roi = im[-round(0.0875 * w) :, round(0.17 * w) : round(0.42 * w)]
    ink = teal(roi)
    mask = cv2.resize(ink, (320, 112))[15:]
    area = mask.sum()
    if area < 210:
        return False
    # At native guest resolution the full-size template usually matches
    # here. Check a small subset first with margin above the original
    # threshold, then always fall through to the complete search on doubt.
    if im.shape[:2] == (720, 1276) and native_ar(mask):
        return True
    if any(
        cv2.matchTemplate(mask, ref, cv2.TM_CCORR_NORMED).max() > 0.856
        for ref in ar_templates()
    ):
        return True
    # Turquoise walls show through the translucent bar. Only retry a
    # flooded mask, with brighter ink and a stricter silhouette match.
    if area < 1400:
        return False
    ink[cv2.inRange(roi, (117, 126, 78), (190, 190, 145)) == 0] = 0
    bright = cv2.resize(ink, (320, 112))[15:]
    return any(
        cv2.matchTemplate(bright, ref, cv2.TM_CCORR_NORMED).max() > 0.92
        for ref in ar_templates()
    )


def reflex_edges(im):
    h, w = im.shape[:2]
    region = im[
        round(h * 0.38) : round(h * 0.71),
        round(w / 2 - h * 0.177) : round(w / 2 + h * 0.177),
    ]
    if not region.size:
        return None
    gray = cv2.resize(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), (248, 231))
    edge = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return (edge > 9).astype("float32")


def reflex_templates():
    return tuple(_templates()[f"reflex_{index}"] for index in range(3))


def reflex_rim():
    return _templates()["rim"]


def mount_template():
    return _templates()["mount"]


def stable_mount(im):
    """Match both square fasteners, including the dark borders lost to thresholding."""
    h, w = im.shape[:2]
    dx = round(116 * h / 720)
    panel = im[round(400 * h / 720) : round(500 * h / 720), w // 2 - dx : w // 2 + dx]
    if not panel.size:
        return False
    gray = cv2.resize(cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY), (232, 100))
    scores = cv2.matchTemplate(gray, mount_template(), cv2.TM_CCOEFF_NORMED)
    if scores[16:38, 35:54].max() >= 0.82:
        return True
    # In a burst both screws darken and the mount shifts a few pixels.
    # Require both halves at the same displacement on a previously seen AR.
    _, score, _, (x, y) = cv2.minMaxLoc(scores[23:32, 41:49])
    if score < 0.72:
        return False
    x += 41
    y += 23
    ref = mount_template()
    aligned = gray[y : y + ref.shape[0], x : x + ref.shape[1]]
    return all(
        cv2.matchTemplate(
            aligned[:, col : col + 54], ref[:, col : col + 54], cv2.TM_CCOEFF_NORMED
        )[0, 0]
        >= 0.69
        for col in (0, 90)
    )


def reflex_sight(im, *, tracking=False):
    edges = reflex_edges(im)
    if edges is None:
        return False
    patch = edges[120:211, 15:233]
    for ref in reflex_templates():
        if cv2.matchTemplate(patch, ref, cv2.TM_CCORR_NORMED).max() > 0.535:
            return True
    if not tracking:
        return False
    if stable_mount(im):
        return True
    # Vehicle labels can cover the fasteners. Only retain an acquired
    # optic if the rim AND the lower mount are still at the expected height.
    top = cv2.matchTemplate(edges[:62, 47:201], reflex_rim(), cv2.TM_CCORR_NORMED)
    return top.max() >= 0.51 and any(
        cv2.matchTemplate(edges[138:203, 32:216], ref, cv2.TM_CCORR_NORMED).max()
        >= 0.48
        for ref in reflex_templates()
    )


@lru_cache(maxsize=1)
def signatures():
    return {
        label: [_templates()[f"{label}_{index}"] for index in range(count)]
        for label, count in (("sniper", 2), ("auto_sniper", 2), ("other", 3))
    }


def hotbar(im):
    if active_ar(im):
        return "ar_rifle"
    masks = slots(im)
    order = sorted(range(len(masks)), key=lambda i: -masks[i].sum())
    i = order[0]
    active = masks[i]
    if active.sum() < 145 or masks[order[1]].sum() > 0.65 * active.sum():
        return "unknown"
    if i >= 2:
        return "other"

    # Align to the other slot and tolerate HUD scale and small compression shifts.
    def score(ref):
        return float(
            cv2.matchTemplate(
                cv2.copyMakeBorder(active, 6, 6, 9, 9, cv2.BORDER_CONSTANT),
                ref,
                cv2.TM_CCORR_NORMED,
            ).max()
        )

    scores = {k: max(map(score, v)) for k, v in signatures().items()}
    top = max(scores, key=scores.get)
    if (
        top != "other"
        and scores[top] > 0.76
        and scores[top] - scores["other"] > 0.085
        and abs(scores["sniper"] - scores["auto_sniper"]) > 0.045
    ):
        return top
    return "other" if scores[top] < 0.71 or top == "other" else "unknown"


@lru_cache(maxsize=1)
def red_scale():
    """Horizontal ruler, sight dot and top chevron in a 720-high PSO."""
    template = np.zeros((24, 133), np.float32)
    for sign in (-1, 1):
        for offset in range(4, 36, 4):
            x = 66 + sign * offset
            cv2.line(template, (x, 7), (x, 10), 1)
        for offset in (18, 36):
            x = 66 + sign * offset
            cv2.line(template, (x, 7), (x, 18), 1)
        cv2.line(template, (66 + sign * 36, 6), (66 + sign * 62, 6), 1)
        cv2.line(template, (66, 10), (66 + sign * 6, 20), 1)
    cv2.circle(template, (66, 6), 2, 1, -1)
    return cv2.GaussianBlur(template, (3, 3), 0.8)


def red_pso_center(im):
    """The reticle sways independently of screen centre on the lunar map."""
    h, w = im.shape[:2]
    dx, dy = min(w // 2, h // 3), h // 4
    left, top = w // 2 - dx, h // 2 - dy
    roi = im[top : top + 2 * dy, left : left + 2 * dx]
    b, g, r = cv2.split(cv2.resize(roi, (480, 360)).astype("int16"))
    red = (np.minimum(r - g, r - b) > 33).astype("float32")
    if red.sum() < 120:
        return None
    scores = cv2.matchTemplate(red, red_scale(), cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < 0.44:
        return None
    # Require both fixed arms. A damage flash or an isolated marker can
    # otherwise match a fragment of the scale.
    patch = red[y + 5 : y + 9, x : x + 133]
    if min(patch[:, 4:30].max(0).sum(), patch[:, 103:129].max(0).sum()) < 15:
        return None
    return left + (x + 66) * dx / 240, top + (y + 6) * dy / 180


def pso_center(im):
    # PSO's horizontal bar and separated vertical stem are symmetric about the lens.
    h, w = im.shape[:2]
    scale = 500 / h
    gray = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (round(w * scale), 500))
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.absdiff(gray, blur)
    # Find candidate lens centres by counting visible pixels along both axes.
    mask = (gray > 22).astype("float32")

    def axis(a):
        threshold = a.max() * 0.48
        inds = np.where(a > threshold)[0]
        if len(inds) < 145:
            return None
        return int((inds[0] + inds[-1]) / 2)

    left = round(gray.shape[1] / 2) - 320
    roi = mask[:, max(left, 0) : max(left, 0) + 640]
    x = axis(roi.sum(0))
    y = axis(roi.sum(1))
    if x is None or y is None:
        return None
    x += max(left, 0)
    # Search for a short ruler with a vertical stem at the same x.
    pattern = np.zeros((195, 91), np.float32)
    pattern[0:2, :] = 1
    pattern[144:, 44:47] = 0.8
    for j in (0, 44, 90):
        pattern[:8, j] = 1
    x0 = max(0, x - 85)
    y0 = max(0, y - 42)
    patch = edges[y0 : y + 240, x0 : x + 86].astype("float32")
    if min(np.subtract(patch.shape, pattern.shape)) < 0:
        return None
    scores = cv2.matchTemplate(patch, pattern, cv2.TM_CCORR_NORMED)
    _, best, _, (u, v) = cv2.minMaxLoc(scores)
    if best < 0.19:
        return None
    return (u + x0 + 45) / scale, (v + y0 + 1) / scale


def breath_level(im):
    h, w = im.shape[:2]
    # The gauge shifts with the HUD scale. Find the solid white bar and use
    # its width as a ruler (full height is about 9.5 widths on reference frames).
    y0 = round(0.32 * h)
    roi = im[y0 : round(0.69 * h), round(0.935 * w) :]
    mask = (roi.min(2) > 145).astype("uint8")
    stats = cv2.connectedComponentsWithStats(mask, 8)[2][1:]
    bars = [
        (area, height / (9.5 * width))
        for _, y, width, height, area in stats
        if 0.011 * h <= width <= 0.035 * h
        and 0.56 * h <= y0 + y + height <= 0.66 * h
        and area >= 0.87 * width * height
        and height <= 0.29 * h
    ]
    return round(min(1.0, float(max(bars)[1])), 2) if bars else None


def red_hit_cross(im):
    """Red diagonal HUD strokes can be misclassified as a head in the reflex lens."""
    h, w = im.shape[:2]
    r = max(1, round(h / 24))
    if w < 2 * r + 1 or h < 2 * r + 1:
        return False
    roi = im[h // 2 - r : h // 2 + r + 1, w // 2 - r : w // 2 + r + 1]
    b, g, red = cv2.split(cv2.resize(roi, (61, 61)).astype("int16"))
    mask = (red > 160) & (red - g > 85) & (red - b > 55) & (g < 105)
    if mask.sum() < 80:
        return False
    y, x = np.ogrid[-30:31, -30:31]
    arms = mask & (abs(abs(x) - abs(y)) < 4) & (abs(x) > 3) & (abs(x) < 21)
    # A red container can fill all four diagonal regions. A kill
    # marker has pink strokes, unlike a wall or the orange hit marker.
    pink = arms & (b > g + 8)
    strong = 0
    for s in (-1, 1):
        for t in (-1, 1):
            quadrant = (x * s > 0) & (y * t > 0)
            if (arms & quadrant).sum() < 20:
                return False
            strong += int((pink & quadrant).sum() >= 8)
    outside = (abs(abs(x) - abs(y)) >= 6) & (abs(x) < 22) & (abs(y) < 22)
    return bool(
        strong >= 3
        and pink.sum() / arms.sum() > 0.1 + (mask & (b > g + 8))[outside].mean()
    )


def view(im, *, tracking_reflex=False):
    h, w = im.shape[:2]
    marker = red_hit_cross(im)
    if reflex_sight(im, tracking=tracking_reflex):
        return View(
            "ar_rifle", "reflex", w / 2, h / 2, breath_level(im), marker
        )
    if not scope_v3(im):
        # A dark background may fail the lens contrast check. Require the
        # complete ruler, not just two green axes, to override the hip HUD.
        ruler = measure_green(im)
        if ruler is not None:
            return View("sniper", "green", *ruler[:2], breath_level(im), marker)
        return View(hotbar(im), "hip", w / 2, h / 2, red_cross=marker)
    level = breath_level(im)
    center = green_center(im)
    if center:
        return View("sniper", "green", *center, level, marker)
    center = red_pso_center(im)
    if center:
        # The red ruler identifies the optic, not which rifle is equipped.
        return View("pso_rifle", "pso", *center, level, marker)
    # A bright background or a high, swaying intersection can defeat the
    # axis test. Check the actual ruler before the generic PSO silhouette.
    ruler = measure_green(im, axes_checked=True)
    if ruler is not None:
        return View("sniper", "green", *ruler[:2], level, marker)
    center = pso_center(im)
    if center:
        return View("auto_or_vss", "pso", *center, level, marker)
    return View("unknown", "unresolved", w / 2, h / 2, level, marker)


def ranging(v, h, body, head):
    """Read only the green standard scope. Use eyes-to-feet, not total bounding height."""
    if v.sight not in ("green", "hip") or v.weapon != "sniper":
        return None, 0.0
    x, y, X, Y = body
    eye = (head[1] + head[3]) / 2
    hh = head[3] - head[1]
    if (
        min(x, y) <= 1
        or Y >= h - 2
        or not (2.7 <= (Y - y) / max(hh, 1) <= 5.3 and 0.2 <= (X - x) / (Y - y) <= 0.79)
    ):
        return None, 0.0
    # Measured marks on green 720-high footage, from the reticle intersection.
    zoom = 1 if v.scoped else 1 / 8
    apparent = (Y - eye) * 720 / h / zoom
    if apparent < 19:
        return None, 0.0
    metres = 15800 / apparent
    drop = (
        np.interp(metres, [0, 200, 400, 600, 800], [0, 20, 40, 60, 80]) * h / 720 * zoom
    )
    return round(float(metres)), float(drop)
