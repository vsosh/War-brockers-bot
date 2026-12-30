"""Read-only, timestamped HUD evidence. Never infer a miss from silence.

Shots must be actual delivered events on the same clock as the frames, including
manual presses. A marker says nothing about damage, identity or body part.
"""

import itertools
from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from .hud import red_hit_cross, zero_health

WINDOW_MS = 500
MAX_GAP_MS = 180


@dataclass(frozen=True)
class Evidence:
    white_cross: bool = False
    red_cross: bool = False
    zero_hp: bool = False
    ammo: int | None = None
    capacity: int | None = None


@dataclass(frozen=True)
class Outcome:
    shot_ms: float
    status: str
    reason: str
    marker_ms: float | None = None
    # A repeated before/after HUD reading, independent of which player took damage.
    # None means the magazine transition could not be verified.
    single_round_capacity: int | None = None

    @property
    def confirmed(self):
        return self.status in ("hit", "elimination")


# The two HUD scales have the same four disconnected diagonal strokes. PSO
# magnifies them around the swaying reticle, away from the screen centre.
_Y, _X = np.ogrid[-20:21, -20:21]
_ARMS = (
    (abs(abs(_X) - abs(_Y)) <= 2)
    & (abs(_X) >= 5)
    & (abs(_X) <= 17)
    & (abs(_Y) >= 5)
    & (abs(_Y) <= 17)
)
_TEMPLATE = _ARMS.astype(np.uint8)
_QUADRANTS = tuple(
    _ARMS & (_X * i > 0) & (_Y * j > 0) for i in (-1, 1) for j in (-1, 1)
)


def _cross(mask):
    if mask.sum() < 100:
        return False
    result = cv2.matchTemplate(mask.astype(np.uint8), _TEMPLATE, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(result)
    if score < 0.58:
        return False
    patch = mask[y : y + 41, x : x + 41]
    return all(patch[q].mean() >= 0.45 for q in _QUADRANTS)


def _markers(frame):
    h, w = frame.shape[:2]
    red = red_hit_cross(frame)
    white = False
    for radius, side in ((22, 44), (210, 105)):
        r = min(round(radius * h / 720), w // 2)
        roi = frame[h // 2 - r : h // 2 + r, w // 2 - r : w // 2 + r]
        image = cv2.resize(roi, (side, side), interpolation=cv2.INTER_AREA).astype(
            np.int16
        )
        light = image.min(2)
        white |= _cross((light > 205) & (image.max(2) - light < 60))
        if not red and side == 105:
            b, g, r = cv2.split(image)
            red = _cross(
                (r > 155) & (g < 110) & (r - g > 85) & (r - b > 55) & (b - g > 8)
            )
    return white, red


# Small HUD font. Each glyph is sampled on a 3 x 5 grid. Require both the
# vertical separator and a decisive match for every digit on both sides.
_GLYPHS = np.array(
    [
        [int(bit) for bit in glyph.replace(" ", "")]
        for glyph in (
            "111 101 101 101 111",
            "110 010 010 010 111",
            "111 001 111 100 111",
            "111 001 011 001 111",
            "101 101 111 001 001",
            "111 100 111 001 111",
            "111 100 111 101 111",
            "111 001 011 001 001",
            "111 101 111 101 111",
            "111 101 111 001 111",
        )
    ],
    dtype=np.float32,
)
_GLYPHS -= _GLYPHS.mean(1, keepdims=True)
_GLYPHS /= np.linalg.norm(_GLYPHS, axis=1, keepdims=True)


def _digit(glyph, *, min_margin=0.08):
    sample = (
        cv2.resize(glyph, (3, 5), interpolation=cv2.INTER_AREA)
        .astype(np.float32)
        .ravel()
    )
    sample -= sample.mean()
    magnitude = np.linalg.norm(sample)
    if magnitude < 45:
        return None
    scores = _GLYPHS @ (sample / magnitude)
    second, best = np.argsort(scores)[-2:]
    if scores[best] < 0.76 or scores[best] - scores[second] < min_margin:
        return None
    return int(best)


def _magazine(frame):
    h, w = frame.shape[:2]
    if w < 1000 or h < w * 0.12:
        return None, None
    scale = w / 1276
    half = round(38 * scale)
    roi = frame[
        h - round(88 * scale) : h - round(72 * scale), w // 2 - half : w // 2 + half
    ]
    band = cv2.resize(roi, (76, 16)).min(2)
    _, _, stats, _ = cv2.connectedComponentsWithStats((band > 170).astype(np.uint8))
    rects = sorted((x, y, a, b) for x, y, a, b, size in stats[1:] if size >= 8)
    if len(rects) not in (3, 4, 5):
        return None, None
    split = 1 if len(rects) == 3 else len(rects) - 3
    sep, y, width, height = rects[split]
    if not (31 <= sep <= 39 and 1 <= width <= 3 and 11 <= height <= 14):
        return None, None
    # Native 1276x720 AR frames render the bold '3' as a 6x9 glyph whose
    # 3-vs-7 margin is 0.070-0.076 (e.g. 30|30).  Allow that narrow margin
    # only for the native 2x13 separator geometry; upscaled archive frames
    # keep the stricter 0.08 threshold.
    digit_margin = 0.06 if width >= 2 and height >= 13 else 0.08
    numbers = []
    for group, offsets in (
        (rects[:split], (-22, -14)[-split:]),
        (rects[split + 1 :], (8, 16)[: len(rects) - split - 1]),
    ):
        digits = []
        for (x, y, a, b), pos in zip(group, offsets, strict=True):
            if not (
                abs(x - sep - pos) <= 2 and 4 <= a <= 7 and 8 <= b <= 10 and 2 <= y <= 5
            ):
                return None, None
            value = _digit(band[y : y + b, x : x + a], min_margin=digit_margin)
            if value is None:
                return None, None
            digits.append(str(value))
        if len(digits) > 1 and digits[0] == "0":
            return None, None
        numbers.append(int("".join(digits)))
    left, capacity = numbers
    if len(rects) == 3 and (
        capacity != 5
        or (band[:, sep + 16 : sep + 24] > 155).sum() >= 4
        or (band[:, sep - 22 : sep - 15] > 155).sum() >= 4
    ):
        return None, None
    return (left, capacity) if left <= capacity else (None, None)


def inspect_frame(frame_bgr):
    """Inspect one full BGR game image. Missing counters remain unknown."""
    if (
        not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.dtype != np.uint8
        or frame_bgr.ndim != 3
        or frame_bgr.shape[2] != 3
        or frame_bgr.shape[0] < 180
        or frame_bgr.shape[1] < 320
    ):
        raise ValueError("Expected a uint8 BGR frame at least 320 by 180")
    white, red = _markers(frame_bgr)
    ammo, capacity = _magazine(frame_bgr)
    return Evidence(white, red, bool(zero_health(frame_bgr)), ammo, capacity)


def _validate_time(t):
    if not isfinite(t) or t < 0:
        raise ValueError("Expected a finite nonnegative millisecond timestamp")


def _assess(shot, samples):
    """Require a clean baseline, a fully observed window and one fresh marker."""

    def unknown(reason):
        return Outcome(shot, "unknown", reason)

    before = [(t, e) for t, e in samples if t <= shot]
    if not before:
        return unknown("no_baseline")
    if samples[-1][0] < shot + WINDOW_MS:
        return unknown("incomplete_window")
    if any(b[0] - a[0] > MAX_GAP_MS for a, b in itertools.pairwise(samples)):
        return unknown("frame_gap")
    if any(e.zero_hp for t, e in samples):
        return unknown("zero_hp")
    if any(e.red_cross or e.white_cross for t, e in before):
        return unknown("preexisting_marker")
    post = [(t, e) for t, e in samples if shot < t <= shot + WINDOW_MS]
    counters = [e for t, e in samples if e.ammo is not None]
    if len({e.capacity for e in counters if e.capacity is not None}) > 1:
        return unknown("magazine_changed")
    if any(b.ammo > a.ammo for a, b in itertools.pairwise(counters)):
        return unknown("ammo_increase")
    if counters and counters[0].ammo - counters[-1].ammo > 1:
        return unknown("multiple_rounds")
    baseline = [e.ammo for t, e in before if e.ammo is not None]
    after = [e.ammo for t, e in samples if t > shot and e.ammo is not None]
    if baseline and (baseline[-1] == 0 or baseline[0] != baseline[-1]):
        return unknown("uncertain_baseline")
    if baseline and after and baseline[-1] - after[-1] != 1:
        return unknown("unconfirmed_ammo_change")
    marked = [(t, e) for t, e in post if e.white_cross or e.red_cross]
    if not marked:
        return unknown("no_marker")
    if any(e.white_cross for _, e in marked) and any(e.red_cross for _, e in marked):
        return unknown("mixed_markers")
    first, last = marked[0][0], marked[-1][0]
    if any(not (e.red_cross or e.white_cross) for t, e in post if first < t < last):
        return unknown("separate_markers")
    if last - first < 30:
        return unknown("fleeting_marker")
    # Require two readable observations on each side inside the window.
    # _assess already vetoed reloads, changed capacities and extra rounds.
    capacity = None
    loaded = [(t, e) for t, e in before if e.ammo is not None]
    spent = [
        (t, e)
        for t, e in post
        if e.ammo is not None and baseline and e.ammo == baseline[-1] - 1
    ]
    if (
        loaded
        and spent
        and loaded[-1][0] - loaded[0][0] >= 30
        and spent[-1][0] - spent[0][0] >= 30
        and all(e.capacity == loaded[0][1].capacity for _, e in loaded + spent)
    ):
        capacity = loaded[0][1].capacity
    if marked[0][1].red_cross:
        return Outcome(shot, "elimination", "fresh_red_cross", first, capacity)
    return Outcome(shot, "hit", "fresh_white_cross", first, capacity)


def evaluate(samples, shots_ms):
    """Pair sorted (time_ms, Evidence) observations with all delivered shots."""
    samples, shots = list(samples), list(shots_ms)
    times = [t for t, e in samples]
    for t in times + shots:
        _validate_time(t)
    if any(a >= b for a, b in itertools.pairwise(times)):
        raise ValueError("Frame times must be strictly increasing")
    if any(a > b for a, b in itertools.pairwise(shots)):
        raise ValueError("Shot times must be nondecreasing")
    outcomes = []
    for i, t in enumerate(shots):
        if (i and t - shots[i - 1] <= WINDOW_MS) or (
            i + 1 < len(shots) and shots[i + 1] - t <= WINDOW_MS
        ):
            outcomes.append(Outcome(t, "unknown", "overlapping_shots"))
            continue
        start = bisect_left(times, t - MAX_GAP_MS)
        stop = bisect_left(times, t + WINDOW_MS)
        if stop < len(times) and times[stop] <= t + WINDOW_MS + MAX_GAP_MS:
            stop += 1
        outcomes.append(_assess(t, samples[start:stop]))
    return outcomes


class Feedback:
    """Collect a single recording. Keeps compact observations, never frame buffers."""

    def __init__(self):
        self.samples = []
        self.shots_ms = []

    def observe(self, t_ms, frame_bgr):
        _validate_time(t_ms)
        if self.samples and t_ms <= self.samples[-1][0]:
            raise ValueError("Frame times must be strictly increasing")
        evidence = inspect_frame(frame_bgr)
        self.samples.append((t_ms, evidence))
        return evidence

    def shot(self, t_ms):
        _validate_time(t_ms)
        if self.shots_ms and t_ms < self.shots_ms[-1]:
            raise ValueError("Shot times must be nondecreasing")
        self.shots_ms.append(t_ms)

    def results(self):
        return evaluate(self.samples, self.shots_ms)
