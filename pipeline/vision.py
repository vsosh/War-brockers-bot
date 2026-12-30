"""Conservative HUD cues for labelled offline gameplay screenshots."""

import cv2
import numpy as np


def green_background(image, x, y, width, height, clipped):
    """A sliver of terrain seen above or through the reflex sight."""
    h, w = image.shape[:2]
    strip = image[y : y + height, x : x + width]
    colour = np.median(strip.reshape(-1, 3), axis=0)
    if colour[1] >= 232 or colour[1] - colour[2] > 125:
        return False
    if clipped:
        above = image[max(0, y - round(0.012 * h)) : y, x : x + width]
        if above.size and (np.max(abs(above - colour), axis=2) < 23).mean() > 0.65:
            return True
    if abs(x + width / 2 - w / 2) >= 0.14 * h:
        return False
    # The upper rim cuts a narrow bar from a green wall above the
    # lens as well as below it. Require a dark rim and the same wall
    # visible inside the lens. Bright HUD labels were retained above.
    if abs(y + height - 0.397 * h) < 0.006 * h:
        rim = image[round(0.403 * h) : round(0.421 * h), x : x + width]
        inside = image[round(0.432 * h) : round(0.45 * h), x : x + width]
        if (
            rim.size
            and inside.size
            and (rim.max(axis=2) < 120).mean() > 0.80
            and (np.max(abs(inside - colour), axis=2) < 25).mean() > 0.50
        ):
            return True
    if not 0.41 * h <= y <= 0.49 * h:
        return False
    # Look beyond the sight housing on either side. Require a patch
    # of matching scenery several rows thick, not just a green outline.
    for sign in (-1, 1):
        mid = round(w / 2 + sign * 0.167 * h)
        side = round(0.035 * h)
        band = image[
            y - round(0.075 * h) : y + round(0.035 * h), max(0, mid - side) : mid + side
        ]
        if band.size:
            same = np.max(abs(band - colour), axis=2) < 23
            if (same.mean(1) > 0.50).sum() >= 0.012 * h:
                return True
    return False


def clipped_red(image, x, start, width, height):
    """Reject the bottom edge of a taller red shape, e.g. incoming damage."""
    needed = int(0.025 * len(image)) + 1 - height
    if start < needed or needed <= 0:
        return False
    above = image[start - needed : start, x : x + width]
    b, g, r = cv2.split(above.astype("int16"))
    red = (r > 145) & (r - g > 65) & (r - b > 45)
    return bool(np.all(red.mean(1) >= 0.5))


def indicator(image, xyxy, *, wide=False, vivid_green=False, check_edge=False):
    """Match a narrow red/green health bar above a visible body. Abstain on conflicts."""
    h, w = image.shape[:2]
    x, y, X, _Y = xyxy
    cx = round((x + X) * w / 2)
    top = round(y * h)
    left = max(0, cx - round((0.08 if wide else 0.055) * w))
    start = max(0, top - round((0.125 if wide else 0.078) * h))
    end = min(h, top + round((0.04 if wide else 0.025) * h))
    extra = round(0.027 * h) if check_edge else 0
    roi = image[start : end + extra, left : cx + round((0.08 if wide else 0.055) * w)]
    if not roi.size:
        return "unknown"
    b, g, r = [a.astype("int16") for a in cv2.split(roi)]
    votes = set()
    colors = [("ally", g, r, 145, 65, 45), ("enemy", r, g, 145, 65, 45)]
    if vivid_green:
        # A green background can merge with the ally bar into one large blob.
        colors.append(("ally", g, r, 200, 140, 130))
    for name, ch, other, level, delta, blue_delta in colors:
        mask = ((ch > level) & (ch - other > delta) & (ch - b > blue_delta)).astype(
            "uint8"
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((1, max(2, w // 180)), np.uint8)
        )
        for u, v, ww, hh, area in cv2.connectedComponentsWithStats(
            mask[: end - start], 8
        )[2][1:]:
            if (
                (0.013 if wide else 0.018) * w <= ww <= 0.078 * w
                and 0.003 * h <= hh <= 0.025 * h
                and ww >= 3 * hh
                and area >= 0.5 * ww * hh
                and abs(left + u + ww / 2 - cx) < (0.037 if wide else 0.023) * w
            ):
                if check_edge and name == "enemy" and v == 0 and clipped_red(
                    image, left + u, start, ww, hh
                ):
                    continue
                if (
                    check_edge
                    and name == "ally"
                    and green_background(image, left + u, start + v, ww, hh, v == 0)
                ):
                    continue
                # The search boundary can slice a green wall into a thin
                # rectangle. Look below it without accepting bars farther down.
                if check_edge and name == "ally" and v + hh == end - start:
                    stop = v + int(0.025 * h) + 1
                    strip = mask[v + hh : stop, u : u + ww]
                    if len(mask) >= stop and np.all(strip.mean(1) >= 0.5):
                        continue
                # A strip of green wall under the top edge of the AR
                # lens can look like a health bar. Check the same colour
                # above the rim; retain bright or sharply different labels.
                if (
                    check_edge
                    and name == "ally"
                    and (
                        abs(start + v - 0.428 * h) < 0.006 * h
                        or (v == 0 and 0.428 * h < start < 0.445 * h)
                    )
                ):
                    strip = image[start + v : start + v + hh, left + u : left + u + ww]
                    above = image[
                        round(h * 0.36) : round(h * 0.39), left + u : left + u + ww
                    ]
                    if above.size:
                        colour = np.array(cv2.mean(strip)[:3])
                        similar = (
                            np.max(np.abs(above.astype("int16") - colour), axis=2) < 25
                        )
                        if (
                            colour[1] < 200
                            and colour[1] - colour[2] < 105
                            and similar.mean() > 0.50
                        ):
                            continue
                votes.add(name)
    if wide and len(votes) > 1:
        return "conflict"
    return votes.pop() if len(votes) == 1 else "unknown"


def scoped(image):
    """Detect the black outer mask of the circular sniper view, ignoring HUD corners."""
    g = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (128, 72))
    return bool(
        (g[10:60, 10:31] < 20).mean() > 0.78
        and (g[10:60, 97:118] < 20).mean() > 0.78
        and (g[22:50, 52:76] > 36).mean() > 0.28
    )


def iou(a, b):
    def area(t):
        return max(0, t[2] - t[0]) * max(0, t[3] - t[1])

    inter = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return inter / max(1e-12, area(a) + area(b) - inter)


def match(gt, predictions, threshold=0.5):
    """Confidence-ordered one-to-one matching of boxes of one class."""
    available = set(range(len(gt)))
    hits = {}
    for i in sorted(range(len(predictions)), key=lambda i: -predictions[i][4]):
        overlap, k = max(
            ((iou(gt[j], predictions[i]), j) for j in available), default=(0, -1)
        )
        if overlap >= threshold:
            hits[k] = i
            available.remove(k)
    return hits


def scope_v3(image):
    """Allow side overlays and off-centre scopes. Require contrast with the lens."""
    g = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (128, 72))
    left = (g[10:60, 10:31] < 20).mean()
    right = (g[10:60, 97:118] < 20).mean()
    center = (g[10:60, 35:93] > 24).mean()
    return bool(
        max(left, right) > 0.84
        and min(left, right) > 0.48
        and center > 0.11
        and center > (1 - max(left, right)) + 0.06
    )


def team_v3(image, xyxy, scope, *, preserve_conflict=False):
    """Expand bar search for displaced labels and check for a thin ally outline."""
    base = indicator(image, xyxy, check_edge=preserve_conflict)
    if scope and not preserve_conflict:
        return base
    conflict = "conflict" if preserve_conflict else "unknown"
    wide = indicator(
        image,
        xyxy,
        wide=True,
        vivid_green=preserve_conflict,
        check_edge=preserve_conflict,
    )
    # A red wall clipped by the narrower search can look like a health
    # bar. With no green vote, continue checking the outline and diamond.
    if preserve_conflict and not scope and base == "enemy" and wide == "unknown":
        base = "unknown"
    if wide == "conflict" or (base != "unknown" and base != wide):
        return conflict
    if scope:
        return wide
    h, w = image.shape[:2]
    x, y, X, Y = xyxy
    roi = image[
        max(0, int(y * h) - 3) : round(Y * h), max(0, int(x * w) - 4) : round(X * w) + 4
    ]
    if min(roi.shape[:2]) < 16:
        return wide
    b, g, r = cv2.split(roi.astype("int16"))
    mask = (g > 115) & (g - r > 45) & (g - b > 35)
    if preserve_conflict and Y - y < 0.09:
        # Saturated turquoise cover often touches just one side of a
        # distant body. Green outlines have similar blue and red channels.
        mask &= b - r < 52
        margin = max(6, round((X - x) * w * 0.45))
        outer = image[
            max(0, int(y * h) - 3) : round(Y * h),
            max(0, int(x * w) - margin) : round(X * w) + margin,
        ]
        edges = np.hstack((outer[:, : margin // 2], outer[:, -(margin // 2) :]))
        B, G, R = cv2.split(edges.astype("int16"))
        # The same green fill extending well past the bounding box is
        # background. Preserve independent HUD bar and diamond checks.
        if ((G > 115) & (G - R > 45) & (G - B > 35)).mean() > 0.20:
            return wide
    rows = mask.any(axis=1).mean()
    cols = mask.any(axis=0).mean()
    # Thin outlines occupy a larger fraction of a short silhouette.
    # A post can obscure the centre, leaving a shorter bright contour.
    small = preserve_conflict and Y - y < 0.09
    upper = 0.125 if small and rows >= 0.80 and cols >= 0.55 else 0.085
    lower_rows = 0.38 if small and cols >= 0.32 else 0.42
    if small and rows >= 0.48 and cols >= 0.20 and 0.018 < mask.mean() < 0.19:
        vivid = mask & (g > 155) & (g - r > 85) & (g - b > 80)
        # Require a thin edge on the silhouette, not a filled green wall.
        vivid &= (mask.sum(1) <= max(4, 0.22 * mask.shape[1]))[:, None]
        if vivid.sum() >= 10 and vivid.any(1).mean() >= 0.26:
            return conflict if wide == "enemy" else "ally"
    if rows >= lower_rows and 0.009 < mask.mean() < upper and cols > 0.22:
        return conflict if wide == "enemy" else "ally"
    return wide


def balanced_cutoff(scope, cls):
    """Retain the 640 scope detector. Use the higher tied validation F1 cutoffs outside it."""
    return 0.25 if scope else (0.50, 0.30)[int(cls)]
