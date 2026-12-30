"""Screen-space HUD markers for offline review and a conservative ally veto.

Markers can belong to vehicles, obscured players or the death camera. They are
not evidence that a player is visible or that firing would be appropriate.
"""

from dataclasses import replace

import cv2
import numpy as np

_Y, _X = np.ogrid[-10:10, -9:9]
_DIAMOND = (abs(_X + 0.5) / 6.5 + abs(_Y + 0.5) / 8.5 <= 1).astype("uint8")
_BAR = np.ones((3, 7), np.uint8)
_SHORT_BAR = np.ones((3, 3), np.uint8)
# The local player's own magenta health bar is fixed at the bottom centre
# (measured 524..752 x 602..629 on native 1276x720 frames).  It is not an
# overhead target marker; ignore any bar fragment overlapping this HUD area.
_OWN_BAR = (520, 598, 758, 633)


def _own_hud_bar(x, y, w, h):
    left, top, right, bottom = _OWN_BAR
    return x < right and x + w > left and y < bottom and y + h > top


def _bars(blue, primary, other, *, short=False):
    # Colour dominance rejects grey walls. The two secondary channels are
    # similar in the HUD, unlike most grass, foliage and orange scenery.
    strength = cv2.subtract(primary, cv2.max(blue, other))
    mask = cv2.bitwise_and(
        cv2.compare(strength, 42, cv2.CMP_GT),
        cv2.compare(cv2.absdiff(blue, other), 47, cv2.CMP_LE),
    )
    # Keep the normal opening for wider fills. The smaller kernel can
    # retain attached noise that shifts their right edge or changes height.
    openings = [(_BAR, 7, 40)]
    if short:
        openings.append((_SHORT_BAR, 3, 6))
    for kernel, min_w, max_w in openings:
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        for contour in cv2.findContours(opened, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if min_w <= w <= max_w and 3 <= h <= 8 and not _own_hud_bar(
                    2 * x, 2 * y, 2 * w, 2 * h):
                # HP drains from the left. The right edge stays 38 full-res
                # pixels right of the diamond, even when digits split a bar.
                yield 2 * (x + w) - 38, 2 * y + h + 18


def _purple_strength(b, g, r):
    return cv2.subtract(cv2.min(b, r), g)


def _tip(image, x, y, team):
    # Allow three pixels of registration error around the expected centre.
    if not (12 <= x <= 1264 and 25 <= y <= 707):
        return None
    b, g, r = cv2.split(image[y - 13 : y + 13, x - 12 : x + 12])
    # Clip the brightest pixels so partial UI overlays do not shift the tip.
    if team == "purple":
        strength = _purple_strength(b, g, r)
    else:
        primary, other = (g, r) if team == "ally" else (r, g)
        strength = cv2.subtract(primary, cv2.max(b, other))
    colour = np.minimum(strength, 85)
    match = cv2.matchTemplate(colour, _DIAMOND, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(match)
    if score < 0.63:
        return None
    patch = colour[v : v + 20, u : u + 18]
    # A fading green marker can retain a sharp silhouette after losing
    # most of its colour. Require a stronger shape match for that case.
    minimum = 20 if team == "ally" and score >= 0.84 else 37
    if cv2.mean(patch, mask=_DIAMOND)[0] < minimum:
        return None
    # Vertical pipes or lettering can correlate with the template. The
    # coloured region must taper at both ends, even before clipping.
    core = strength[v + 2 : v + 18, u + 3 : u + 15]
    middle = core[6:10].mean()
    if max(core[:3].mean(), core[-3:].mean()) > 0.72 * middle:
        return None
    return x + u - 3, y + v - 3 + 8, team


def _validate_image(image):
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.shape != (720, 1276, 3)
    ):
        raise ValueError("Expected a 1276×720 uint8 BGR image")


def _half_channels(image):
    return cv2.split(cv2.resize(image, (638, 360), interpolation=cv2.INTER_AREA))


def _marker_tips(image, channels, *, short_red=False):
    b, g, r = channels
    found = set()
    for team, primary, other, short in (
        ("ally", g, r, False), ("enemy", r, g, short_red)
    ):
        for x, y in _bars(b, primary, other, short=short):
            tip = _tip(image, x, y, team)
            if tip is not None:
                found.add(tip)
    return sorted(found)


def markers(image):
    """Return (x, y, 'ally'|'enemy') at diamond bottom tips on a 1276×720 BGR frame."""
    _validate_image(image)
    return _marker_tips(image, _half_channels(image))


def overlaps_tip(p, u, v):
    # At close range the model can include part of the HUD in the box.
    # Require the tip to overlap the upper body near its horizontal centre.
    x, y, X, Y = p.body
    if not p.head and x + 0.25 * (X - x) <= u <= X - 0.25 * (X - x):
        # A torso detection can include the whole diamond over the helmet.
        return y - 8 <= v <= y + min(22, (Y - y) / 3)
    if not (
        x + 0.16 * (X - x) <= u <= X - 0.16 * (X - x)
        and y - 8 <= v <= y + min(15, 0.27 * (Y - y))
    ):
        return False
    if not p.head:
        return True
    a, b, A, B = p.head
    return a <= u <= A and b - 10 <= v <= b + min(15, 0.7 * (B - b))


def aligned_tip(p, u, v):
    if p.head:
        x, y, X, Y = p.head
        if x <= u <= X and y - 10 <= v <= y + min(8, 0.35 * (Y - y)):
            return True
    return overlaps_tip(p, u, v)


def obscured_zero(image, body, bodies, ring):
    """A red splash may merge with the bottom of the diamond during a fall."""
    x, y, X, _ = body
    cx = (x + X) / 2
    # Localise the single digit first. Its centre sits 18 px above the icon.
    radius = min(24, int(0.35 * (X - x)))
    left, top = max(0, round(cx) - radius - 5), max(0, round(y) - 48)
    window = image[top : max(0, round(y) - 10), left : round(cx) + radius + 5]
    if window.shape[0] < ring.shape[0] or window.shape[1] < ring.shape[1]:
        return False
    gray = cv2.cvtColor(window, cv2.COLOR_BGR2GRAY)
    match = cv2.matchTemplate(gray, ring, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(match)
    mx, my = left + u + 5, top + v + 24
    if (
        score < 0.82
        or abs(mx - cx) > radius
        or not y - 24 <= my <= y + 4
        or not (12 <= mx <= image.shape[1] - 40 and 24 <= my <= image.shape[0] - 2)
        or any(
            abs((a + A) / 2 - mx) < abs(cx - mx) and abs(t - my) < 45
            for a, t, A, _, _ in bodies
        )
    ):
        return False
    b, g, r = cv2.split(image[my - 24 : my + 2, mx - 12 : mx + 40])
    strength = cv2.subtract(r, cv2.max(b, g))
    # Reject another digit beside the zero, or a remaining red HP segment.
    digits = cv2.cvtColor(
        image[my - 22 : my - 14, mx - 10 : mx + 10], cv2.COLOR_BGR2GRAY
    )
    if (
        digits[:, :5].std() > 8
        or digits[:, -5:].std() > 8
        or np.count_nonzero(strength[2:10, 32:50] > 35) >= 8
    ):
        return False
    upper = np.minimum(strength[12:26, 1:23], 55)
    mask = _DIAMOND[:10]
    match = cv2.matchTemplate(upper, mask, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(match)
    return score >= 0.78 and cv2.mean(upper[v : v + 10, u : u + 18], mask=mask)[0] >= 35


def short_ally(image, p):
    """A low-HP bar can be narrower than the normal half-resolution opening."""
    x, y, X, _ = map(round, p.head or p.body)
    # Only inspect the expected right end of the bar next to this head.
    # The diamond below it must independently agree with the same player.
    left, top = max(0, x + 17), max(0, y - 51)
    roi = image[top : max(0, y + 3), left : X + 47]
    if not roi.size:
        return False
    b, g, r = cv2.split(roi)
    mask = (cv2.subtract(g, cv2.max(b, r)) > 42) & (cv2.absdiff(b, r) <= 47)
    opened = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 3), np.uint8)
    )
    for contour in cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        u, v, w, h = cv2.boundingRect(contour)
        if 4 <= w < 14 and 7 <= h <= 16:
            tip = _tip(image, left + u + w - 38, top + v + h // 2 + 18, "ally")
            if tip and aligned_tip(p, *tip[:2]):
                return True
    return False


def _purple_bars(image, *, channels=None):
    """Yield full-res purple enemy/vehicle health bars as (x, y, w, h)."""
    b, g, r = _half_channels(image) if channels is None else channels
    strength = _purple_strength(b, g, r)
    mask = (
        (strength > 43)
        & (r >= 95)
        & (b >= 95)
        & (g <= 145)
        & (cv2.absdiff(r, b) <= 95)
    ).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _BAR)
    for contour in cv2.findContours(mask, cv2.RETR_LIST,
                                    cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if 7 <= w <= 40 and 3 <= h <= 8 and not _own_hud_bar(
                2 * x, 2 * y, 2 * w, 2 * h):
            yield 2 * x, 2 * y, 2 * w, 2 * h


def _purple_labels(image, channels):
    for bx, by, bw, bh in _purple_bars(image, channels=channels):
        tip = _tip(image, bx + bw - 38, by + bh // 2 + 18, "purple")
        yield (bx, by, bw, bh), tip


def live_markers(image):
    """Read live tips, including short red fills, and purple bar/diamond labels."""
    _validate_image(image)
    channels = _half_channels(image)
    return (_marker_tips(image, channels, short_red=True),
            list(_purple_labels(image, channels)))


def _tip_owners(players, tip):
    # A nearby ally, unpaired body, or overlapping head can own the HUD
    # too. Consider them even when they are ineligible for enemy marks.
    u, v, _ = tip
    return [i for i, p in enumerate(players) if aligned_tip(p, u, v)]


def protection_evidence(image, players, tips=None, *, purple_labels=None):
    """Return (protection state, direct enemy evidence) for each player.

    The default scan uses standard-width fills. Live callers pass their
    precomputed tips, which also include short red fills.
    """
    _validate_image(image)
    if not any(p.team in ("enemy", "unknown") and p.head for p in players):
        return [(None, False)] * len(players)
    if tips is None or purple_labels is None:
        channels = _half_channels(image)
        if tips is None:
            tips = _marker_tips(image, channels)
        if purple_labels is None:
            purple_labels = _purple_labels(image, channels)
    red_owners = set()
    for tip in tips:
        if tip[2] == "enemy" and len(owners := _tip_owners(players, tip)) == 1:
            red_owners.add(owners[0])
    purple_owners, purple_possible = set(), set()
    paired_bars, bare_bars = [], []
    for bar, tip in purple_labels:
        if tip is None:
            bare_bars.append(bar)
            continue
        paired_bars.append(bar)
        owners = _tip_owners(players, tip)
        purple_possible.update(owners)
        if len(owners) == 1:
            purple_owners.add(owners[0])
    # Digits can split a single bar. Apply the paired tip's scope to the
    # left fragment too when it fits inside the same 80 px bar footprint.
    bare_bars = [
        (x, y, w, h) for x, y, w, h in bare_bars
        if not any(
            bx + bw - 80 <= x and x + w <= bx
            and abs(y + h / 2 - by - bh / 2) <= 3
            for bx, by, bw, bh in paired_bars
        )
    ]
    result = []
    for i, p in enumerate(players):
        if p.team not in ("enemy", "unknown") or not p.head:
            result.append((None, False))
            continue
        x, y, X, _ = p.head
        # A nearby purple bar is enough to veto an unprotected reading. It
        # takes a separately aligned diamond to supply a new team vote.
        purple = i in purple_possible or any(
            bx + bw >= x - 8 and bx <= X + 8
            and y - 36 <= by + bh <= y + 12
            for bx, by, bw, bh in bare_bars
        )
        red = i in red_owners
        result.append((True if purple else False if red else None,
                       red or i in purple_owners))
    return result


def protected_states(image, players, tips=None):
    """Return per-player protection states, or None when unreadable."""
    return [protected for protected, _ in protection_evidence(image, players, tips)]


def veto_allies(image, players, *, tips=None):
    """A matched green bar and tip can veto a target, never create one."""
    if (
        not isinstance(image, np.ndarray)
        or image.shape != (720, 1276, 3)
        or image.dtype != np.uint8
        or not any(p.team in ("enemy", "unknown") for p in players)
    ):
        return players
    if tips is None:
        tips = markers(image)
    ally_tips = [(x, y) for x, y, team in tips if team == "ally"]
    checked = []
    for p in players:
        if p.team in ("enemy", "unknown") and (
            any(aligned_tip(p, u, v) for u, v in ally_tips) or short_ally(image, p)
        ):
            p = replace(p, team="conflict" if p.team == "enemy" else "ally")
        checked.append(p)
    return checked


def delayed_ally(before, image, old, player):
    """Veto an apparent target after a large pan with lagging HUD overlays.

    Check static texture on opposite sides below the face. The current green
    tip must have stayed near the previous ally in X but followed the new Y.
    This is only ambiguous evidence, never a new team assignment.
    """
    if (
        old.team != "ally" or player.team != "unknown" or not player.head
        or player.life != "likely_alive" or player.exposed or old.exposed
        or image.shape != (720, 1276, 3) or before.shape != image.shape
    ):
        return False
    x, y, X, Y = player.body
    a, b, A, B = old.body
    cx, prior = round((x + X) / 2), round((a + A) / 2)
    dx = cx - prior
    if not (
        72 <= abs(dx) <= 235 and 200 <= cx <= 1075 and 155 <= prior <= 1120
        and 26 <= Y - y <= 96 and 0.67 * (B - b) <= Y - y <= 1.45 * (B - b)
        and 0.65 * (A - a) <= X - x <= 1.5 * (A - a)
        and abs(y - b) < 0.9 * (B - b) and 170 < y <= 460
    ):
        return False
    tips = [(u, v) for u, v, team in markers(image) if team == "ally"]
    if len(tips) != 1 or abs(tips[0][0] - prior) > 0.32 * abs(dx) or abs(tips[0][1] - y) > 12:
        return False
    if not any(t == "ally" and aligned_tip(old, u, v) for u, v, t in markers(before)):
        return False
    top = round(y + (Y - y) * 0.67)
    for left in (cx - 110, cx + 20):
        patch = cv2.cvtColor(image[top:top+52, left:left+66], cv2.COLOR_BGR2GRAY)
        ref = cv2.cvtColor(
            before[top-12:top+64, left-dx-33:left-dx+99], cv2.COLOR_BGR2GRAY
        )
        if patch.std() < 7:
            return False
        scores = cv2.matchTemplate(ref, patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(scores)
        if best < 0.84 or abs(u - 33) > 14 or abs(v - 12) > 6:
            return False
    return True
