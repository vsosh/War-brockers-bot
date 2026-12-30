"""Network-guided enemy verification and localization in small projected crops.

WebSocket telemetry supplies exact remote positions, velocities, team and HP.
This module projects each hostile track's head/body through the calibrated
pinhole ``Camera``, plans one bounded square crop per plausible target, and
matches detector boxes inside that crop.  The resulting ``Mark`` objects carry
a deterministic ``uid`` binding and the capture timestamp ``camera.at``.

Heavy ``assist``/torch model imports are lazy: importing this module only pulls
in stdlib and ``world3d.model``.  OpenCV/numpy are imported inside the pixel
evidence helpers that use them.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, dist as _dist, hypot, isfinite, radians, sin
import time

from .model import BODY_HEIGHT, HEAD_HEIGHT, Mark

# Match assist.markers purple and red bar colour dominance rules.  Own purple
# HUD bar footprint on native 1276x720 frames (x0, y0, x1, y1).
_OWN_BAR = (520, 598, 758, 633)
_SCREEN_MARGIN = 32.0


@dataclass(frozen=True)
class GuidedTarget:
    uid: int
    pos: tuple[float, float, float]
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    team: str = "enemy"
    hp: int | None = None
    at: float | None = None


@dataclass(frozen=True)
class CropSpec:
    """One planned square crop.  ``hx``/``hy``/``cx`` are ORIGINAL image coords."""

    uid: int
    x0: int
    y0: int
    size: int
    hx: float
    hy: float
    head_r_px: float
    height_px: float
    team: str = "enemy"
    cx: float = 0.0
    feet_y: float = 0.0
    dist: float = 0.0
    hp: int | None = None
    at: float = 0.0

    @property
    def x1(self) -> int:
        return self.x0 + self.size

    @property
    def y1(self) -> int:
        return self.y0 + self.size

    @property
    def side(self) -> int:
        return self.size

    @property
    def local_hx(self) -> float:
        return self.hx - self.x0

    @property
    def local_hy(self) -> float:
        return self.hy - self.y0


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def targets_from_tracks(tracks, actor_infos=(), now=None, default_team="enemy"):
    """Convert ``Track`` objects plus optional ``ActorInfo`` team/HP facts.

    ``actor_infos`` override ``team`` (when not ``unknown``) and ``hp`` (when
    present).  Tracks still labelled ``unknown`` fall back to ``default_team``.
    Velocity extrapolation to ``now`` is applied once (bounded to 0.5 s).
    """
    infos = {}
    for info in actor_infos or ():
        uid = _get(info, "uid")
        if uid is not None:
            infos[uid] = info
    out = []
    for track in tracks or ():
        uid = _get(track, "uid")
        pos = _get(track, "pos")
        if uid is None or pos is None:
            continue
        info = infos.get(uid)
        team = _get(track, "team") or "unknown"
        info_team = _get(info, "team") if info is not None else None
        if info_team in ("ally", "enemy", "conflict"):
            team = info_team
        elif team == "unknown":
            team = default_team
        hp = _get(track, "hp")
        if info is not None and _get(info, "hp") is not None:
            hp = _get(info, "hp")
        velocity = tuple(_get(track, "velocity") or (0.0, 0.0, 0.0))
        at = _get(track, "at")
        pos = tuple(float(v) for v in pos)
        target_at = at
        if now is not None and at is not None and isfinite(at):
            dt = min(0.5, max(0.0, float(now) - float(at)))
            if dt and any(velocity):
                pos = tuple(p + dt * v for p, v in zip(pos, velocity))
            target_at = float(now)
        out.append(GuidedTarget(int(uid), pos, velocity, team, hp, target_at))
    return out


def _coerce_target(t):
    return GuidedTarget(
        uid=int(_get(t, "uid")),
        pos=tuple(float(v) for v in _get(t, "pos")),
        velocity=tuple(float(v) for v in (_get(t, "velocity") or (0, 0, 0))),
        team=_get(t, "team") or "unknown",
        hp=_get(t, "hp"),
        at=_get(t, "at"),
    )


def _project_raw(camera, pos):
    """Pinhole projection matching Camera.project, without screen clipping.

    Returns (u, v, depth_z), or None when behind the camera plane.
    """
    dx = pos[0] - camera.pos[0]
    dy = pos[1] - camera.pos[1]
    dz = pos[2] - camera.pos[2]
    yaw = radians(camera.yaw)
    pitch = radians(camera.pitch)
    cp = cos(pitch)
    z = dx * sin(yaw) * cp + dy * sin(pitch) + dz * cos(yaw) * cp
    if z <= 0.05:
        return None
    xr = dx * cos(yaw) - dz * sin(yaw)
    yr = -dx * sin(yaw) * sin(pitch) + dy * cp - dz * cos(yaw) * sin(pitch)
    return camera.cx + camera.focal * xr / z, camera.cy - camera.focal * yr / z, z


def _extrapolated_pos(target, now):
    pos = target.pos
    at = target.at
    if at is not None and isfinite(at) and target.velocity and any(target.velocity):
        dt = min(0.35, max(-0.05, float(now) - float(at)))
        if dt:
            return tuple(p + dt * v for p, v in zip(pos, target.velocity))
    return pos


def plan_crops(
    camera,
    targets,
    width=1276,
    height=720,
    min_size=96,
    max_size=256,
    margin_factor=1.6,
    *,
    include_unknown=False,
):
    """Plan one square crop per eligible network target.

    Only ``team == "enemy"`` (or ``"unknown"`` with ``include_unknown=True``)
    and alive (``hp is None or hp > 0``) targets are considered.  Crops are
    clamped inside the frame and sized ``margin_factor * expected_body_height``
    clamped to ``[min_size, max_size]`` so both body and overhead bar fit.
    """
    side_cap = max(1, min(int(max_size), int(width), int(height)))
    side_floor = max(1, min(int(min_size), side_cap))
    plans = []
    for item in targets or ():
        t = _coerce_target(item)
        if t.team == "unknown" and not include_unknown:
            continue
        if t.team not in ("enemy", "unknown"):
            continue
        if t.hp is not None and t.hp <= 0:
            continue
        feet = _extrapolated_pos(t, camera.at)
        head = (feet[0], feet[1] + HEAD_HEIGHT, feet[2])
        mid = (feet[0], feet[1] + 0.5 * BODY_HEIGHT, feet[2])
        hp_uv = _project_raw(camera, head)
        fp_uv = _project_raw(camera, feet)
        if hp_uv is None or fp_uv is None:
            continue
        hx, hy, _ = hp_uv
        fx, fy, _ = fp_uv
        m = _SCREEN_MARGIN
        if (max(hx, fx) < -m or min(hx, fx) > width + m
                or max(hy, fy) < -m or min(hy, fy) > height + m):
            continue
        # Also allow a slightly offscreen head when the body centre is onscreen.
        if not (-m <= fx <= width + m or -m <= hx <= width + m):
            continue
        d = max(0.5, _dist(camera.pos, feet))
        height_px = camera.focal * BODY_HEIGHT / d
        head_r_px = max(3.0, camera.focal * 0.16 / d)
        side = int(round(height_px * margin_factor))
        side = max(side_floor, min(side_cap, side))
        mid_uv = _project_raw(camera, mid)
        mid_y = mid_uv[1] if mid_uv is not None else 0.5 * (hy + fy)
        center_x = 0.5 * (hx + fx)
        center_y = 0.5 * (hy + mid_y)
        x0 = int(round(center_x - side / 2))
        y0 = int(round(center_y - side / 2))
        x0 = max(0, min(max(0, int(width) - side), x0))
        y0 = max(0, min(max(0, int(height) - side), y0))
        plans.append(CropSpec(
            uid=t.uid, x0=x0, y0=y0, size=side,
            hx=float(hx), hy=float(hy), head_r_px=float(head_r_px),
            height_px=float(height_px), team=t.team,
            cx=float(center_x), feet_y=float(fy), dist=float(d), hp=t.hp,
            at=float(camera.at),
        ))
    return plans


def _overlaps_own_bar(x0, y0, x1, y1):
    a, b, c, d = _OWN_BAR
    return x0 < c and x1 > a and y0 < d and y1 > b


def find_purple_bars(im, region=None):
    """Find purple health-bar fills in ``im`` (BGR) using markers.py thresholds.

    ``region`` is optional ``(x0, y0, x1, y1)`` bounds in image coordinates.
    Returns ``(x1, y1, x2, y2)`` boxes in ORIGINAL image coordinates.
    """
    import cv2
    import numpy as np

    h, w = im.shape[:2]
    rx0, ry0, rx1, ry1 = (0, 0, w, h) if region is None else region
    rx0, ry0 = max(0, int(rx0)), max(0, int(ry0))
    rx1, ry1 = min(w, int(rx1)), min(h, int(ry1))
    if rx1 <= rx0 or ry1 <= ry0:
        return []
    roi = im[ry0:ry1, rx0:rx1]
    b, g, r = cv2.split(roi)
    # markers.py _purple_strength: min(b, r) - g, saturating uint8.
    strength = cv2.subtract(cv2.min(b, r), g)
    mask = (
        (strength > 43)
        & (r >= 95)
        & (b >= 95)
        & (g <= 145)
        & (cv2.absdiff(r, b) <= 95)
    ).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 7), np.uint8))
    boxes = []
    for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, cw, ch = cv2.boundingRect(contour)
        if not (6 <= cw <= 96 and 2 <= ch <= 18):
            continue
        box = (rx0 + x, ry0 + y, rx0 + x + cw, ry0 + y + ch)
        if not _overlaps_own_bar(*box):
            boxes.append(box)
    return boxes


def _purple_near_head(box, head_box):
    bx0, by0, bx1, by1 = box
    x, y, X, _ = head_box
    return bx1 >= x - 8 and bx0 <= X + 8 and y - 36 <= by1 and by0 <= y + 12


def _red_bar_above(im, head_box):
    """Detect an enemy red HP bar fill directly above this head."""
    import cv2
    import numpy as np

    x, y, X, _ = head_box
    hw = max(4.0, X - x)
    h, w = im.shape[:2]
    cx = 0.5 * (x + X)
    left = max(0, int(round(min(x, cx - 0.8 * hw) - 12)))
    right = min(w, int(round(max(X, cx + 0.8 * hw) + 12)))
    top = max(0, int(round(y - 52)))
    bottom = min(h, int(round(y + 10)))
    if right - left < 8 or bottom - top < 4:
        return False
    roi = im[top:bottom, left:right]
    b, g, r = cv2.split(roi)
    strength = cv2.subtract(r, cv2.max(b, g))
    mask = (
        (strength > 42)
        & (cv2.absdiff(b, g) <= 47)
    ).astype("uint8")
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 5), np.uint8))
    for contour in cv2.findContours(opened, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        ux, uy, uw, uh = cv2.boundingRect(contour)
        ux0, uy1 = left + ux, top + uy + uh
        ux1 = ux0 + uw
        if not (6 <= uw <= 96 and 2 <= uh <= 14):
            continue
        if abs(0.5 * (ux0 + ux1) - cx) > max(16.0, 0.65 * hw):
            continue
        if not (y - 48 <= uy1 <= y + 10):
            continue
        if not _overlaps_own_bar(ux0, top + uy, ux1, uy1):
            return True
    return False


def _box4(value):
    if value is None:
        return None
    vals = tuple(float(v) for v in value[:4])
    if len(vals) != 4 or not all(isfinite(v) for v in vals):
        return None
    x0, y0, x1, y1 = vals
    if not (x1 > x0 and y1 > y0):
        return None
    return x0, y0, x1, y1


def _parse_candidate(c):
    """Normalize dict, Player-like object, or (box[, head, score]) tuple."""
    body = head = team = None
    score = None
    if isinstance(c, dict) or hasattr(c, "body"):
        body = _get(c, "body")
        head = _get(c, "head")
        score = _get(c, "score")
        team = _get(c, "team")
    elif isinstance(c, (tuple, list)):
        if len(c) >= 1 and isinstance(c[0], (tuple, list)):
            body = c[0]
            head = c[1] if len(c) > 1 and c[1] is not None and isinstance(c[1], (tuple, list)) else None
            score = c[2] if len(c) > 2 and isinstance(c[2], (int, float)) else None
        else:
            body = c
    body_box = _box4(body)
    head_box = _box4(head)
    if score is None and isinstance(body, (tuple, list)) and len(body) >= 5:
        try:
            score = float(body[4])
        except (TypeError, ValueError):
            score = None
    if score is None:
        score = 1.0
    try:
        score = float(score)
    except (TypeError, ValueError):
        return None
    if body_box is None or not isfinite(score):
        return None
    return body_box, head_box, score, team


def _derived_head(body_box):
    x0, y0, x1, y1 = body_box
    bh = y1 - y0
    bw = x1 - x0
    hh = 0.20 * bh
    hw = min(bw, max(hh * 1.15, 0.36 * bw))
    cx = 0.5 * (x0 + x1)
    return (cx - 0.5 * hw, y0, cx + 0.5 * hw, y0 + hh)


def _center(box):
    return 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def _image_degraded(im, head_box):
    if im is None or not hasattr(im, "shape"):
        return False
    h, w = im.shape[:2]
    x0 = max(0, int(head_box[0]))
    y0 = max(0, int(head_box[1]))
    x1 = min(w, int(round(head_box[2])))
    y1 = min(h, int(round(head_box[3])))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return True
    roi = im[y0:y1, x0:x1]
    if roi.size == 0:
        return True
    return bool(roi.mean() < 2.0 and roi.std() < 0.8)


def evaluate_crop(
    crop_spec,
    candidates,
    purple_boxes=(),
    image=None,
    *,
    strict_protection=True,
    min_score=0.2,
    tolerance_px=None,
) -> tuple[Mark | None, str]:
    """Match detector candidates in one crop and build a bound ``Mark``.

    ``candidates`` boxes are in ORIGINAL image coordinates.  Accepted items are
    dicts (``body``, optional ``head``, ``score``, ``team``), Player-like objects,
    ``(body, head, score)`` tuples, or raw ``(x1, y1, x2, y2[, score])`` boxes.

    Protection policy:
      * matching purple bar above/over the head -> ``protected=True``;
      * else with ``strict_protection=True``: red bar evidence -> ``False``,
        otherwise ``None`` (matches ``assist.markers.protection_evidence``);
      * else with ``strict_protection=False``: no purple -> ``False`` unless the
        head region is missing/degraded in ``image`` (then ``None``).
    Team is ``"enemy"`` for network-confirmed enemy targets.  For ``"unknown"``
    targets team stays ``"unknown"`` unless positive red-bar evidence is found.
    """
    parsed = []
    saw_score_reject = False
    saw_ally_reject = False
    for raw in candidates or ():
        item = _parse_candidate(raw)
        if item is None:
            continue
        body, head, score, team_hint = item
        if score < min_score:
            saw_score_reject = True
            continue
        if team_hint in ("ally", "conflict"):
            saw_ally_reject = True
            continue
        bw = body[2] - body[0]
        bh = body[3] - body[1]
        if bw / bh > 1.35:
            continue
        if not (0.28 * crop_spec.height_px <= bh <= 3.2 * crop_spec.height_px):
            continue
        if head is None:
            head = _derived_head(body)
            hcx, hcy = _center(head)
        else:
            hcx, hcy = _center(head)
            # Explicit head must sit near the top of its body box.
            if not (body[0] - 0.25 * bw <= hcx <= body[2] + 0.25 * bw
                    and body[1] - 0.15 * bh <= hcy <= body[1] + 0.48 * bh):
                head = _derived_head(body)
                hcx, hcy = _center(head)
        d = hypot(hcx - crop_spec.hx, hcy - crop_spec.hy)
        tol = (float(tolerance_px) if tolerance_px is not None
               else max(1.6 * crop_spec.head_r_px, 0.28 * crop_spec.height_px))
        if d > tol:
            continue
        # Expected body box overlap sanity: keep off-centre fragments of other players out.
        if abs(hcx - crop_spec.hx) > max(2.2 * crop_spec.head_r_px, 0.30 * crop_spec.height_px):
            continue
        parsed.append((d, -score, body, head, score))

    if not parsed:
        if saw_ally_reject:
            return None, "ally_candidate"
        if saw_score_reject:
            return None, "low_score"
        if candidates:
            return None, "far"
        return None, "no_candidates"

    parsed.sort(key=lambda row: (row[0], row[1]))
    best = parsed[0]
    for other in parsed[1:]:
        if _iou(best[2], other[2]) >= 0.45:
            continue  # duplicate detector view of the same torso
        if best[0] >= 0.60 * other[0]:
            return None, "ambiguous"

    _, _, body, head, _ = best
    hx1, hy1, hx2, hy2 = head

    purple_list = list(purple_boxes) if purple_boxes else []
    if image is not None:
        region = (max(0, int(hx1 - 48)), max(0, int(hy1 - 52)),
                  min(image.shape[1], int(hx2 + 48)), min(image.shape[0], int(hy2 + 16)))
        purple_list.extend(b for b in find_purple_bars(image, region) if b not in purple_list)
    is_purple = any(_purple_near_head(box, head) for box in purple_list)

    red_evidence = False
    if image is not None:
        red_evidence = _red_bar_above(image, head)

    if is_purple:
        protected = True
    elif red_evidence:
        protected = False
    elif strict_protection:
        protected = None
    else:
        protected = None if _image_degraded(image, head) else False

    if crop_spec.team == "enemy":
        team = "enemy"
    else:
        team = "enemy" if red_evidence else "unknown"

    mark = Mark(head=(hx1, hy1, hx2, hy2), team=team, alive=True, at=float(crop_spec.at),
                protected=protected, uid=int(crop_spec.uid))
    return mark, "ok"


def mark_from_candidates(
    crop_spec,
    candidates,
    purple_boxes=(),
    image=None,
    *,
    strict_protection=True,
    min_score=0.2,
    tolerance_px=None,
) -> Mark | None:
    """Thin wrapper around ``evaluate_crop`` returning only the ``Mark``."""
    mark, _ = evaluate_crop(
        crop_spec, candidates, purple_boxes, image,
        strict_protection=strict_protection, min_score=min_score,
        tolerance_px=tolerance_px,
    )
    return mark


def _candidates_from_raw(raw):
    """Accept either candidate list or assist.detect.predict (bodies, heads)."""
    if raw is None:
        return []
    if isinstance(raw, dict) or hasattr(raw, "body"):
        return [raw]
    if (isinstance(raw, (tuple, list)) and raw
            and isinstance(raw[0], (int, float))):
        return [raw]
    if (isinstance(raw, tuple) and len(raw) == 3
            and isinstance(raw[0], (tuple, list))):
        return [raw]
    if (isinstance(raw, tuple) and len(raw) == 2
            and isinstance(raw[0], (list, tuple)) and isinstance(raw[1], (list, tuple))
            and (not raw[0] or isinstance(raw[0][0], (int, float)))):
        bodies, heads = raw
        out = []
        for b in bodies:
            box = _box4(b)
            if box is None:
                continue
            bw, bh = box[2] - box[0], box[3] - box[1]
            cx = 0.5 * (box[0] + box[2])
            linked = None
            best_h = -1.0
            for h in heads:
                hb = _box4(h)
                if hb is None:
                    continue
                hcx, hcy = _center(hb)
                if box[0] - 0.1 * bw <= hcx <= box[2] + 0.1 * bw and box[1] - 0.12 * bh <= hcy <= box[1] + 0.5 * bh:
                    hs = float(h[4]) if len(h) >= 5 else 1.0
                    if hs > best_h:
                        best_h = hs
                        linked = list(h[:4])
            bs = float(b[4]) if len(b) >= 5 else 1.0
            out.append({
                "body": list(box),
                "head": linked,
                "score": min(bs, best_h) if linked is not None else bs,
            })
        return out
    return list(raw)


def _default_crop_detect(patch, spec, model, input_size):
    """One YOLO pass on the existing assist.detect registry; lazy imports."""
    from assist.detect import predict

    bodies, heads = predict(patch, model, input_size, spec.x0, spec.y0)
    return _candidates_from_raw((bodies, heads))


def _los_clear(scene, visible_fn, origin, chest):
    checker = visible_fn
    if checker is None and scene is not None:
        checker = getattr(scene, "visible", None)
    if checker is None:
        return True
    try:
        return bool(checker(origin, chest))
    except Exception:
        return True


def detect_guided(
    im,
    camera,
    targets,
    scene=None,
    visible_fn=None,
    include_unknown=False,
    strict_protection=True,
    min_score=0.2,
    *,
    detect_fn=None,
    model="skins",
    input_size=320,
    check_los=False,
    max_targets=8,
    min_size=96,
    max_size=256,
    margin_factor=1.6,
    purple_boxes=None,
):
    """Verify and localize network enemies inside per-target projected crops.

    ``detect_fn``, when supplied, is called as ``detect_fn(patch, crop_spec)``
    (or ``detect_fn(patch)`` if it only accepts one argument) and returns
    candidates in ORIGINAL image coordinates (a list of dicts/objects/tuples,
    or a ``predict``-style ``(bodies, heads)`` pair).  When ``detect_fn`` is
    ``None`` each crop runs one ``assist.detect.predict(patch, model, input_size,
    x0, y0)`` pass reusing the existing model registry/engine.
    """
    started = time.perf_counter()
    h, w = (im.shape[:2] if hasattr(im, "shape") else (720, 1276))
    reasons = {}
    marks = []

    prepared = []
    for item in targets or ():
        t = _coerce_target(item)
        if (visible_fn is not None or (check_los and scene is not None)):
            chest = (t.pos[0], t.pos[1] + 1.6, t.pos[2])
            if not _los_clear(scene, visible_fn, camera.pos, chest):
                reasons["occluded"] = reasons.get("occluded", 0) + 1
                continue
        prepared.append(t)
    if max_targets is not None:
        # Prioritize targets closest to the reticle before bounding detector cost.
        prepared.sort(key=lambda t: _reticle_dist(camera, t, w, h))
        prepared = prepared[:max(0, int(max_targets))]

    plans = plan_crops(
        camera, prepared, width=w, height=h,
        min_size=min_size, max_size=max_size, margin_factor=margin_factor,
        include_unknown=include_unknown,
    )
    fn_arity = _detect_fn_arity(detect_fn) if detect_fn is not None else None
    for spec in plans:
        patch = im[spec.y0:spec.y1, spec.x0:spec.x1]
        if getattr(patch, "size", 0) == 0:
            reasons["empty_crop"] = reasons.get("empty_crop", 0) + 1
            continue
        if detect_fn is None:
            raw = _default_crop_detect(patch, spec, model, input_size)
        elif fn_arity is not None and fn_arity <= 1:
            raw = detect_fn(patch)
        else:
            raw = detect_fn(patch, spec)
        cands = _candidates_from_raw(raw)
        mark, reason = evaluate_crop(
            spec, cands, purple_boxes=purple_boxes or (), image=im,
            strict_protection=strict_protection, min_score=min_score,
        )
        reasons[reason] = reasons.get(reason, 0) + 1
        if mark is None:
            continue
        # Avoid binding two different uids to the same detected head.
        duplicate_idx = next(
            (i for i, m in enumerate(marks) if _iou(m.head, mark.head) >= 0.5), None)
        if duplicate_idx is not None:
            reasons["cross_duplicate"] = reasons.get("cross_duplicate", 0) + 1
            continue
        marks.append(mark)

    meta = {
        "planned": len(plans),
        "matched": len(marks),
        "protected_true": sum(m.protected is True for m in marks),
        "protected_false": sum(m.protected is False for m in marks),
        "reasons": reasons,
        "ms": round((time.perf_counter() - started) * 1000.0, 3),
    }
    return marks, meta


def _detect_fn_arity(fn):
    import inspect

    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return 2
    if any(p.kind == p.VAR_POSITIONAL for p in params):
        return 2
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return min(2, len(positional))


def _reticle_dist(camera, target, width, height):
    uv = _project_raw(camera, (target.pos[0], target.pos[1] + HEAD_HEIGHT, target.pos[2]))
    if uv is None:
        return float("inf")
    return hypot(uv[0] - width / 2, uv[1] - height / 2)
