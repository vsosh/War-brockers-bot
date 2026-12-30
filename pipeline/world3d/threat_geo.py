"""Geometric pre-shot aim threat and perpendicular dodge helpers."""

from __future__ import annotations

from math import atan2, cos, degrees, hypot, radians, sin

from .model import BODY_HEIGHT, HEAD_HEIGHT, MOVE_RADIUS, forward

KEY_DIRECTIONS = (
    (("w",), 0.0),
    (("w", "d"), 45.0),
    (("d",), 90.0),
    (("s", "d"), 135.0),
    (("s",), 180.0),
    (("s", "a"), 225.0),
    (("a",), 270.0),
    (("w", "a"), 315.0),
)


def norm3(v):
    n = hypot(*v)
    if n <= 1e-12:
        return (0.0, 0.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def ray_to_body_threat(origin, facing, local_feet, *,
                       height=2.5, max_err_deg=1.0, max_miss_m=None):
    """Return (is_threat, info) using angle from aim ray to body center segment."""
    ox, oy, oz = origin
    fx, fy, fz = norm3(facing)
    lx, ly, lz = local_feet
    rx, rz = lx - ox, lz - oz
    h2 = fx * fx + fz * fz
    h = max(hypot(fx, fz), 1e-9)
    if h2 < 1e-10:
        along = (lx - ox) * fx + (ly + height * 0.5 - oy) * fy + (lz - oz) * fz
        qy = min(max(oy, ly), ly + height)
        q = (ox, qy, oz)
        vx, vy, vz = q[0] - ox, q[1] - oy, q[2] - oz
        along = vx * fx + vy * fy + vz * fz
        perp = hypot(vx - along * fx, vy - along * fy, vz - along * fz)
    else:
        t_h = (rx * fx + rz * fz) / h2
        ray_y_at_lateral = oy + (t_h / h) * fy
        y_local = min(max(ray_y_at_lateral - ly, 0.0), height)
        q = (lx, ly + y_local, lz)
        vx, vy, vz = q[0] - ox, q[1] - oy, q[2] - oz
        along = vx * fx + vy * fy + vz * fz
        perp = hypot(vx - along * fx, vy - along * fy, vz - along * fz)
    err_deg = degrees(atan2(perp, along)) if along > 0 else 180.0
    ok = bool(along > 0 and err_deg <= max_err_deg
              and (max_miss_m is None or perp <= max_miss_m))
    return ok, {"err_deg": err_deg, "miss_m": perp, "along_m": along, "q": q}


def lateral_dodge_dirs(facing):
    """Two unit horizontal vectors perpendicular to the threat's aim ray."""
    fx, _, fz = norm3(facing)
    n = hypot(fx, fz)
    if n <= 1e-9:
        return ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
    return ((fz / n, 0.0, -fx / n), (-fz / n, 0.0, fx / n))


def world_dir_to_keys(camera_yaw_deg, direction):
    """Map a world XZ movement direction to camera-relative WASD key tuple."""
    dx, dz = direction[0], direction[2]
    if hypot(dx, dz) <= 1e-9:
        return ()
    world_yaw = degrees(atan2(dx, dz)) % 360.0
    rel = (world_yaw - camera_yaw_deg) % 360.0
    best = min(KEY_DIRECTIONS, key=lambda item: (abs(((rel - item[1] + 180) % 360) - 180), 0 if item[1] == 0 else 1))
    return best[0]


def direction_is_free(scene, pos, direction, *, distance=1.4, radius=MOVE_RADIUS, height=BODY_HEIGHT):
    if scene is None or not hasattr(scene, "free"):
        return True
    end = (pos[0] + direction[0] * distance,
           pos[1] + direction[1] * distance,
           pos[2] + direction[2] * distance)
    try:
        if not scene.free(pos, end, radius, height):
            return False
        if hasattr(scene, "floors"):
            floors = scene.floors(end[0], end[2])
            if not any(abs(f - end[1]) <= 0.6 for f in floors):
                return False
        return True
    except Exception:
        return False


def keys_are_free(scene, pos, yaw, keys):
    angle = dict(KEY_DIRECTIONS).get(tuple(k.lower() for k in keys))
    return angle is not None and direction_is_free(scene, pos, forward(yaw + angle))


def choose_juke(camera_yaw_deg, local_pos, origin, facing, scene=None, *, prefer=None):
    """Pick perpendicular strafe keys away from a held aim ray, checking walls/floors."""
    d1, d2 = lateral_dodge_dirs(facing)
    pref_order = 1 if prefer == 1 else 0
    candidates = []
    for idx, d in enumerate((d1, d2)):
        free = direction_is_free(scene, local_pos, d)
        candidates.append((not free, (idx - pref_order) % 2, d))
    candidates.sort(key=lambda item: (item[0], item[1]))
    for blocked, _, d in candidates:
        if not blocked:
            keys = world_dir_to_keys(camera_yaw_deg, d)
            if keys_are_free(scene, local_pos, camera_yaw_deg, keys):
                return keys, d
    return (), None
