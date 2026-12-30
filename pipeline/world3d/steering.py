"""Reactive local steering fallback that never stalls on missing global A* routes."""

from __future__ import annotations

from math import atan2, cos, degrees, hypot, radians, sin

from .threat_geo import world_dir_to_keys

_OFFSETS = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 65.0, -65.0,
            90.0, -90.0, 120.0, -120.0, 160.0, -160.0, 180.0)


def _floor_ok(scene, a, b, max_step=0.75, max_drop=None):
    if max_drop is None:
        max_drop = max_step
    if scene is None or not hasattr(scene, "floors"):
        return True
    try:
        for frac in (0.5, 1.0):
            x = a[0] + (b[0] - a[0]) * frac
            z = a[2] + (b[2] - a[2]) * frac
            floors = scene.floors(x, z)
            # Pick the highest surface that is not above step height.
            below = [f for f in floors if f <= a[1] + max_step]
            if not below or a[1] - max(below) > max_drop:
                return False
        return True
    except Exception:
        return False


def steer_step(local_pos, target_pos, camera_yaw, scene, *,
               radius=0.28, height=1.8, probe=3.5, yaw_rate_deg=7.5, max_drop=0.75, step=0.35):
    """Pick camera-relative keys and heading dx toward target around obstacles.

    Returns ``(keys_upper_tuple, turn_dx_px, chosen_world_yaw_deg)``.  When no
    candidate probe is clean, returns empty keys with a turn toward the goal.
    """
    dx_w = target_pos[0] - local_pos[0]
    dz_w = target_pos[2] - local_pos[2]
    dist = hypot(dx_w, dz_w)
    if dist < 1e-4:
        return (), 0, float(camera_yaw)
    desired_yaw = degrees(atan2(dx_w, dz_w))
    use_len = min(probe, max(1.2, dist))

    key_dirs = {
        'w': (sin(radians(camera_yaw)), cos(radians(camera_yaw))),
        's': (-sin(radians(camera_yaw)), -cos(radians(camera_yaw))),
        'a': (-cos(radians(camera_yaw)), sin(radians(camera_yaw))),
        'd': (cos(radians(camera_yaw)), -sin(radians(camera_yaw))),
    }

    def _free_call(a_pt, b_pt):
        try:
            try:
                return bool(scene.free(a_pt, b_pt, radius, height, step)) if scene is not None and hasattr(scene, "free") else True
            except TypeError:
                return bool(scene.free(a_pt, b_pt, radius, height))
        except Exception:
            return False

    best = None
    for off in _OFFSETS:
        ang = radians(desired_yaw + off)
        ux, uz = sin(ang), cos(ang)
        end = (local_pos[0] + ux * use_len, local_pos[1], local_pos[2] + uz * use_len)
        free = _free_call(local_pos, end)
        if not free or not _floor_ok(scene, local_pos, end, max_drop=max_drop):
            continue
        raw_keys = world_dir_to_keys(camera_yaw, (ux, 0.0, uz))
        # Validate the quantized WASD vector as well before accepting the candidate.
        qx = sum(key_dirs[k][0] for k in raw_keys if k in key_dirs)
        qz = sum(key_dirs[k][1] for k in raw_keys if k in key_dirs)
        ql = hypot(qx, qz)
        if ql < 1e-6:
            continue
        q_end = (local_pos[0] + qx / ql * use_len, local_pos[1], local_pos[2] + qz / ql * use_len)
        if not _free_call(local_pos, q_end) or not _floor_ok(scene, local_pos, q_end, max_drop=max_drop):
            continue
        q_yaw = degrees(atan2(qx, qz)) % 360.0
        cost = abs(off) + (0.0 if abs(off) <= 45 else 15.0)
        if best is None or cost < best[0]:
            best = (cost, off, (qx / ql, 0.0, qz / ql), q_yaw, raw_keys)
            if abs(off) <= 1e-6 and qx * sin(radians(desired_yaw)) + qz * cos(radians(desired_yaw)) > 0.99 * ql:
                break

    if best is None:
        turn = _wrap_deg(desired_yaw - camera_yaw) * 0.4
        return (), max(-150, min(150, int(round(turn / 0.043)))), desired_yaw

    _, off, vec, out_yaw, q_keys_raw = best
    keys_upper = tuple(k.upper() for k in q_keys_raw)
    # Turn body view gently toward movement/aim reference without fighting enemy aim.
    turn = _wrap_deg(out_yaw - camera_yaw) * 0.45
    px = int(round(turn / 0.043))
    px = max(-120, min(120, px))
    return keys_upper, px, out_yaw


def _wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0
