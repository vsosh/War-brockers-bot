"""Short-horizon infantry motion estimated from distinct server samples."""
from math import hypot, isfinite


def filtered_velocity(raw, previous, dt):
    """Respond quickly to a change in direction, takeoff or landing."""
    if previous is None or not 0 < dt <= .35:
        return raw
    x, y, z = raw
    px, py, pz = previous
    old, speed = hypot(px, pz), hypot(x, z)
    turning = min(old, speed) > 1.5 and x*px + z*pz < .5*old*speed
    if turning or (old > 1.5 and speed < .4):
        alpha = 1.
    elif abs(y) > .35 or abs(py) > .35:
        alpha = .85 if speed > old + 1.5 else min(.8, max(.2, dt / (dt + .055)))
    else:
        alpha = min(.5, max(.12, dt / (dt + .22)))
    # Vertical velocity changes sign near the apex. A horizontal smoothing
    # window here makes tracking continue up while the actor is falling.
    return (px + alpha * (x-px), y, pz + alpha * (z-pz))


def intercept_velocity(scene, pos, velocity, previous, dt, horizon):
    """Mean velocity to interception. Bound descent by the floor under landing."""
    x, y, z = velocity
    if not 0 < horizon <= .5:
        return velocity
    # At the apex vy can be zero while downward acceleration continues.
    # A stationary sample without a recent ascent carries no such evidence.
    if abs(y) < .35 and not (previous and previous[1] > .35 and .025 <= dt <= .18):
        return velocity
    # Infer downward acceleration only from comparable samples. A step,
    # teleport or first jump packet alone is not evidence of acceleration.
    if previous is not None and .025 <= dt <= .18:
        ay = (y - previous[1]) / dt
        if -65 <= ay < -3 and (previous[1] > .35 or y < -.35):
            y += .5 * max(-40., ay) * min(horizon, .25)
    if y < 0 and hasattr(scene, "floors"):
        floors = scene.floors(pos[0] + x*horizon, pos[2] + z*horizon)
        floor = max((h for h in floors if isfinite(h) and h <= pos[1] + .04), default=None)
        if floor is not None:
            y = max(y, min(0., (floor-pos[1])/horizon))
    return x, y, z
