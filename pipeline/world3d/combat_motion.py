"""Camera and footwork choices for one confirmed engagement."""
from dataclasses import dataclass
from math import degrees, hypot

from .model import BODY_HEIGHT, MOVE_RADIUS, Camera, add, angles, dot, forward, sub, wrap
from .threat_geo import KEY_DIRECTIONS


HIP_RANGE = 16.
SCOPE_RANGE = 20.


@dataclass(frozen=True)
class LeadTurn:
    """Outstanding turn just before the last consecutive aim command."""
    at: float
    camera: Camera
    gain: tuple[float, float]
    pending: tuple[float, float]
    commands: tuple[tuple[float, float, float], ...]

    def remaining(self, now, camera, gain, fallback):
        # A scope transition changes the degrees per count of queued input.
        # Small calibration changes during tracking are safe to keep.
        if (not 0 < now - self.at <= .12 or camera.at < self.camera.at
                or any(abs(g / old - 1.) > .25 for g, old in zip(gain, self.gain))):
            return fallback, ()
        recent = tuple(cmd for cmd in self.commands if now - cmd[0] <= .20)
        if not recent:
            return fallback, ()
        observed = wrap(camera.yaw - self.camera.yaw), camera.pitch - self.camera.pitch
        # Subtract actual camera movement once, including updates that
        # consumed several commands. Limit any drift from recoil or a lost
        # event to the range of turns we could still have in flight.
        def axis(i):
            residual = self.pending[i] + recent[-1][i+1] - observed[i]
            lo = max(-45., sum(min(0., cmd[i+1]) for cmd in recent))
            hi = min(45., sum(max(0., cmd[i+1]) for cmd in recent))
            return max(lo, min(hi, residual))
        return (axis(0), axis(1)), recent


def use_scope(relative, velocity, error, *, scoped, sniper, observed_distance, max_distance=150.):
    """Keep separate acquisition and exit thresholds for the same lock."""
    distance = hypot(*relative)
    # A receding target may be outside the hip zone at intercept while
    # still filling the screen now. Respect both ends of the prediction.
    nearest = min(observed_distance, distance)
    if nearest <= HIP_RANGE or (not sniper and distance > max_distance):
        return False
    lateral = add(velocity, relative, -dot(relative, velocity) / distance**2)
    rate = degrees(hypot(*lateral) / distance)
    # A crossing target consumes the reduced field of view much faster
    # than a player running straight towards us at the same speed.
    if scoped:
        return error < 20. and rate < (24. if sniper else 38.)
    return nearest >= SCOPE_RANGE and error < (7. if sniper else 10.) and rate < (15. if sniper else 25.)


def _supported(scene, feet):
    return any(abs(y - feet[1]) <= .25 for y in scene.floors(feet[0], feet[2]))


def open_distance(scene, state, target):
    """Choose a camera-relative step away, including during a large turn."""
    p, c = state.player, state.camera
    reaction = min(.08, state.latency)
    feet = add(p.pos, p.velocity, state.now - p.at)
    start = add(feet, p.velocity, reaction)
    if not scene.free(feet, start, MOVE_RADIUS, BODY_HEIGHT):
        return (), None
    away = angles(sub(start, target))[0]
    choices = sorted(KEY_DIRECTIONS, key=lambda pair: abs(wrap(c.yaw + pair[1] - away)))
    for keys, angle in choices:
        if abs(wrap(c.yaw + angle - away)) > 95.:
            break
        step = forward(c.yaw + angle)
        # A running retreat in the live client can exceed 6 m/s. Check
        # enough floor for the fast step, even while still accelerating.
        end = add(start, step, max(1.6, 6.5 * (state.latency - reaction)))
        if (scene.free(start, end, MOVE_RADIUS, BODY_HEIGHT) and _supported(scene, end)
                and _supported(scene, add(start, step, .8))):
            origin = add(c.pos, p.velocity, state.now - c.at + reaction)
            return keys, add(origin, step, 4.5 * (state.latency - reaction))
    return (), None


def room_to_jump(scene, state, keys):
    """Allow a reload dodge only on level ground with overhead clearance."""
    p = state.player
    if not keys or abs(p.velocity[1]) > .3 or not _supported(scene, p.pos):
        return False
    direction = forward(state.camera.yaw + dict(KEY_DIRECTIONS)[keys])
    # Unknown acceleration: check the whole landing band for 0.8 s of
    # travel, from a short hop up to the fastest observed backpedal.
    return (scene.free(p.pos, add(p.pos, direction, 5.4), MOVE_RADIUS, BODY_HEIGHT + 1.8)
            and all(_supported(scene, add(p.pos, direction, d))
                    for d in (1.2, 2.4, 3.6, 4.2, 4.8, 5.4)))


def allow_strafe(*, engaging, distance, ads_enabled, ads, weapon, angle, network):
    if ads_enabled and network and weapon == "ar_rifle":
        # A large turn rotates camera-relative WASD before the next sample.
        if distance is None or angle > 24:
            return False
        return distance <= 22 or (engaging and distance <= 40)
    if ads:
        return False
    return engaging and not (ads_enabled and distance is not None and distance > 14.)
