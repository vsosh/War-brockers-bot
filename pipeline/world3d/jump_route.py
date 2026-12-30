"""Short, obstacle-directed jumps for the local live controller."""

from dataclasses import dataclass
from math import atan2, degrees, dist, hypot, sqrt

from .model import BODY_HEIGHT, MOVE_RADIUS, add, forward, wrap
from .runtime import Plan


@dataclass(frozen=True)
class Crossing:
    start: tuple
    end: tuple
    yaw: float
    face: float
    rise: float
    double: bool


def _floor(scene, p, tolerance=.15):
    return any(abs(y - p[1]) <= tolerance for y in scene.floors(p[0], p[2], .80))


def clear_takeoff(scene, start, high):
    return (scene.free(start, start, MOVE_RADIUS, BODY_HEIGHT + high)
            and all(_floor(scene, (start[0]+x, start[1], start[2]+z), .12)
                    for x in (-.34, .34) for z in (-.34, .34)))


def second_window(age, height, peak):
    return .30 <= age <= .68 and 1.8 <= height <= 3.55 and height >= peak - .05


def _landing(scene, end, direction):
    # Check the footprint and a braking step beyond the intended stop.
    side = (direction[2], 0., -direction[0])
    stop = add(end, direction, .95)
    if not scene.free(end, stop, MOVE_RADIUS, BODY_HEIGHT):
        return False
    return all(_floor(scene, add(add(end, direction, d), side, s), .12)
               for d in (-.38, .38, 1.) for s in (-.35, 0., .35))


def _arc(scene, start, end, rise, double):
    # Twenty near-level recorded hops peaked around 3.45 m. Budget less
    # for the feet and more for the head. The higher band is provisional
    # and requires a separately observed second impulse before advancing.
    low, high = (4.9, 7.7) if double else (2.8, 3.9)
    dy = end[1] - start[1]
    depart = max(rise + .12, 4. if double else .55)
    if max(depart, dy) >= low:
        return False
    # Take off in place. The entire shaft must also be safe when a second
    # impulse fails and the character drops straight back to the same floor.
    if not clear_takeoff(scene, start, high):
        return False
    curvature = (sqrt(low - depart) + sqrt(low - dy)) ** 2
    prev = add(start, (0., depart, 0.))
    for i in range(1, 9):
        t = i / 8
        h = depart + (dy - depart) * t + curvature * t * (1. - t)
        p = (start[0] + (end[0]-start[0])*t, start[1] + h,
             start[2] + (end[2]-start[2])*t)
        # Chords lie below the parabola. Cover the full overhead band,
        # including a late horizontal start due to delayed observations.
        height = BODY_HEIGHT + start[1] + high - min(prev[1], p[1])
        if not scene.free(prev, p, MOVE_RADIUS, height):
            return False
        prev = p
    return True


def shortcut(scene, pos, goal, *, allow_double):
    """Look along the direct route before walking A* commits to a detour."""
    dx, dz = goal[0] - pos[0], goal[2] - pos[2]
    length = hypot(dx, dz)
    if length < 2. or not hasattr(scene, "cast"):
        return None
    floor = min(scene.floors(pos[0], pos[2], .80),
                key=lambda h: abs(pos[1]-h), default=None)
    if floor is None or abs(floor - pos[1]) > .12:
        return None
    pos = (pos[0], floor, pos[2])
    direction = (dx / length, 0., dz / length)
    low = add(pos, (0., .52, 0.))
    hit = scene.cast(low, add(low, direction, min(length, 6.)))
    if hit is None or hit.distance < MOVE_RADIUS + .12:
        return None
    # A ramp intersects the low ray too. Require a discrete step from a
    # level approach to a top surface immediately behind a vertical face.
    face = hit.distance
    before = add(pos, direction, face - .15)
    above = add(pos, direction, face + .06)
    if not _floor(scene, before) or not _floor(scene, pos):
        return None
    rise = min((y - pos[1] for y in scene.floors(above[0], above[2], .80)
                if y - pos[1] > .50), default=None)
    if rise is None or rise > 4.45:
        return None
    double = rise > 2.45
    if double and not allow_double:
        return None
    approach = max(0., face - 2.15) if face > 3.15 else 0.
    start = add(pos, direction, approach)
    if approach and (not scene.free(pos, start, MOVE_RADIUS, BODY_HEIGHT, .3)
                     or not all(_floor(scene, add(pos, direction, approach*t))
                                for t in (.25, .5, .75, 1.))):
        return None
    # Skip a long aerial detour for a post with a clear sidestep.
    if goal[1] < pos[1] + rise - .35:
        side = (direction[2], 0., -direction[0])
        for offset in (-1.25, 1.25):
            a = add(pos, side, offset)
            b = add(a, direction, face + 1.)
            if (scene.free(pos, a, MOVE_RADIUS, BODY_HEIGHT) and
                    scene.free(a, b, MOVE_RADIUS, BODY_HEIGHT) and _floor(scene, b)):
                return None
    for beyond in (1.75, 2.6, 3.4, 1.05):
        span = face + beyond
        if span > length + .35 or span - approach > (4.8 if double else 6.):
            continue
        x, _, z = add(pos, direction, span)
        floors = sorted(scene.floors(x, z, .80), key=lambda h: abs(h-goal[1]))
        for y in floors:
            if not -.35 <= y - pos[1] <= rise + .05:
                continue
            # Do not strand the controller on a roof from which getting
            # back to the goal floor would exceed the local drop budget.
            if y > pos[1] + .35 and y > goal[1] + 3.5:
                continue
            end = (x, y, z)
            if _landing(scene, end, direction) and _arc(scene, start, end, rise, double):
                return Crossing(start, end, degrees(atan2(dx, dz)), face - approach, rise, double)
    return None


class JumpControl:
    """Keep the chosen landing across ticks, with one key edge per impulse."""

    def __init__(self, counters):
        self.stats = counters
        self.active = None
        self.preparing = None
        self.retry_at = -1.
        self.double_missed = False

    def cancel(self):
        self.preparing = self.active = None

    def _finish(self, now, success):
        self.stats["jump_landed" if success else "jump_failed"] += 1
        self.retry_at = now + (.5 if success else 6.)
        self.cancel()

    def step(self, now, scene, local, goal, yaw, heading, turn, *, allow_double, walk_path=()):
        pos = local.pos
        fresh = 0 <= now - local.at <= .20
        if self.active is None:
            if now < self.retry_at or not fresh or abs(local.velocity[1]) > .65:
                self.preparing = None
                return None
            c = shortcut(scene, pos, goal, allow_double=allow_double and not self.double_missed)
            if not c:
                self.preparing = None
                self.retry_at = now + .12
                return None
            speed = hypot(local.velocity[0], local.velocity[2])
            if self.preparing is None:
                # Only compare complete routes on the same level. A partial
                # path can be much shorter simply because it ends at a wall.
                if walk_path and abs(pos[1]-goal[1]) < .4 and dist(walk_path[-1], goal) < .6:
                    walk = sum(dist(a, b) for a, b in zip((pos, *walk_path), walk_path))
                    flight_s = 1.8 if c.double else 1.3
                    run = dist(pos, c.start) + dist(c.end, goal)
                    if walk <= run + flight_s * max(6.5, min(10., speed)):
                        self.stats["jump_walk_faster"] += 1
                        self.retry_at = now + .8
                        return None
                self.preparing = now
            if now - self.preparing > 1.4:
                self.stats["jump_approach_timeout"] += 1
                self.retry_at = now + 4.
                self.cancel()
                return None
            error = wrap(c.yaw - heading)
            if abs(error) > 2. or abs(wrap(c.yaw-yaw)) > 3.:
                return Plan(now, "navigate", "jump_align", dx=turn(error),
                            waypoint=c.start, status="turn")
            run = hypot(c.start[0]-pos[0], c.start[2]-pos[2])
            if run > .1 or speed > 1.:
                # Coast to a halt and recheck from the observed takeoff.
                keys = ("W",) if run > speed * .15 else ()
                return Plan(now, "navigate", "jump_approach", keys=keys,
                            waypoint=c.start, status="walk")
            self.active = c
            self.started = now
            self.last_at = now
            self.lag = .1
            self.peak = 0.
            self.second = None
            self.boosted = self.moving = False
            self.stats["jump_start"] += 1
            return Plan(now, "navigate", "jump_start", jump=True, status="jump", waypoint=c.end)

        c = self.active
        age = now - self.started
        height = pos[1] - c.start[1]
        direction = forward(c.yaw)
        dx, dz = pos[0] - c.start[0], pos[2] - c.start[2]
        progress = dx * direction[0] + dz * direction[2]
        lateral = abs(dx * direction[2] - dz * direction[0])
        remaining = hypot(c.end[0] - c.start[0], c.end[2] - c.start[2]) - progress
        if (not fresh or age > 2.65 or lateral > .5 or abs(wrap(c.yaw-yaw)) > 8.
                or height < -.6 or height > 8. or progress < -.4 or remaining < -1.6):
            self._finish(now, False)
            return None
        tap = False
        if local.at > self.last_at:
            self.last_at = local.at
            if self.peak < .35 <= height:
                # Estimate the WASD delay from the first observed takeoff.
                self.lag = min(.22, max(.06, local.at - self.started - .04))
            self.peak = max(self.peak, height)
            if (self.peak > .35 and height < self.peak - .15
                    and _floor(scene, pos, .10) and abs(local.velocity[1]) < 1.):
                landed = (progress > c.face + MOVE_RADIUS and abs(remaining) < 1.4
                          and abs(pos[1]-c.end[1]) < .3)
                self._finish(now, landed)
                return None
            if c.double:
                if self.second is None and second_window(age, height, self.peak):
                    self.second = (now, height)
                    self.stats["jump_second"] += 1
                    tap = True
                elif (self.second and not self.double_missed and not self.boosted
                      and local.at > self.second[0]
                      and height >= max(4., self.second[1] + .75)):
                    self.boosted = True
                    self.stats["jump_boost_confirmed"] += 1
        if self.peak < .35 and age > .48:
            self._finish(now, False)
            return None
        if (c.double and self.second and not self.boosted and not self.double_missed
                and now - self.second[0] > .55):
            # Hold over the checked launch footprint until touchdown.
            self.double_missed = True
            self.stats["jump_boost_missed"] += 1
        # Do not push into a wall while waiting for the client to jump.
        if height >= c.rise + .12 and (not c.double or self.boosted):
            self.moving = True
        speed = max(0., local.velocity[0]*direction[0] + local.velocity[2]*direction[2])
        brake = min(2.4, max(.55, speed * (self.lag + now-local.at)))
        keys = ("W",) if self.moving and remaining > brake else ()
        return Plan(now, "navigate", "jump_second" if tap else "jump_air", jump=tap,
                    status="jump", keys=keys, waypoint=c.end)
