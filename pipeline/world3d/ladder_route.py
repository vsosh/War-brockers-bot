"""Checked vertical connections and closed-loop ladder traversal for live routes."""

from dataclasses import dataclass
from math import atan2, ceil, degrees, dist, hypot

from .local_astar import crosses_stall, plan_local_path
from .model import BODY_HEIGHT, MOVE_RADIUS, add, dot, forward, sub, wrap
from .runtime import Plan


def _xz(a, b):
    return hypot(a[0]-b[0], a[2]-b[2])


def _clear(scene, a, b):
    lift = (0., .12, 0.)
    return scene.free(add(a, lift), add(b, lift), MOVE_RADIUS, BODY_HEIGHT-.12, .25)


def _supported(scene, p):
    return any(abs(h-p[1]) <= .18 for h in scene.floors(p[0], p[2], .75))


def _level_approach(scene, start, foot, stall):
    """Avoid a grid search on an open deck. Check the floor along the whole leg."""
    if (abs(start[1]-foot[1]) > .18 or crosses_stall(start, foot, stall)
            or not _clear(scene, start, foot)):
        return False
    steps = max(1, ceil(_xz(start, foot) / .5))
    for i in range(1, steps):
        point = tuple(a + (b-a)*i/steps for a, b in zip(start, foot))
        if not _supported(scene, point):
            return False
    return True


@dataclass(frozen=True)
class Ladder:
    index: int
    foot: tuple
    exit: tuple
    yaw: float


def connection(scene, index, low, high):
    """Match the trigger to the actual floor, a full body shaft and a supported exit."""
    x, z = ((low[k]+high[k])*.5 for k in (0, 2))
    if high[1]-low[1] < 2. or min(high[0]-low[0], high[2]-low[2]) < .2:
        return None
    # Some triggers straddle a wall. Stay inside the trigger with margin.
    offsets = [(0., 0.)] + [(dx*.24, dz*.24) for dx in (-1, 0, 1)
                           for dz in (-1, 0, 1) if dx or dz]
    for dx, dz in offsets:
        if abs(dx) >= .4*(high[0]-low[0]) or abs(dz) >= .4*(high[2]-low[2]):
            continue
        y = max((h for h in scene.floors(x+dx, z+dz, .75) if abs(h-low[1]) <= 1.3),
                default=None)
        if y is None:
            continue
        foot = (x+dx, y, z+dz)
        if not _clear(scene, foot, (foot[0], high[1]-1.2, foot[2])):
            continue
        # Prefer the supporting wall. Open hatches can have several exits.
        chest = add(foot, (0., 1.5, 0.))
        options = []
        for yaw in range(0, 360, 45):
            direction = forward(yaw)
            hit = scene.cast(chest, add(chest, direction, 1.55))
            options.append((hit.distance if hit else 2., yaw % 90, yaw))
        for _, _, yaw in sorted(options):
            direction = forward(yaw)
            side = (direction[2], 0., -direction[0])
            p = add(foot, direction, 1.65)
            h = max((h for h in scene.floors(p[0], p[2], .75) if abs(h-high[1]) <= 1.2),
                    default=None)
            if h is None or h-y < 2.:
                continue
            top = (foot[0], h, foot[2])
            end = (p[0], h, p[2])
            if (_clear(scene, foot, top) and _clear(scene, top, add(end, direction, .6))
                    and all(_supported(scene, add(add(end, direction, d), side, s))
                            for d in (-.32, .6) for s in (-.32, .32))):
                return Ladder(index, foot, end, wrap(yaw))
    return None


def _length(start, path):
    return sum(dist(a, b) for a, b in zip([start, *path], path))


class LadderControl:
    """Only consider a ladder while navigating. Never manufacture climb progress."""

    def __init__(self, counts, zones=()):
        self.counts = counts
        self.zones = [(tuple(map(float, a)), tuple(map(float, b))) for a, b in zones]
        self.links = {}
        self.blocked = {}
        self.retry_at = -1.
        self.level_until = -1.
        self.active = None
        self.descent = None

    def cancel(self, now=None, *, cause="reset"):
        self.level_until = -1.
        if self.active is not None:
            self.counts["ladder_interrupted"] += 1
            if self.descent is not None:
                # Count the interrupted route once even if cancellation is
                # followed by another reset in the same frame.
                self.counts["ladder_descent_interrupted"] += 1
                self.counts["ladder_descent_cancel_" + cause] += 1
            if now is not None:
                self.blocked[self.active.index] = now + 1.5
        self.active = None
        self.descent = None

    def _link(self, scene, i):
        if i not in self.links:
            self.links[i] = connection(scene, i, *self.zones[i])
        return self.links[i]

    def resume(self, now, scene, local, server, history, *, speed_descent=False):
        """Recover an unplanned ladder catch using independent server positions."""
        if (self.active or server is None or not server.fresh(now, .25)
                or not local.fresh(now, .25) or _xz(local.pos, server.pos) > .5
                or abs(local.pos[1]-server.pos[1]) > 1.6):
            return
        x, y, z = server.pos
        for i, (a, b) in enumerate(self.zones):
            if (not a[1]+.9 < y < b[1] or not a[0] <= x <= b[0]
                    or not a[2] <= z <= b[2] or now < self.blocked.get(i, -1.)):
                continue
            if speed_descent and y > b[1]-1.:
                # The descent can be interrupted before its own catch
                # detector sees enough distinct server updates.
                from .ladder_descent import resume_lip
                link = self._link(scene, i)
                if link and resume_lip(self, now, scene, link, local, server, history):
                    return
            if y >= b[1]-.5:
                continue
            link = self._link(scene, i)
            if (link is None or _xz(server.pos, link.foot) > .58
                    or _xz(local.pos, link.foot) > .65 or _supported(scene, server.pos)
                    or not link.foot[1]+.8 < y < link.exit[1]-.45):
                continue
            # A jump, a fall or one isolated position is insufficient. Inside
            # the shaft the game reports nearly zero vertical_speed even when
            # the server position rises. Require a consistent series of poses.
            previous, last_at = server.pos, server.at
            samples = 1
            for at, pos in reversed(history):
                age = server.at - at
                # The same pose can occur more than once in a received batch.
                if at >= last_at:
                    continue
                if (age > .55 or _xz(pos, link.foot) > .58
                        or pos[1] > previous[1]+.06
                        or previous[1]-pos[1] > min(1.8, .25 + 15*(last_at-at))):
                    break
                previous, last_at = pos, at
                samples += 1
                if samples < 3 or age < .12:
                    continue
                rise = y - pos[1]
                if not (.7 <= rise <= age*15 or (age >= .32 and abs(rise) < .1)):
                    continue
                self.active, self.stage = link, "resume"
                self.started = self.progress = now
                self.rise = self.top_at = None
                self.counts["ladder_resume"] += 1
                return

    def choose(self, now, scene, pos, goal, walk, *, scout=False, probe=False,
               stall=None, descend=False):
        if not self.zones or self.active or now < self.retry_at:
            return
        self.retry_at = now + .45
        if descend and not scout and not probe and pos[1] - goal[1] >= 4.:
            from .ladder_descent import choose_descent
            choose_descent(self, now, scene, pos, goal, walk, stall)
            return
        candidates = []
        for i, (a, b) in enumerate(self.zones):
            if now < self.blocked.get(i, -1.) or abs(pos[1]-a[1]) > 1.65:
                continue
            mid = ((a[0]+b[0])*.5, a[1], (a[2]+b[2])*.5)
            d = _xz(pos, mid)
            uphill = goal[1]-pos[1] > 2. and abs(goal[1]-b[1]) < abs(goal[1]-pos[1])-1.
            if uphill and d <= 28. and d+_xz(mid, goal) < _xz(pos, goal)+20.:
                candidates.append((d+_xz(mid, goal)+abs(goal[1]-b[1]), i, False))
            elif (scout or probe) and d <= (16. if probe else 7.) and b[1]-a[1] <= 24.:
                candidates.append((d, i, True))
        if not candidates:
            return
        _, i, scouting = min(candidates)
        link = self._link(scene, i)
        if not link:
            self.blocked[i] = float("inf")
            self.counts["ladder_obstructed"] += 1
            return
        foot = link.foot
        if _level_approach(scene, pos, foot, stall):
            path = [foot]
            self.counts["ladder_direct"] += 1
        elif (_xz(pos, foot) <= .45 and abs(pos[1]-foot[1]) <= .55
              and not crosses_stall(pos, foot, stall) and _clear(scene, pos, foot)):
            path = [foot]
        else:
            path = plan_local_path(pos, foot, scene, cell=1., goal_tol_cells=3, radius=MOVE_RADIUS,
                                   height=BODY_HEIGHT-.25, min_cos=.75, stall=stall,
                                   time_budget_s=.014, max_expansions=240)
        if not path or dist(path[-1], foot) > .25 or _length(pos, path) > _xz(pos, foot)+10.:
            self.blocked[i] = now + 1.2
            self.counts["ladder_no_entry"] += 1
            return
        if not scouting and walk and dist(walk[-1], goal) < 1.:
            via = _length(pos, path) + 1.45*(link.exit[1]-foot[1]) + dist(link.exit, goal)
            if via + 1. >= _length(pos, walk):
                self.counts["ladder_walk_faster"] += 1
                return
        self.active = link
        self.path = list(path)
        self.stage = "approach"
        self.started = self.progress = now
        self.best = float("inf")
        self.next_step = now
        self.rise = self.top_at = None
        self.counts["ladder_start"] += 1

    def finish(self, now, reason, dy):
        self.counts["ladder_"+reason] += 1
        if self.descent is not None:
            # Do not immediately climb back up after a confirmed drop.
            cooldown = 20. if reason == "descent_recovered" else 6. if reason == "descended" else 1.5
            self.blocked[self.active.index] = now + cooldown
            if self.descent.recovering and reason != "descent_recovered":
                self.level_until = now + .8
            self.descent = None
        else:
            self.blocked[self.active.index] = now + (20. if reason == "landed" else 12.)
            if reason not in ("landed", "stale"):
                self.level_until = now + .8
        self.active = None
        return Plan(now, "navigate", "ladder_"+reason, dy=dy, replan=True, status="replan")

    def step(self, now, scene, local, server, camera, heading, pitch, turn, tilt):
        """Use the predicted view for corrections and measured poses for transitions."""
        recovering = self.descent is not None and self.descent.recovering
        if self.descent is not None and not recovering:
            return self.descent.step(self, now, scene, local, server, camera, heading, pitch, turn, tilt)
        link = self.active
        pos, foot, end = local.pos, link.foot, link.exit
        level = tilt(-pitch)
        if not local.fresh(now, .30) or not 0 <= now-camera.at <= .30:
            return self.finish(now, "stale", 0)
        if server is None or not server.fresh(now, .35):
            return self.finish(now, "stale", level)
        if now-self.started > 8. + (end[1]-foot[1])*.6:
            return self.finish(now, "timeout", level)
        if self.stage == "approach":
            while len(self.path) > 1 and dist(pos, self.path[0]) < 1.35 and _clear(scene, pos, self.path[1]):
                self.path.pop(0)
                self.best = float("inf")
            wp = self.path[0]
            gap = dist(pos, wp)
            if gap < self.best-.16:
                self.best, self.progress = gap, now
            if now-self.progress > 1.45:
                return self.finish(now, "blocked", level)
            if len(self.path) > 1 or _xz(pos, foot) > .53 or abs(pos[1]-foot[1]) > .65:
                yaw = degrees(atan2(wp[0]-pos[0], wp[2]-pos[2]))
                dx = turn(wrap(yaw-heading))
                facing = abs(wrap(yaw-camera.yaw)) < (14. if gap < 2. else 30.)
                closing = (local.velocity[0]*(wp[0]-pos[0])+local.velocity[2]*(wp[2]-pos[2]))/max(.01,gap)
                brake = len(self.path) == 1 and (gap < max(0.,closing)*.15 or now < self.next_step)
                keys = ("W",) if facing and not brake else ()
                if keys and len(self.path) == 1 and gap < 1.65:
                    # Several pending W frames can carry us across the whole
                    # trigger. Wait for the first short step to be observed.
                    self.next_step = now + .21
                return Plan(now, "navigate", "ladder_approach", keys=keys, dx=dx, dy=level,
                            status="ladder", waypoint=wp)
            self.stage, self.progress = "align", now
            self.counts["ladder_at_base"] += 1

        # Do not aim at the foot after entering the trigger. Its bearing can
        # flip by 180 degrees as soon as the player crosses the centre.
        dx = turn(wrap(link.yaw-heading))
        facing = abs(wrap(link.yaw-camera.yaw)) < 22.
        if recovering:
            facing = facing and abs(wrap(link.yaw-heading)) < 10. and abs(wrap(link.yaw-camera.yaw)) < 10.
        if self.stage in ("align", "resume"):
            if now-self.progress > (2. if recovering else 1.35) or _xz(pos, foot) > 1.45:
                return self.finish(now, "missed", level)
            at_base = abs(server.pos[1]-foot[1]) <= .9
            if self.stage == "resume":
                at_base = foot[1] < server.pos[1] < end[1] and abs(server.pos[1]-pos[1]) <= 1.6
            if (facing and camera.pitch >= 26. and _xz(pos, foot) <= .63
                    and at_base and _xz(server.pos, foot) <= 1.15):
                self.stage, self.progress = "climb", now
                self.high = self.base = server.pos[1]
                self.shaft_at = None
                if recovering:
                    self.descent.previous = server
                self.counts["ladder_engage"] += 1
        if recovering and self.stage == "climb":
            # A lip release is not a full ladder ascent. Require measured
            # upward movement and a separate, supported deck landing.
            previous = self.descent.previous
            dt = server.at - previous.at
            if (dt < 0. or dt > .35 or (dt == 0. and server.pos != previous.pos)
                    or dist(previous.pos, server.pos) > .3 + 16.*dt):
                return self.finish(now, "descent_discontinuity", level)
            self.descent.previous = server
            if (dt > 0. and server.pos[1]-self.base >= .15 and _xz(server.pos, foot) <= 1.25
                    and abs(server.pos[1]-end[1]) <= .18):
                self.stage, self.progress = "exit", now
                self.counts["ladder_descent_lift"] += 1
        if self.stage == "climb":
            if server.pos[1] > self.high + .22:
                # After a high resume one server batch can span both the
                # required .7 m rise and the top of the shaft. Only bridge
                # that gap from a distinct, recent intermediate climb sample.
                dt = server.at - self.shaft_at if self.shaft_at is not None else 0.
                crossed = (0. < dt <= .35 and server.pos[1] <= end[1]+.3
                           and server.pos[1]-self.high <= min(1.8, .25 + 15*dt))
                self.high, self.progress = server.pos[1], now
                near_axis = _xz(server.pos, foot) <= 1.25
                below_top = self.high < end[1]-.30
                self.shaft_at = server.at if near_axis and below_top else None
                if self.rise is None and self.high-self.base > .7 and near_axis and (below_top or crossed):
                    self.rise = server.at
                    self.counts["ladder_rise"] += 1
            if self.rise is not None and server.pos[1] >= end[1]-.30:
                self.stage, self.progress = "exit", now
            elif _xz(pos, foot) > 1.55 or server.pos[1] < self.high-1.:
                return self.finish(now, "slipped", level)
            elif now-self.progress > 1.15:
                return self.finish(now, "stalled", level)
        if self.stage == "exit":
            if now-self.progress > 1.65 or server.pos[1] < end[1]-1.:
                return self.finish(now, "exit_failed", level)
            direction = forward(link.yaw)
            offset = sub(server.pos, end)
            # Pending W frames can carry us beyond the target. Accept that
            # only straight ahead on the same uninterrupted, walkable deck.
            on_top = (abs(offset[1]) < .32 and _supported(scene, server.pos)
                      and (_xz(server.pos, end) < .95
                           or (0. < dot(offset, direction) <= 2.2
                               and abs(dot(offset, (direction[2], 0., -direction[0]))) <= .6
                               and _level_approach(scene, end, server.pos, None))))
            if recovering:
                on_top = (on_top and abs(pos[1]-end[1]) < .32 and _supported(scene, pos)
                          and _xz(pos, end) <= 2.2)
            if on_top:
                if self.top_at is None:
                    self.top_at = server.at
                if server.at-self.top_at >= .12 and abs(camera.pitch) < 8.:
                    return self.finish(now, "descent_recovered" if recovering else "landed", level)
            else:
                self.top_at = None
            move = not on_top and dot(sub(end, pos), direction) > .45 and facing
            return Plan(now, "navigate", "ladder_exit", dx=dx, dy=level, keys=("W",) if move else (),
                        status="ladder", waypoint=end)
        move = self.stage == "climb" and facing
        return Plan(now, "navigate", "ladder_"+self.stage, dx=dx, dy=tilt(52.-pitch),
                    keys=("W",) if move else (), status="ladder", waypoint=end)
