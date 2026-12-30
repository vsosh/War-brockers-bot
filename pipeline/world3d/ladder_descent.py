"""Short descents through verified ladder openings in Dwarf's Dungeon."""

from collections import deque
from math import atan2, degrees, dist, hypot

from .ladder_route import _clear, _length, _level_approach, _supported, _xz
from .local_astar import ground_ahead, plan_local_path
from .model import BODY_HEIGHT, MOVE_RADIUS, add, forward, wrap
from .runtime import Plan
from .threat_geo import KEY_DIRECTIONS


# Two openings with observed, supported landings in SPEED background #28
# (151.9 s and 205.9 s). Match geometry, not array order in a compiled map.
_OPENINGS = (((-61.60, 10.01, 51.23), (-63.25, 16.01, 51.23)),
             ((-83.38, 7.46, 77.53), (-81.73, 16.13, 77.53)))


def _known(link):
    return any(dist(a, link.foot) < .15 and dist(b, link.exit) < .15 for a, b in _OPENINGS)


def resume_lip(ctrl, now, scene, link, local, server, history):
    """Recover a stationary catch just below a verified upper opening.

    In games 39 and 43 the trigger held the player 34–41 cm below the
    deck. A normal climb needs 70 cm of rise, impossible from here.
    """
    if (not _known(link) or dist(local.pos, server.pos) > .18
            or any(not .20 <= link.exit[1]-p[1] <= .60 or _xz(p, link.foot) > .32
                   for p in (local.pos, server.pos))):
        return False
    last, samples = server.at, 1
    for at, pos in reversed(history):
        if at >= last:
            continue
        if last-at > .25 or server.at-at > .60 or dist(pos, server.pos) > .10:
            break
        last, samples = at, samples+1
        if samples < 3 or server.at-at < .32:
            continue
        if _supported(scene, local.pos) or _supported(scene, server.pos) or not _shaft_clear(scene, link):
            return False
        ctrl.active, ctrl.stage = link, "resume"
        ctrl.descent = ctrl.descent or _Descent(now, [])
        ctrl.descent.recovering = True
        ctrl.started = ctrl.progress = now
        ctrl.rise = ctrl.top_at = None
        ctrl.counts["ladder_descent_catch"] += 1
        return True
    return False


def _shaft_clear(scene, link):
    """Verify the approach lip, full body shaft, landing and a way out."""
    foot, end = link.foot, link.exit
    top = foot[0], end[1], foot[2]
    if not (_supported(scene, end) and _clear(scene, end, top)):
        return False
    for offset in ((0., 0., 0.), (.24, 0., 0.), (-.24, 0., 0.), (0., 0., .24), (0., 0., -.24)):
        landing = add(foot, offset)
        if not (_supported(scene, landing) and _clear(scene, add(top, offset), landing)):
            return False
    return any(_level_approach(scene, foot, add(foot, forward(yaw), 1.5), None)
               for yaw in range(0, 360, 90))


def choose_descent(ctrl, now, scene, pos, goal, walk, stall):
    """Only take a complete, level route to the lip of a known opening."""
    if pos[1] - goal[1] < 4. or (walk and dist(walk[-1], goal) < 1.):
        return
    candidates = []
    for i, (low, high) in enumerate(ctrl.zones):
        if now < ctrl.blocked.get(i, -1.) or abs(pos[1] - high[1]) > .8:
            continue
        if not 5.5 <= high[1] - low[1] <= 9. or abs(goal[1] - low[1]) > 3.:
            continue
        link = ctrl._link(scene, i)
        if not link or not _known(link):
            continue
        gap = _xz(pos, link.exit)
        total = gap + _xz(link.foot, goal)
        if gap <= 14. and total <= _xz(pos, goal) + 12.:
            candidates.append((total, i, link))
    if not candidates:
        return
    _, _, link = min(candidates)
    if not _shaft_clear(scene, link):
        return
    if _level_approach(scene, pos, link.exit, stall):
        path = [link.exit]
    else:
        path = plan_local_path(pos, link.exit, scene, cell=1., goal_tol_cells=3,
                               max_step_up=.6, max_drop=.65, radius=MOVE_RADIUS,
                               height=BODY_HEIGHT-.25, min_cos=.75, stall=stall,
                               time_budget_s=.014, max_expansions=240)
        if (not path or dist(path[-1], link.exit) > .2
                or _length(pos, path) > _xz(pos, link.exit) + 6.
                or any(abs(b[1] - link.exit[1]) > .5 or not ground_ahead(scene, a, b)
                       for a, b in zip([pos, *path], path))):
            return
    ctrl.active, ctrl.stage = link, "approach"
    ctrl.descent = _Descent(now, path)
    ctrl.counts.setdefault("ladder_descent_entry", 0)
    ctrl.counts.setdefault("ladder_descent_interrupted", 0)
    ctrl.counts["ladder_descent_start"] += 1


class _Descent:
    def __init__(self, now, path):
        self.path = path
        self.walk_axis = None
        self.started = self.progress = self.next_step = now
        self.best = float("inf")
        self.entry_error = None
        self.previous = self.falling_at = self.landed_at = None
        self.samples = deque(maxlen=32)
        self.recovering = False

    def step(self, ctrl, now, scene, local, server, camera, heading, pitch, turn, tilt):
        link = ctrl.active
        pos, foot, end = local.pos, link.foot, link.exit
        top = foot[0], end[1], foot[2]
        level = tilt(-pitch)

        def finish(reason):
            return ctrl.finish(now, reason, level)

        if (server is None or not server.fresh(now, .25) or not local.fresh(now, .25)
                or not 0 <= now - camera.at <= .25):
            return finish("descent_stale")
        # The final step starts a separate three-second crossing budget.
        # An approach deadline must not cut off the landing mid-fall.
        if ctrl.stage == "approach" and now - self.started > 6.:
            return finish("descent_timeout")

        def move(point, reason, *, entering=False):
            gap = _xz(pos, point)
            if entering and gap <= .30:
                return Plan(now, "navigate", reason, dy=level, status="ladder", waypoint=foot)
            yaw = degrees(atan2(point[0] - pos[0], point[2] - pos[2]))
            # At 9.7 m/s, three delayed inputs and the current frame can
            # cover 2.43 m. Brake before a queued run can cross the edge.
            precise = entering or gap <= 3.
            keys, offset = ("w",), 0.
            if not entering:
                # Choose a ground strafe once per waypoint. Favour a small
                # initial turn and a view facing the opening on arrival.
                # When stepping off the lip only a forward tap is allowed.
                if self.walk_axis is None or self.walk_axis[0] != point:
                    def score(entry):
                        facing = wrap(yaw - entry[1])
                        return abs(wrap(facing - heading)) + .7 * abs(wrap(facing - link.yaw - 180.))
                    self.walk_axis = (point, min(KEY_DIRECTIONS, key=score))
                keys, offset = self.walk_axis[1]
                yaw = wrap(yaw - offset)
            aligned = max(abs(wrap(yaw - camera.yaw)), abs(wrap(yaw - heading))) < (4. if precise else 14.)
            walk = aligned and now >= self.next_step
            if entering:
                # The last ground step can face away from the shaft. While
                # stationary on the lip, only actual camera progress towards
                # entry can extend the stall timer. The approach stays capped.
                if ctrl.stage == "approach":
                    error = abs(wrap(yaw - camera.yaw))
                    if self.entry_error is None:
                        self.entry_error = error
                    elif error < self.entry_error - 5.:
                        self.entry_error, self.progress = error, now
                # Check both observed and pending headings through the opening.
                def clear(dest):
                    if _clear(scene, pos, dest):
                        return True
                    # The 6 m opening has a rung 28 cm below the rim.
                    # Require actual support at the heel and full clearance
                    # above the step, with the original shoulder margin.
                    heel = add(pos, forward(link.yaw), .28)
                    lift = (0., .35, 0.)
                    return (.20 < end[1] - pos[1] <= .35
                            and (_supported(scene, pos) or _supported(scene, heel))
                            and scene.free(add(pos, lift), add(dest, lift), MOVE_RADIUS, BODY_HEIGHT, .25))
                walk = (walk and abs(camera.pitch) < 10. and clear(point)
                        and all(clear(add(pos, forward(a), gap)) for a in (camera.yaw, heading)))
            else:
                walk = walk and _clear(scene, pos, point) and ground_ahead(scene, pos, point)
                # The actual and pending headings can straddle a deck edge
                # even if the straight segment to the waypoint is supported.
                for angle in (camera.yaw, heading):
                    if not walk:
                        break
                    step = add(pos, forward(angle + offset), min(.68 if precise else 2.45, gap))
                    walk = _clear(scene, pos, step) and ground_ahead(scene, pos, step)
            if walk and precise:
                # Let the previous movement show up before the next short tap.
                self.next_step = now + .21
            return Plan(now, "navigate", reason, dx=turn(wrap(yaw-heading)), dy=level,
                        keys=tuple(k.upper() for k in keys) if walk else (), status="ladder", waypoint=point)

        if ctrl.stage == "approach":
            if abs(pos[1] - end[1]) > .55 or abs(server.pos[1] - end[1]) > .55:
                return finish("descent_off_path")
            while len(self.path) > 1 and dist(pos, self.path[0]) < .7 and (
                    _level_approach(scene, pos, self.path[1], None)):
                self.path.pop(0)
                self.best = float("inf")
            gap = dist(pos, self.path[0])
            if gap < self.best - .10:
                self.best, self.progress = gap, now
            if now - self.progress > 1.6:
                return finish("descent_blocked")
            if len(self.path) > 1 or gap > .45:
                return move(self.path[0], "ladder_descent_approach")
            if not _clear(scene, pos, top):
                # At a narrow lip a full tap towards the centre can skip
                # past it. Align from the supported side of the opening.
                adjust = add(end, forward(link.yaw), .5)
                return move(adjust, "ladder_descent_approach")
            if (dist(server.pos, end) > .58 or not _supported(scene, server.pos)
                    or not _supported(scene, pos) or hypot(local.velocity[0], local.velocity[2]) > 1.5):
                return Plan(now, "navigate", "ladder_descent_brake", dy=level, status="ladder")
            # Keep checking the pursuit while aligning. Only the first
            # actual step into the opening commits us to finishing the drop.
            entry = move(top, "ladder_descend", entering=True)
            if entry.keys:
                ctrl.stage = "descend"
                ctrl.counts["ladder_descent_entry"] += 1
                self.progress, self.previous = now, server
            return entry

        if now - self.progress > 3.:
            return finish("descent_stalled")
        if max(_xz(pos, foot), _xz(server.pos, foot)) > 2.4:
            return finish("descent_off_path")
        if (server.at < self.previous.at or
                (server.at == self.previous.at and server.pos != self.previous.pos)):
            return finish("descent_discontinuity")
        if server.at > self.previous.at:
            dt = server.at - self.previous.at
            drop = self.previous.pos[1] - server.pos[1]
            if dt > .35 or drop > 23. * dt + .45 or drop < -.45:
                return finish("descent_discontinuity")
            self.samples.append((self.previous.at, self.previous.pos))
            self.previous = server
            if resume_lip(ctrl, now, scene, link, local, server, self.samples):
                return Plan(now, "navigate", "ladder_resume", status="ladder", waypoint=end)
            if self.falling_at is None and foot[1] + .5 < server.pos[1] < end[1] - .65:
                self.falling_at = server.at
                ctrl.counts["ladder_descent_fall"] += 1

        if self.falling_at is None and min(pos[1], server.pos[1]) > end[1] - .35:
            return move(top, "ladder_descend", entering=True)

        # A local animation or a single server warp cannot prove a landing.
        if (self.falling_at is not None and server.at > self.falling_at
                and all(abs(p[1] - foot[1]) < .25 and _xz(p, foot) <= 1.6
                        and _supported(scene, p) for p in (pos, server.pos))):
            if self.landed_at is None:
                self.landed_at = server.at
            if server.at - self.landed_at >= .12:
                return finish("descended")
        else:
            self.landed_at = None
        return Plan(now, "navigate", "ladder_descend", dy=level, status="ladder", waypoint=foot)
