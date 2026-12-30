"""Layered surface grid, exposed-distance A*, and a pure local controller."""

import heapq
import math
from dataclasses import dataclass
from itertools import pairwise, product
from time import monotonic

from .geometry import Point, Scene, point


_WALK_ACTIONS = ("walk", "step")
_ACTION_COSTS = {"jump": 1.0, "drop": 0.4, "ladder": 0.8}


@dataclass(frozen=True, init=False)
class Agent:
    """Standing dimensions and movement limits, with `eye` as a legacy alias."""

    spacing: float = 1.0
    radius: float = 0.28
    height: float = 1.8
    eye_height: float = 1.6
    step: float = 0.35
    jump: float = 1.1
    jump_range: float = 2.1
    drop: float = 1.4
    slope: float = 35
    snap_height: float = 0.8

    def __init__(self, spacing=spacing, radius=radius, height=height,
                 eye_height=eye_height, step=step, jump=jump, jump_range=jump_range,
                 drop=drop, slope=slope, snap_height=snap_height, *, eye=None):
        if eye is not None:
            eye_height = eye
        object.__setattr__(self, "spacing", spacing)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "eye_height", eye_height)
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "jump", jump)
        object.__setattr__(self, "jump_range", jump_range)
        object.__setattr__(self, "drop", drop)
        object.__setattr__(self, "slope", slope)
        object.__setattr__(self, "snap_height", snap_height)
        if not (
            all(math.isfinite(v) and v >= 0 for v in vars(self).values())
            and self.spacing > 0
            and 0 < self.radius
            and self.step < self.eye_height < self.height
            and self.slope < 90
        ):
            raise ValueError("Invalid agent profile")

    @property
    def eye(self):
        return self.eye_height


@dataclass(frozen=True)
class Route:
    points: tuple[Point, ...]
    actions: tuple[str, ...]
    cost: float
    length: float
    exposure: float


def raised(p, h):
    return p[0], p[1] + h, p[2]


def midpoint(a, b):
    return tuple((x + y) * 0.5 for x, y in zip(a, b, strict=True))


class Navigator:
    def __init__(
        self, scene: Scene, agent=Agent(), ladders=(), ladder_zones=(), max_nodes=12000
    ):
        self.scene, self.agent = scene, agent
        self.max_nodes = max_nodes
        self._columns, self._edges, self._links = {}, {}, {}
        self._free_cache, self._floor_cache = {}, {}
        self._min_up = math.cos(math.radians(agent.slope))
        self._max_grade = math.tan(math.radians(agent.slope))
        for bottom, top in ladders:
            a, b = self.snap(bottom), self.snap(top)
            if not (a and b and self._ladder(a, b)):
                raise ValueError("Ladder needs reachable lower and upper supports")
        for low, high in ladder_zones:
            self._zone(point(low), point(high))

    def _free(self, a, b):
        c = self.agent
        key = (a, b) if a <= b else (b, a)
        try:
            return self._free_cache[key]
        except KeyError:
            value = self.scene.free(a, b, c.radius, c.height, c.step)
            if len(self._free_cache) < 250_000:
                self._free_cache[key] = value
            return value

    def _floors(self, x, z):
        key = (x, z)
        try:
            return self._floor_cache[key]
        except KeyError:
            value = self.scene.floors(x, z, self._min_up)
            if len(self._floor_cache) < 250_000:
                self._floor_cache[key] = value
            return value

    def _column(self, i, j):
        key = i, j
        if key not in self._columns:
            x, z = i * self.agent.spacing, j * self.agent.spacing
            ys = self._floors(x, z)
            self._columns[key] = tuple(
                (x, y, z) for y in ys if self._free((x, y, z), (x, y, z))
            )
        return self._columns[key]

    def snap(self, position):
        """Return the closest standing node within one cell, without crossing walls."""
        p = point(position)
        c = self.agent
        i, j = round(p[0] / c.spacing), round(p[2] / c.spacing)
        options = []
        for dx, dz in product((-1, 0, 1), repeat=2):
            for q in self._column(i + dx, j + dz):
                if (
                    abs(q[1] - p[1]) > c.snap_height
                    or math.hypot(q[0] - p[0], q[2] - p[2]) > c.spacing
                ):
                    continue
                options.append((math.dist(p, q), q))
        for _, q in sorted(options):
            if self._free((p[0], q[1], p[2]), q):
                return q
        return None

    def near(self, position, radius=2.0):
        """Snap inside one cell, or probe a short ring for the closest node."""
        p = point(position)
        q = self.snap(p)
        if q is not None:
            return q
        if not math.isfinite(radius) or radius < 0:
            raise ValueError("Invalid probe radius")
        best = None
        for r in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            if r > radius + 1e-9:
                break
            for k in range(12):
                angle = math.tau * k / 12
                probe = (p[0] + math.cos(angle) * r, p[1],
                         p[2] + math.sin(angle) * r)
                q = self.snap(probe)
                if q is None:
                    continue
                # On a downhill approach the horizontal sweep at q.y can
                # start underground. Check the actual supported slope too.
                if (self._free((p[0], q[1], p[2]), q)
                        or (p[1] > q[1] and any(
                            abs(y - p[1]) <= self.agent.step for y in self._floors(p[0], p[2]))
                            and self.can_walk_direct(p, q))):
                    key = (math.dist(p, q), q)
                    if best is None or key < best:
                        best = key
            if best is not None:
                return best[1]
        return None

    def _ladder(self, a, b):
        top = (a[0], b[1], a[2])
        if (
            b[1] <= a[1]
            or math.dist(top, b) > 2 * self.agent.spacing
            or not self._free(a, top)
            or not self._free(top, b)
        ):
            return False
        self._links.setdefault(a, set()).add(b)
        self._links.setdefault(b, set()).add(a)
        return True

    def _zone(self, low, high):
        """Connect only clear vertical climbs with support at both ends."""
        s = self.agent.spacing
        if any(a > b for a, b in zip(low, high, strict=True)):
            raise ValueError("Inverted ladder bounds")
        bottom, top = [], []
        for i in range(math.floor(low[0] / s) - 1, math.ceil(high[0] / s) + 2):
            for j in range(math.floor(low[2] / s) - 1, math.ceil(high[2] / s) + 2):
                for p in self._column(i, j):
                    if abs(p[1] - low[1]) <= self.agent.snap_height and all(
                        low[k] <= p[k] <= high[k] for k in (0, 2)
                    ):
                        bottom.append(p)
                    if abs(p[1] - high[1]) <= self.agent.snap_height:
                        top.append(p)
        for a in bottom:
            for b in sorted(top, key=lambda q: math.dist(q, a)):
                if self._ladder(a, b):
                    break

    def _jump(self, a, b):
        c = self.agent
        dy = b[1] - a[1]
        if (
            c.jump <= 0
            or dy > c.jump
            or dy < -c.drop
            or math.hypot(b[0] - a[0], b[2] - a[2]) > c.jump_range
        ):
            return False
        # Fixed apex over the takeoff point. Inflate the head by the maximum
        # error between each chord and the parabola so a low ceiling blocks it.
        curvature = (math.sqrt(c.jump) + math.sqrt(c.jump - dy)) ** 2
        prev = a
        for k in range(1, 9):
            t = k / 8
            p = tuple(x + (y - x) * t for x, y in zip(a, b, strict=True))
            q = raised(p, curvature * t * (1 - t))
            if not self.scene.free(prev, q, c.radius, c.height + curvature / 256):
                return False
            prev = q
        return True

    def _transition(self, a, b):
        c = self.agent
        rise = b[1] - a[1]
        if rise > max(c.step, c.jump) or rise < -max(c.step, c.drop):
            return None
        if abs(rise) <= c.step:
            x, y, z = midpoint(a, b)
            if any(abs(h - y) <= c.step for h in self._floors(x, z)):
                if self._free(a, b):
                    return "walk" if abs(rise) < 0.04 else "step"
                if abs(rise) > 0.01:
                    lower, higher = (a, b) if rise > 0 else (b, a)
                    pivot = raised(lower, abs(rise))
                    if self._free(lower, pivot) and self._free(pivot, higher):
                        return "step"
        elif -c.drop <= rise < 0:
            pivot = raised(b, -rise)
            if self._free(a, pivot) and self._free(pivot, b):
                return "drop"
        return "jump" if self._jump(a, b) else None

    def neighbors(self, p):
        if p not in self._edges:
            out = []
            c = self.agent
            i, j = round(p[0] / c.spacing), round(p[2] / c.spacing)
            for dx, dz in product((-1, 0, 1), repeat=2):
                if not dx and not dz:
                    continue
                first = self._column(i + dx, j + dz)
                connected = False
                for q in first:
                    action = self._transition(p, q)
                    if action:
                        out.append((q, action))
                        connected = True
                if not c.jump:
                    continue
                reach = math.floor(c.jump_range / (c.spacing * math.hypot(dx, dz)))
                for k in range(2, reach + 1):
                    for q in self._column(i + dx * k, j + dz * k):
                        # A tall step often needs a takeoff one cell earlier.
                        if (not connected or q[1] - p[1] > c.step) and self._jump(p, q):
                            out.append((q, "jump"))
            out.extend((q, "ladder") for q in sorted(self._links.get(p, ())))
            self._edges[p] = tuple(out)
        return self._edges[p]

    def exposure(self, p, threats):
        """Number of observers seeing the head or either shoulder."""
        x, y, z = point(p)
        c = self.agent
        total = 0
        head = (x, y + c.eye_height, z)
        shoulder_y = y + max(0.0, c.eye_height - 0.34)
        for eye in threats:
            tx, _, tz = point(eye)
            dx, dz = tx - x, tz - z
            scale = c.radius / max(math.hypot(dx, dz), 1e-8)
            shoulders = [
                (x + sign * dz * scale, shoulder_y, z - sign * dx * scale)
                for sign in (-1, 1)
            ]
            total += int(
                any(self.scene.visible(eye, q) for q in (head, *shoulders))
            )
        return total

    def plan(self, start, goal, threats=(), exposure_weight=3.0, *, avoid=(),
             fast=False, smooth=False, deadline=None):
        """Find a route, optionally stopping search at a monotonic deadline."""
        if smooth:
            threats, avoid = tuple(threats), tuple(avoid)
        route = self._search(start, point(goal), threats, exposure_weight, None,
                             avoid, fast=fast, deadline=deadline)
        if smooth and route is not None:
            return self.smooth_route(route, threats, exposure_weight, avoid=avoid)
        return route

    def can_walk_direct(self, start, target):
        """Check body clearance and floor support to a standing target."""
        return self._walk_shortcut(point(start), point(target), ())

    def _walk_shortcut(self, a, b, avoid):
        dx, dy, dz = (end - start for start, end in zip(a, b, strict=True))
        run = math.hypot(dx, dz)
        step = self.agent.step
        epsilon = 1e-5  # Scene.floors rounds heights to five decimal places.
        if not run or abs(dy) > max(step, run * self._max_grade) + epsilon:
            return False
        for x, y, z in avoid:
            fraction = ((x - a[0]) * dx + (z - a[2]) * dz) / run**2
            if (
                0 < fraction < 1
                and abs(y - (a[1] + fraction * dy)) <= step + epsilon
                and math.hypot(x - (a[0] + fraction * dx),
                               z - (a[2] + fraction * dz)) <= self.agent.radius
            ):
                return False
        if not self._free(a, b):
            return False

        samples = max(2, math.ceil(math.dist(a, b) / 0.5))
        max_rise = max(step, run / samples * self._max_grade) + epsilon
        supports = (a[1],)
        for k in range(1, samples + 1):
            t = k / samples
            x, y, z = a[0] + dx * t, a[1] + dy * t, a[2] + dz * t
            floors = (b[1],) if k == samples else self._floors(x, z)
            # Keep each height reachable from a support at the previous sample.
            supports = tuple(
                h for h in floors if abs(h - y) <= 0.6 + epsilon
                and any(abs(h - prev) <= max_rise for prev in supports)
            )
            if not supports:
                return False
        return True

    def smooth_route(self, route, threats=(), exposure_weight=3.0, *, avoid=()):
        """Smooth walk runs using the original threat, weight, and avoid inputs."""
        if not math.isfinite(exposure_weight) or exposure_weight < 0:
            raise ValueError("Invalid exposure weight")
        if len(route.actions) < 2:
            return route
        avoid = tuple(map(point, avoid))
        points, actions = [route.points[0]], []
        end = 0
        while end < len(route.actions):
            i = end
            action = route.actions[i]
            end += 1
            if action not in _WALK_ACTIONS:
                points.append(route.points[end])
                actions.append(action)
                continue
            while end < len(route.actions) and route.actions[end] in _WALK_ACTIONS:
                end += 1
            while i < end:
                a = route.points[i]
                for j in range(end, i + 1, -1):
                    if self._walk_shortcut(a, route.points[j], avoid):
                        break
                else:
                    j = i + 1
                b = route.points[j]
                if j == i + 1:
                    action = route.actions[i]
                else:
                    action = "walk" if abs(b[1] - a[1]) < 0.04 else "step"
                points.append(b)
                actions.append(action)
                i = j

        if len(points) == len(route.points):
            return route
        threats = tuple(map(point, threats))
        distances = [math.dist(a, b) for a, b in pairwise(points)]
        length = sum(distances)
        exposure = 0.0
        if threats:
            seen = (self.exposure(p, threats) for p in points)
            exposure = sum(
                distance * (a + b) / 2
                for distance, (a, b) in zip(distances, pairwise(seen), strict=True)
            )
        cost = length + exposure_weight * exposure
        cost += sum(_ACTION_COSTS.get(action, 0) for action in actions)
        return Route(tuple(points), tuple(actions), cost, length, exposure)

    def cover(self, start, threats, radius=12.0, exposure_weight=3.0, *, avoid=(),
              fast=False):
        return self._cover(start, threats, radius, exposure_weight, avoid, fast)

    def cover_with_peek(self, start, threats, radius=12.0, exposure_weight=3.0,
                        *, avoid=(), fast=False, peek_radius=2.5):
        """Return (route, peek point) with a nearby walkable peek, or None."""
        if not math.isfinite(peek_radius) or peek_radius <= 0:
            raise ValueError("Invalid peek radius")
        peek = None

        def has_peek(p, observers, avoided):
            nonlocal peek
            peek = self._find_peek(p, observers, avoided, peek_radius)
            return peek is not None

        route = self._cover(start, threats, radius, exposure_weight, avoid, fast,
                            has_peek)
        return (route, peek) if route is not None else None

    def _find_peek(self, cover, threats, avoid, radius):
        best = {cover: 0.0}
        queue = [(0.0, cover)]
        while queue:
            distance, p = heapq.heappop(queue)
            if distance != best[p]:
                continue
            if p != cover:
                eye = raised(p, self.agent.eye_height)
                if any(self.scene.visible(eye, threat) for threat in threats):
                    return p
            for q, action in self.neighbors(p):
                if action not in _WALK_ACTIONS or q in avoid:
                    continue
                reach = distance + math.dist(p, q)
                if reach <= radius and reach < best.get(q, math.inf):
                    best[q] = reach
                    heapq.heappush(queue, (reach, q))
        return None

    def _cover(self, start, threats, radius, weight, avoid, fast, has_peek=None):
        threats = tuple(threats)
        if not threats or not math.isfinite(radius) or radius < 0:
            raise ValueError("Cover requires observers and a non-negative radius")
        return self._search(start, None, threats, weight, radius, avoid,
                            fast=fast, has_peek=has_peek)

    def _search(self, start, goal, threats, weight, radius, avoid, fast=False,
                has_peek=None, deadline=None):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Invalid exposure weight")
        if deadline is not None and monotonic() >= deadline:
            return None
        if fast:
            start = self.near(start)
            target = None if goal is None else self.near(goal)
        else:
            start = self.snap(start)
            target = None if goal is None else self.snap(goal)
        if start is None or (goal is not None and target is None):
            return None
        threats = tuple(map(point, threats))
        avoid = set(map(point, avoid))
        risk = {}
        # Live pathfinding can skip the per-node visibility cost entirely when
        # exposure has zero weight.  Cover still checks the popped node only.
        skip_cost = bool(fast) and weight == 0

        def seen(p):
            if p not in risk:
                risk[p] = self.exposure(p, threats) if threats else 0
            return risk[p]

        best = {start: 0.0}
        prev = {}
        queue = [(0.0, 0.0, start)]
        expanded = 0
        while queue and expanded < self.max_nodes:
            if deadline is not None and monotonic() >= deadline:
                return None
            _, cost, p = heapq.heappop(queue)
            if cost != best[p]:
                continue
            expanded += 1
            if p == target or (
                target is None and not seen(p)
                and (has_peek is None or has_peek(p, threats, avoid))
            ):
                nodes, actions = [p], []
                exposure = 0.0
                while p != start:
                    p, action, danger = prev[p]
                    nodes.append(p)
                    actions.append(action)
                    if not skip_cost:
                        exposure += danger
                length = sum(math.dist(a, b) for a, b in pairwise(nodes))
                if skip_cost and threats:
                    # The search skipped per-node visibility cost, but the
                    # returned route must still report its true exposure.
                    path = list(reversed(nodes))
                    exposure = sum(
                        math.dist(a, b) * (seen(a) + seen(b)) / 2
                        for a, b in pairwise(path)
                    )
                return Route(
                    tuple(reversed(nodes)),
                    tuple(reversed(actions)),
                    cost,
                    length,
                    exposure,
                )
            for q, action in self.neighbors(p):
                if q in avoid or (radius is not None and math.dist(q, start) > radius):
                    continue
                length = math.dist(p, q)
                base = (
                    cost
                    + length
                    + _ACTION_COSTS.get(action, 0)
                )
                if base >= best.get(q, math.inf):
                    continue
                danger = 0.0 if skip_cost else length * (seen(p) + seen(q)) / 2
                score = base + weight * danger
                if score < best.get(q, math.inf):
                    best[q] = score
                    prev[q] = (p, action, danger)
                    heuristic = math.dist(q, target) if target else 0.0
                    heapq.heappush(queue, (score + heuristic, score, q))
        return None


@dataclass(frozen=True)
class Command:
    status: str
    key: str = ""
    turn: float = 0.0
    jump: bool = False
    replan: bool = False
    waypoint: Point | None = None
    keys: tuple[str, ...] = ()


# Yaw increases from +Z towards +X, so positive offsets move camera-right.
_STRAFE_KEYS = (
    (0, ("w",)),
    (45, ("w", "d")),
    (90, ("d",)),
    (135, ("s", "d")),
    (180, ("s",)),
    (-135, ("s", "a")),
    (-90, ("a",)),
    (-45, ("w", "a")),
)


class Controller:
    """Produces local guidance only. The caller owns movement and replanning."""

    def __init__(self, tolerance=0.3, stuck_after=1.2, min_speed=0.15,
                 pass_radius=0.0, *, strafe_walk=False):
        if not all(
            math.isfinite(x) and x > 0 for x in (tolerance, stuck_after, min_speed)
        ) or not (math.isfinite(pass_radius) and pass_radius >= 0):
            raise ValueError("Invalid controller thresholds")
        self.tolerance = tolerance
        self.stuck_after = stuck_after
        self.min_speed = min_speed
        self.pass_radius = pass_radius
        self.strafe_walk = strafe_walk
        self.reset()

    def reset(self):
        self.route = None
        self._invalid = None
        self._watch = None
        self._last = None
        self.index = 0
        self._jumped = False

    def _passed(self, route, index, p):
        """True once p is past waypoint index along a walk/step segment."""
        if self.pass_radius <= 0 or index <= 0:
            return False
        q, prev = route.points[index], route.points[index - 1]
        if abs(p[1] - q[1]) > 0.7:
            return False
        action = route.actions[index - 1] if index - 1 < len(route.actions) else "walk"
        next_action = route.actions[index] if index < len(route.actions) else "walk"
        # Never skip a point that is a takeoff/landing for a jump, drop or ladder.
        if action not in _WALK_ACTIONS or next_action not in _WALK_ACTIONS:
            return False
        ux, uz = q[0] - prev[0], q[2] - prev[2]
        length = math.hypot(ux, uz)
        if length < 1e-6:
            return False
        ux, uz = ux / length, uz / length
        rx, rz = p[0] - q[0], p[2] - q[2]
        beyond = rx * ux + rz * uz
        lateral = abs(rx * uz - rz * ux)
        return 0.0 < beyond <= 1.5 and lateral <= self.pass_radius

    def follow(self, route, position, yaw, now, alive=True):
        if not alive:
            old = route if route is not None else self.route or self._invalid
            self.reset()
            self._invalid = old
            return Command("dead")
        if route is None or route is self._invalid:
            return Command("replan", replan=True)
        p = point(position)
        if not (math.isfinite(yaw) and math.isfinite(now)):
            raise ValueError("Invalid clock or heading")
        if route is not self.route:
            self.reset()
            self.route = route
        if self._last is not None and now < self._last:
            raise ValueError("Nonmonotonic controller time")
        self._last = now
        while self.index < len(route.points):
            q = route.points[self.index]
            if not (
                math.dist(p, q) <= self.tolerance
                or self._passed(route, self.index, p)
            ):
                break
            self.index += 1
            self._watch = None
            self._jumped = False
        if self.index == len(route.points):
            return Command("arrived")
        q = route.points[self.index]
        action = route.actions[self.index - 1] if self.index else "walk"
        backward = action == "ladder" and q[1] < p[1]
        dx, dz = q[0] - p[0], q[2] - p[2]
        if backward:
            dx, dz = -dx, -dz
        delta = (
            (math.degrees(math.atan2(dx, dz)) - yaw + 180) % 360 - 180
            if dx or dz
            else 0.0
        )
        can_strafe = self.strafe_walk and action in _WALK_ACTIONS
        alignment = 20 if self.strafe_walk else 30
        if not can_strafe and abs(delta) > alignment:
            self._watch = None
            return Command("turn", turn=delta, waypoint=q)
        if self._watch is not None:
            then, old = self._watch
            dt = now - then
            if dt >= self.stuck_after:
                self._watch = None
                if math.dist(p, old) < self.min_speed * dt:
                    self._invalid = route
                    return Command("stuck", replan=True, waypoint=q)
        if self._watch is None:
            self._watch = now, p
        jump = action == "jump" and not self._jumped
        self._jumped |= jump
        key = "s" if backward else "w"
        keys = ()
        if can_strafe:
            _, keys = min(
                _STRAFE_KEYS,
                key=lambda choice: abs((delta - choice[0] + 180) % 360 - 180),
            )
            key = keys[0]
        elif self.strafe_walk:
            keys = (key,)
        return Command(action, key, delta, jump, waypoint=q, keys=keys)
