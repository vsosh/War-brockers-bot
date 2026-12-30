"""One session-local coordinate frame. XYZ metres, seconds, Y up, degrees."""

from dataclasses import dataclass
from math import atan2, cos, degrees, dist, hypot, isfinite, radians, sin
from statistics import median

from .geometry import Point, point

# Exact standing eye height from the public client metadata
# (webguy.kPersonViewHeight = 2.3780488968 m) and independently corroborated
# by map-landmark reprojection in saved live frames.
HEAD_HEIGHT = 2.378048897
# Provisional hit/obstruction capsule height: covers the eye line with a
# small head-top margin; not independently measured.
BODY_HEIGHT = 2.5
# Movement clearance includes a small margin around the .34 m model capsule.
MOVE_RADIUS = .40


def add(p, v, t=1.):
    return tuple(x+t*y for x, y in zip(p, v, strict=True))


def sub(a, b):
    return add(a, b, -1.)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def wrap(angle):
    return (angle+180) % 360-180


def angles(vector):
    x, y, z = vector
    return degrees(atan2(x, z)), degrees(atan2(y, hypot(x, z)))


def forward(yaw, pitch=0.):
    a, b = radians(yaw), radians(pitch)
    return sin(a)*cos(b), sin(b), cos(a)*cos(b)


@dataclass(frozen=True)
class Track:
    uid: int
    pos: Point
    at: float
    velocity: Point = (0., 0., 0.)
    team: str = "unknown"
    hp: int | None = None
    facing: Point | None = None
    reloading: bool | None = None
    ammo: int | None = None
    protected: bool | None = None
    weapon_range: float | None = None
    weapon: int | None = None
    vehicle_type: int | None = None
    last_shot_at: float | None = None
    reload_remaining: float | None = None
    crouching: bool | None = None

    def __post_init__(self):
        if self.crouching is not None and type(self.crouching) is not bool:
            raise ValueError("Invalid crouch flag")
        if self.reload_remaining is not None and not (
                isfinite(self.reload_remaining) and 0.0 <= self.reload_remaining <= 1000.0):
            raise ValueError("Invalid reload remaining")
        if self.team not in ("unknown", "ally", "enemy", "conflict"):
            raise ValueError("Unrecognized team")
        if self.weapon is not None and (
            type(self.weapon) is not int or not 0 <= self.weapon <= 255
        ):
            raise ValueError("Invalid weapon")
        point(self.pos)
        point(self.velocity)
        if self.facing is not None:
            point(self.facing)
        if not isfinite(self.at) or type(self.uid) is not int:
            raise ValueError("Bad sample")
        if self.vehicle_type is not None and (
                type(self.vehicle_type) is not int or not 0 <= self.vehicle_type <= 7):
            raise ValueError("Invalid vehicle type")
        if self.last_shot_at is not None and not isfinite(self.last_shot_at):
            raise ValueError("Invalid last shot time")

    def fresh(self, now, limit=.20):
        return 0 <= now-self.at <= limit

    def head(self, when):
        return add(add(self.pos, self.velocity, when-self.at),
                   (0., HEAD_HEIGHT, 0.))


class Velocity:
    """Velocity estimator with a reference sample kept across tiny updates."""

    def __init__(self):
        self.ref = {}

    def reset(self):
        self.ref.clear()

    def drop(self, uid):
        self.ref.pop(uid, None)

    def estimate(self, uid, position, at, previous_velocity=(0., 0., 0.)):
        ref = self.ref.get(uid)
        if ref is None:
            self.ref[uid] = (position, at)
            return (0., 0., 0.)
        previous, previous_at = ref
        dt = at - previous_at
        if dt < .015:
            # Duplicate or near-simultaneous packets keep both the last
            # velocity and its separated reference sample.
            return previous_velocity
        if dt <= .35 and dist(position, previous) <= dt*16:
            self.ref[uid] = (position, at)
            return tuple(k/dt for k in sub(position, previous))
        self.ref[uid] = (position, at)
        return (0., 0., 0.)


class Tracks:
    """No ID or history survives connection changes, respawns or teleports."""

    def __init__(self, window=.5):
        if not isfinite(window) or window <= 0:
            raise ValueError("Invalid track window")
        self.window = float(window)
        self.items = {}
        self.connection = None
        self.last = float("-inf")
        self._velocity = Velocity()

    def forget(self, uid):
        self.items.pop(uid, None)
        self._velocity.drop(uid)

    def observe(self, packet):
        t = float(packet["ms"])/1000
        if not isfinite(t) or t < self.last:
            raise ValueError("Non-monotone observation")
        if self.connection != packet["connection"] or packet.get("respawn"):
            self.items.clear()
            self._velocity.reset()
        self.connection = packet["connection"]
        self.last = t
        self.items = {k: v for k, v in self.items.items() if v.fresh(t, self.window)}
        for uid in list(self._velocity.ref):
            if uid not in self.items:
                self._velocity.drop(uid)
        for uid, x, y, z in packet.get("positions", ()):
            if uid is None:
                continue
            p = point((x, y, z))
            previous = self.items.get(uid)
            if previous is None:
                self._velocity.ref.pop(uid, None)
                v = self._velocity.estimate(uid, p, t)
            else:
                v = self._velocity.estimate(uid, p, t, previous.velocity)
            self.items[uid] = Track(uid, p, t, v)
        return tuple(v for v in self.items.values() if v.fresh(t))


@dataclass(frozen=True)
class Camera:
    pos: Point
    yaw: float
    pitch: float
    at: float
    focal: float
    cx: float = 638.
    cy: float = 360.

    def __post_init__(self):
        point(self.pos)
        if not all(map(isfinite, (self.yaw,self.pitch,self.at,self.focal,self.cx,self.cy))) or self.focal <= 0:
            raise ValueError("Bad camera")

    def project(self, pos):
        delta = sub(pos, self.pos)
        z = dot(delta, forward(self.yaw, self.pitch))
        if z <= .01:
            return None
        x = self.cx + self.focal*dot(delta, forward(self.yaw+90))/z
        y = self.cy - self.focal*dot(delta, forward(self.yaw, self.pitch+90))/z
        if 0 <= x < 2*self.cx and 0 <= y < 2*self.cy:
            return x, y
        return None


@dataclass(frozen=True)
class Mark:
    head: tuple[float, float, float, float]
    team: str
    alive: bool
    at: float
    protected: bool | None = None
    # Optional identity bound by capture-time association (screen box ->
    # remote track).  None keeps the legacy projection association path.
    uid: int | None = None

    def __post_init__(self):
        x,y,X,Y = self.head
        if not (x < X and y < Y and all(map(isfinite, (*self.head,self.at)))):
            raise ValueError("Invalid head rectangle")
        if self.protected is not None and type(self.protected) is not bool:
            raise ValueError("Invalid protection flag")
        if self.uid is not None and (type(self.uid) is not int or self.uid < 0):
            raise ValueError("Invalid mark uid")


def marks_from_players(players, at, protections=None):
    """Reuse detector team/life votes plus optional HUD protection evidence."""
    if protections is None:
        protections = [None] * len(players)
    if len(protections) != len(players):
        raise ValueError("Protection states must match players")
    return tuple(
        Mark(tuple(p.head), p.team, p.life=="likely_alive", at, protected)
        for p, protected in zip(players, protections, strict=True)
        if p.head and not (p.torso or p.exposed or p.skyline) and p.score >= .75
    )


def associate(camera, tracks, marks):
    """Require a one-to-one head projection at image time, including rivals."""
    candidates = []
    for track in tracks:
        if not track.fresh(camera.at):
            continue
        uv = camera.project(track.head(camera.at))
        if uv is None:
            continue
        u,v = uv
        for i, m in enumerate(marks):
            x,y,X,Y = m.head
            if abs(m.at-camera.at) <= .045 and x <= u < X and y <= v < Y:
                candidates.append((track.uid,i))
    return {uid: marks[i] for uid,i in candidates
            if sum(k == uid for k,_ in candidates)==1 and sum(j == i for _,j in candidates)==1}


def bind_marks(camera, tracks, marks):
    """Combine frame-projection association with capture-bound mark ids.

    Live frames take ~0.1-0.5 s to detect, so the camera has moved on by the
    time the result arrives.  The runner associates each mark with a remote
    track at capture time and stores that ``uid`` on the mark.  Such a mark
    still has to pass every freshness/team/life/protection check in Policy;
    duplicate or conflicting bindings are dropped instead of guessed.
    """
    pairs = associate(camera, tracks, marks)
    bound = {}
    duplicate = set()
    for mark in marks:
        if mark.uid is None:
            continue
        if mark.uid in bound or mark.uid in duplicate:
            duplicate.add(mark.uid)
            bound.pop(mark.uid, None)
        else:
            bound[mark.uid] = mark
    for track in tracks:
        uid = track.uid
        if uid in duplicate:
            pairs.pop(uid, None)
            continue
        mark = bound.get(uid)
        if mark is None:
            continue
        if uid in pairs and pairs[uid] is not mark:
            pairs.pop(uid, None)
        else:
            pairs[uid] = mark
    return pairs


def calibrate(samples):
    """Median angular gain per optic and axis after filtering short outliers."""
    groups = {}
    for sight, dx, dy, yaw, pitch in samples:
        for axis, delta, angle in (("x",dx,wrap(yaw)), ("y",dy,-pitch)):
            if abs(delta) >= 5 and .001 <= angle/delta <= .5:
                groups.setdefault((sight,axis), []).append(angle/delta)
    result = {}
    for (sight,axis), values in groups.items():
        typical = median(values)
        clean = [v for v in values if abs(v-typical) <= .2*typical]
        if len(clean) >= max(5, .65*len(values)):
            result.setdefault(sight, {})[axis] = median(clean)
    return result
