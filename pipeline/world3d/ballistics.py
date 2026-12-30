"""Predict a game projectile, its swept path and capsule contact in world units."""

from dataclasses import dataclass
from math import ceil, dist, hypot, isfinite, sqrt

from .geometry import Point, point
from .model import BODY_HEIGHT, add, angles, dot, sub


@dataclass(frozen=True)
class Weapon:
    name: str
    speed: float
    gravity: float
    reach: float
    interval: float
    calibrated: bool = False
    radius: float = .12

    def __post_init__(self):
        if not (all(map(isfinite, (self.speed,self.gravity,self.reach,self.interval,self.radius)))
                and self.speed > 0 and self.gravity >= 0 and self.reach > 0
                and self.interval > 0 and 0 < self.radius <= .5):
            raise ValueError("Invalid projectile profile")


@dataclass(frozen=True)
class Body:
    origin: Point
    velocity: Point
    gravity: float = 0.
    radius: float = 0.
    owner: int | None = None

    def __post_init__(self):
        point(self.origin)
        point(self.velocity)
        if not all(map(isfinite, (self.gravity, self.radius))) or min(self.gravity, self.radius) < 0:
            raise ValueError("Invalid projectile")

    def at(self, time):
        return add(add(self.origin, self.velocity, time), (0., -.5*self.gravity*time*time, 0.))


@dataclass(frozen=True)
class Intercept:
    yaw: float
    pitch: float
    flight: float
    distance: float
    path: Body


def solve(origin, target, velocity, weapon, delay):
    """Low arc fixed point. Reject infeasible or non-converged intercepts."""
    if not 0 <= delay <= .5:
        return None
    start = add(target, velocity, delay)
    t = dist(start,origin)/weapon.speed
    for _ in range(24):
        if not .00001 <= t <= 8:
            return None
        delta = sub(add(start,velocity,t), origin)
        direction = add(delta,(0., .5*weapon.gravity*t*t, 0.))
        t1 = hypot(*direction)/weapon.speed
        if abs(t1-t)*weapon.speed < .001:
            d = hypot(*delta)
            # Published projectile despawn distance is horizontal; a high
            # target should not be rejected by its vertical separation.
            if hypot(delta[0], delta[2]) > weapon.reach:
                return None
            body = Body(origin, tuple(q/t for q in direction), weapon.gravity)
            return Intercept(*angles(direction), t, d, body)
        t = t1
    return None


def segments(body, duration):
    # With gravity the chord error is g*dt²/8. Keep it below 5 mm.
    n = max(1, ceil(duration*max(10, sqrt(body.gravity/.04))))
    for i in range(n):
        t, end = duration*i/n, duration*(i+1)/n
        yield t,end,body.at(t),body.at(end)


def contact(a,b,base, radius=.34, height=BODY_HEIGHT):
    """First crossing of a vertical capsule by a straight segment, fraction 0..1."""
    d = sub(b,a)
    low, high = radius, height-radius
    if low > high:
        raise ValueError("Capsule too short")
    v = sub(a,base)
    if hypot(v[0],v[2],max(low-v[1],0.,v[1]-high)) <= radius:
        return 0.
    hits = []
    for y in (low, high, None):
        p = (v[0],0.,v[2]) if y is None else (v[0],v[1]-y,v[2])
        step = (d[0],0.,d[2]) if y is None else d
        A,B,C = dot(step,step),dot(p,step),dot(p,p)-radius**2
        disc = B*B-A*C
        if A<=1e-14 or disc<0:
            continue
        t=(-B-sqrt(disc))/A
        if 0<=t<=1 and (y is not None or low<=v[1]+t*d[1]<=high):
            hits.append(t)
    return min(hits,default=None)


def eta(scene, projectile, feet, velocity=(0.,0.,0.), horizon=2., radius=.34):
    """First capsule hit before a wall. Uses relative motion for each chord."""
    for start, end, a, b in segments(projectile,horizon):
        q = contact(sub(a,add(feet,velocity,start)),sub(b,add(feet,velocity,end)),
                    (0.,-projectile.radius,0.),radius+projectile.radius,BODY_HEIGHT+2*projectile.radius)
        until = b if q is None else add(a,sub(b,a),q)
        if not scene.visible(a,until,include_start=True):
            return None
        if q is not None:
            return start + (end-start)*q
    return None


def clear_path(scene, shot, blockers, delay, *, sample=None):
    """True when the swept shot reaches its target without walls or blockers.

    ``delay`` is the delay from ``sample`` (or from each blocker's own sample
    time when ``sample`` is None) to launch.  Passing the shared clock time
    keeps older blocker samples aligned with the current shot.
    """
    for start, end, a, b in segments(shot.path,shot.flight):
        if not scene.visible(a,b,include_start=True):
            return False
        for other in blockers:
            lead = delay + start
            if sample is not None:
                lead += sample - other.at
            pos = add(other.pos,other.velocity,lead)
            if contact(a,add(b,other.velocity,start-end),pos) is not None:
                return False
    return True
