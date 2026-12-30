"""Same-level detours along bridges, waterfronts and indoor corridors.

The raster only suggests an intermediate goal. Local A*, the swept body
and the ground checks still decide whether the player can take each step.
"""
import math

import cv2
import numpy as np

from .local_astar import _queries
from .model import BODY_HEIGHT, MOVE_RADIUS


_HALF_GRID = 128
_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def rising_path(scene, start, end):
    """Return the height at the end of a continuous, body-clear incline."""
    dx, dz = end[0]-start[0], end[2]-start[2]
    length = math.hypot(dx, dz)
    if not .1 <= length <= 10.:
        return None
    n = math.ceil(length/.25)
    floors, free = _queries(scene)
    prev = start
    for i in range(1, n+1):
        x, z = start[0]+dx*i/n, start[2]+dz*i/n
        y = max((h for h in floors(x,z,.60) if -.26 <= h-prev[1] <= .35), default=None)
        if y is None:
            return None
        a = prev[0], prev[1]+.35, prev[2]
        if not free(a, (x,y+.35,z), MOVE_RADIUS, BODY_HEIGHT-.25, .35):
            return None
        prev = (x,y,z)
    return prev[1]


def ramp_exit(scene, start, *, attempt=0):
    """Try one nearby sloping triangle each call, then verify the entire ramp."""
    x,y,z = start
    ids = scene._index(x-14.,z-14.,x+14.,z+14.)
    up = np.abs(scene._normal[ids,1])
    ids = ids[(up >= .60) & (up < .75) & (np.abs(scene._lo[ids,1]-y) < .6)
              & (scene._hi[ids,1]-y > 2.5) & (scene._hi[ids,1]-y < 7.)]
    if not len(ids):
        return None
    choices = []
    for tri in scene.triangles[ids[:64]]:
        low = tri[tri[:,1] < y+.6]
        if len(low) != 2:
            continue
        bx, _, bz = map(float, low.mean(axis=0))
        if math.hypot(x-bx,z-bz) > 14.:
            continue
        top = tri[tri[:,1].argmax()]
        # Follow the direction across the ramp's lower edge.
        dx,dz = float(low[0,2]-low[1,2]), float(low[1,0]-low[0,0])
        width = math.hypot(dx,dz)
        if width < .5:
            continue
        dx,dz = dx/width,dz/width
        if dx*(top[0]-bx)+dz*(top[2]-bz) < 0:
            dx,dz = -dx,-dz
        if min(abs(dx),abs(dz)) < .24:
            dx,dz = (math.copysign(1.,dx),0.) if abs(dx)>abs(dz) else (0.,math.copysign(1.,dz))
        length = float((top[0]-bx)*dx+(top[2]-bz)*dz)
        if not 2. <= length <= 7.:
            continue
        choices.append((math.hypot(x-bx,z-bz), (bx-dx,bz-dz),
                        (bx+dx*(length+1.6), float(top[1]), bz+dz*(length+1.6))))
    if not choices:
        return None
    _, (fx,fz), end = sorted(choices)[attempt % len(choices)]
    fy = max((h for h in scene.floors(fx,fz,.75) if abs(h-y) < .55), default=None)
    if fy is None:
        return None
    foot = fx,fy,fz
    ey = rising_path(scene, foot, end)
    if ey is None or abs(ey-end[1]) > .45:
        return None
    return foot, (end[0],ey,end[2])


def _surface(scene, x, height, z, *, span, fine):
    # Use the same wavefront dimensions for both scales. For corridors we
    # need half-metre cells so a two-metre door survives shoulder clearance.
    pixels_per_m = 2 if fine else 1
    lo, hi = scene._lo, scene._hi
    bounds = ((hi[:, 0] >= x) & (hi[:, 2] >= z)
              & (lo[:, 0] <= x+2*span) & (lo[:, 2] <= z+2*span))
    level = (bounds & (lo[:, 1] >= height-.75) & (hi[:, 1] <= height+.75)
             & (np.abs(scene._normal[:, 1]) >= .75))
    if fine:
        # Inside, avoid short furniture and protrusions above the doorway.
        walls = (bounds & (lo[:, 1] < height+BODY_HEIGHT) & (hi[:, 1] > height+.4)
                 & (np.abs(scene._normal[:, 1]) < .75))
    else:
        walls = (bounds & (lo[:, 1] < height+.7) & (hi[:, 1] > height+1.6)
                 & (np.abs(scene._normal[:, 1]) < .4))
    side = 2*span*pixels_per_m+1
    mask = np.zeros((side, side), np.uint8)

    def project(selected):
        triangles = scene.triangles[selected][:, :, (0, 2)]
        return np.ascontiguousarray(np.rint((triangles - (x, z))*pixels_per_m), np.int32)

    for tri in project(level):
        cv2.fillConvexPoly(mask, tri, 255)
    obstacles = project(walls)
    if len(obstacles):
        cv2.polylines(mask, obstacles, True, 0)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    return mask if fine else mask[::2, ::2].copy()


def detour(scene, start, goals, *, wall=False):
    """Return (uid, waypoint) toward a reachable approach, or no suggestion."""
    if not goals:
        return None
    if wall:
        # A two-metre grid can miss doorways and vehicle-sized obstacles
        # around a spawn. Look for an exit before solving the whole journey.
        # Bound the target to the local raster, including the offset allowed
        # by its cache. Only the proposed first leg is used for navigation.
        local = {}
        for uid, goal in goals.items():
            span = math.dist(start, goal)
            scale = 42. / span if span > 42. else 1.
            local[uid] = tuple(a+(b-a)*scale for a,b in zip(start, goal))
        bypass = _search(scene, start, local, fine=True)
        if bypass:
            return bypass
    coarse = _search(scene, start, goals, fine=False)
    if coarse or wall:
        return coarse
    nearby = {uid: g for uid, g in goals.items() if math.dist(start, g) <= 64.}
    return _search(scene, start, nearby, fine=True) if nearby else None


def _search(scene, start, goals, *, fine):
    x, y, z = start
    cell = .5 if fine else 2
    span = int(_HALF_GRID * cell)
    cache_key = "_floor_mask_fine" if fine else "_floor_mask"
    cached = getattr(scene, cache_key, None)
    if (cached is None or abs(cached[1]-y) > .65
            or max(abs(cached[0]+span-x), abs(cached[2]+span-z)) > 50*cell):
        left, top = round(x)-span, round(z)-span
        cached = left, y, top, _surface(scene, left, y, top, span=span, fine=fine)
        setattr(scene, cache_key, cached)
    left, _, top, mask = cached
    u, v = round((x-left)/cell), round((z-top)/cell)
    # A player pressed against the edge can be just outside the eroded deck.
    near = mask[v-2:v+3, u-2:u+3]
    rows, cols = np.nonzero(near)
    if not len(rows):
        return None
    i = np.argmin((rows-2)**2 + (cols-2)**2)
    v, u = v+int(rows[i])-2, u+int(cols[i])-2
    # Wavefront distance shared across all opponents.
    wave = np.zeros_like(mask)
    wave[v, u] = 255
    step = np.empty_like(mask)
    reached = 1
    for i in range(160):
        cv2.dilate(wave, _CROSS, dst=step)
        cv2.subtract(step, 1, dst=step)
        cv2.bitwise_and(step, mask, dst=step)
        cv2.max(wave, step, dst=wave)
        if i % 16 == 15:
            count = cv2.countNonZero(wave)
            if count == reached:
                break
            reached = count
    rows, cols = np.nonzero(wave)
    cost = cell * (255 - wave[rows, cols].astype(np.int32))
    xs, zs = left+cols*cell, top+rows*cell
    best = None
    for uid, goal in goals.items():
        gx, gy, gz = goal
        remaining = np.hypot(xs-gx, zs-gz)
        index = np.argmin(remaining + cost*.12)
        if remaining[index] > 16. or cost[index] < 14.:
            continue
        score = cost[index] + 3.*remaining[index] + 2.*abs(y-gy)
        if best is None or score < best[0]:
            best = score, uid, int(rows[index]), int(cols[index])
    if best is None:
        return None
    _, uid, r, c = best
    # Backtrack to a point within the local planner's working range.
    limit = 16. if fine else 20.
    while wave[r, c] < 255 - limit/cell:
        options = [(a,b) for a,b in ((r+1,c),(r-1,c),(r,c-1),(r,c+1))
                   if 0 <= a < wave.shape[0] and 0 <= b < wave.shape[1]
                   and wave[a,b] > wave[r,c]]
        if not options:
            return None
        r, c = min(options, key=lambda p: (p[0]-v)**2+(p[1]-u)**2)
    wx, wz = left+c*cell, top+r*cell
    floors = [h for h in scene.floors(wx, wz, .75) if abs(h-y) <= 1.]
    if not floors or math.hypot(wx-x,wz-z) < 6.:
        return None
    return uid, (wx, max(floors), wz)
