"""Bounded terrain-grid A* on Scene geometry for obstacle-aware local routes."""

import heapq
from functools import lru_cache
from math import ceil, dist, hypot, sqrt
from time import monotonic

from .geometry import Scene

_DIRS = (
    (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (1, -1), (-1, 1), (-1, -1),
)
_DIAGONAL_EXTRA = sqrt(2) - 1


def _queries(scene):
    """Cache pure mesh queries only. Route budgets and jams change every search."""
    if type(scene) is not Scene or "free" in vars(scene) or "floors" in vars(scene):
        return scene.floors, scene.free
    queries = getattr(scene, "_route_queries", None)
    if queries is None:
        queries = (lru_cache(maxsize=8192)(scene.floors),
                   lru_cache(maxsize=32768)(scene.free))
        scene._route_queries = queries
    return queries


def crosses_stall(a, b, stall):
    """Exclude a recent jam on the same floor, but permit leaving its radius."""
    if stall is None or min(a[1], b[1]) > stall[1]+1 or max(a[1], b[1]) < stall[1]-1:
        return False
    x, z = a[0]-stall[0], a[2]-stall[2]
    dx, dz = b[0]-a[0], b[2]-a[2]
    dot = x*dx + z*dz
    if dot >= 0:
        return False
    t = min(1., -dot / (dx*dx + dz*dz))
    return hypot(x+t*dx, z+t*dz) < 1.15


def ground_ahead(scene, pos, end):
    """Follow a walkable surface under the actual step, including bridge edges."""
    dx, dz = end[0] - pos[0], end[2] - pos[2]
    samples = max(1, ceil(hypot(dx, dz) / .60))
    y = pos[1]
    for i in range(1, samples + 1):
        x, z = pos[0] + dx*i/samples, pos[2] + dz*i/samples
        # A slope can continue rising. A floor far below the deck, or an
        # overhead floor on the next storey, is not support for this step.
        y = max((h for h in scene.floors(x, z, .75) if -.95 <= h-y <= .60), default=None)
        if y is None:
            return False
    return True


def threshold_clear(scene, start, end, radius, body_height, *, step=.35):
    """Check a short low sill between two supported floor points."""
    if abs(start[1]-end[1]) > step or dist(start, end) > 3.8:
        return False
    # Do not tilt the box down through a raised threshold as we leave it.
    # Keep full height above the step and the original shoulder width.
    y = start[1] + step
    _, free = _queries(scene)
    return (free((start[0], y, start[2]), (end[0], y, end[2]), radius, body_height, step)
            and ground_ahead(scene, start, end))


def uphill_clear(scene, start, end, radius, body_height, *, step=.35, min_cos=.75,
                 deadline=None, follow_floor=False):
    """Follow a continuous rise under the feet, including overlapping stair meshes."""
    dx, dz = end[0]-start[0], end[2]-start[2]
    span = hypot(dx, dz)
    if not .5 <= span <= 3.8 or not hasattr(scene, "floors"):
        return False
    if not follow_floor and not .18 <= end[1]-start[1] <= .9*span:
        return False
    n = ceil(span/.32)
    prev = start
    # Keep shoulder width and head clearance. Only the toe of the box
    # can overlap the uphill surface under the front of the footprint.
    lift = min(.40, .25 + step)
    if lift >= body_height - step:
        return False
    floors_at, free = _queries(scene)
    for i in range(1, n+1):
        if deadline is not None and monotonic() >= deadline:
            return False
        x, z = start[0]+dx*i/n, start[2]+dz*i/n
        try:
            floors = floors_at(x, z, min_cos)
            y = max((h for h in floors if -.06 <= h-prev[1] <= min(step, .9*span/n)), default=None)
            if y is None:
                return False
            a = (prev[0], prev[1]+lift, prev[2])
            b = (x, y+lift, z)
            if deadline is not None and monotonic() >= deadline:
                return False
            if not free(a, b, radius, body_height-lift, step):
                return False
            prev = (x,y,z)
        except (TypeError, ValueError):
            return False
    return prev[1]-start[1] >= .18 and (follow_floor or abs(prev[1]-end[1]) <= .08)


def plan_local_path(start, goal, scene, *, cell=2.0, max_expansions=1400,
                    max_step_up=1.4, max_drop=3.8, radius=0.28,
                    margin_cells=14, height=1.8, step=0.35, min_cos=0.819,
                    goal_tol_cells=2, lift=0.25, time_budget_s=0.035,
                    allow_partial=False, stall=None, thresholds=False):
    """Return checked waypoints to a supported goal, a partial route, or None."""
    if scene is None or not hasattr(scene, "free") or not hasattr(scene, "floors"):
        return None
    start = tuple(map(float, start))
    goal = tuple(map(float, goal))
    si, sj = round(start[0] / cell), round(start[2] / cell)
    gi, gj = round(goal[0] / cell), round(goal[2] / cell)
    margin = max(6, int(margin_cells))
    i_min, i_max = min(si, gi) - margin, max(si, gi) + margin
    j_min, j_max = min(sj, gj) - margin, max(sj, gj) + margin
    deadline = monotonic() + time_budget_s
    floor_tol = max(step, 0.6)
    probe = min(0.7 * radius, 0.3 * cell)
    floors_cache = {}
    edge_cache = {}
    floor_query, free_query = _queries(scene)

    def floors_at(x, z):
        key = (x, z)
        if key not in floors_cache:
            if monotonic() >= deadline:
                return ()
            try:
                try:
                    floors_cache[key] = tuple(floor_query(x, z, min_cos) or ())
                except TypeError:
                    floors_cache[key] = tuple(floor_query(x, z) or ())
            except Exception:
                floors_cache[key] = ()
        return floors_cache[key]

    def supports(x, z, lowest, highest):
        surfaces = floors_at(x, z)
        if not any(lowest <= y <= highest for y in surfaces):
            # A grid center can fall in a seam even when the footprint has support.
            nearby = {y for dx, dz in _DIRS
                      for y in floors_at(x + dx * probe, z + dz * probe)}
            surfaces = tuple(sorted(nearby.union(surfaces)))
        # A second surface inside the body rules out this standing height.
        # Classic terrain often has overlapping road, sand and detail meshes.
        # Inside the toe allowance only the top surface can be stood on.
        clearance = 0. if thresholds else lift + step
        return tuple(y for y in surfaces if lowest <= y <= highest and not any(
            clearance < ceiling - y <= lift + height for ceiling in surfaces
        ))

    def edge_ok(a_pt, b_pt):
        if crosses_stall(a_pt, b_pt, stall):
            return False
        ekey = (a_pt, b_pt)
        hit = edge_cache.get(ekey)
        if hit is not None:
            return hit
        if monotonic() >= deadline:
            return False
        a2 = (a_pt[0], a_pt[1] + lift, a_pt[2])
        b2 = (b_pt[0], b_pt[1] + lift, b_pt[2])
        try:
            try:
                ok = bool(free_query(a2, b2, radius, height, step))
            except TypeError:
                ok = bool(free_query(a2, b2, radius, height))
        except Exception:
            ok = False
        if not ok and thresholds and monotonic() < deadline:
            ok = threshold_clear(scene, a_pt, b_pt, radius, height+lift, step=step)
        if not ok and b_pt[1] > a_pt[1] and lift <= .25:
            ok = uphill_clear(scene, a_pt, b_pt, radius, height+lift, step=step,
                              min_cos=min_cos, deadline=deadline)
        edge_cache[ekey] = ok
        return ok

    def shortcut_ok(a, b):
        if not edge_ok(a, b):
            return False
        dx, dy, dz = (end - start for start, end in zip(a, b, strict=True))
        samples = ceil(hypot(dx, dz) / (0.5 * cell))
        for i in range(1, samples):
            t = i / samples
            x, y, z = a[0] + dx * t, a[1] + dy * t, a[2] + dz * t
            if not supports(x, z, y - floor_tol, y + floor_tol):
                return False
        return True

    # A distant mobile target need not be on our floor. On an open stretch,
    # return one fully checked leg before spending a tick expanding the grid.
    # Keep the grid search after a jam so it can backtrack around a corner.
    span = hypot(goal[0]-start[0], goal[2]-start[2])
    if thresholds and allow_partial and stall is None and span >= 12. and max_expansions > 0:
        fraction = 7.5 / span
        x = start[0] + fraction*(goal[0]-start[0])
        z = start[2] + fraction*(goal[2]-start[2])
        end = supports(x, z, start[1]-step, start[1]+step)
        if end:
            waypoint = (x, max(end), z)
            if edge_ok(start, waypoint):
                for i in range(1, 15):
                    px, y, pz = (a + (b-a)*i/15 for a,b in zip(start, waypoint))
                    if not supports(px, pz, y-step, y+step):
                        break
                else:
                    return [waypoint]

    goal_heights = supports(goal[0], goal[2], goal[1] - floor_tol, goal[1] + floor_tol)
    goal_supported = bool(goal_heights)
    if goal_supported:
        goal = (goal[0], min(goal_heights, key=lambda y: abs(y - goal[1])), goal[2])
    elif not allow_partial:
        return None

    def estimate(p):
        dx, dz = abs(p[0] - goal[0]), abs(p[2] - goal[2])
        return hypot(max(dx, dz) + _DIAGONAL_EXTRA * min(dx, dz), p[1] - goal[1])

    # The actual position and the centre of its cell are different states.
    # A player beside a narrow doorway may have to line up *in this cell*
    # before any edge into the passage is clear.
    off_centre = hypot(si*cell-start[0], sj*cell-start[2]) > .10
    start_node = (si, sj, start[1], "start") if off_centre else (si, sj, start[1])
    best_g = {start_node: 0.0}
    best_pt = {start_node: start}
    prev = {}
    start_distance = dist(start, goal)
    queue = [(estimate(start), 0.0, start_node)]
    expanded = 0
    found = None
    tol2 = max(0, int(goal_tol_cells)) ** 2
    best_partial = None
    best_partial_h = start_distance - 1.5 * cell
    # After an escape, returning along the same corridor can look like
    # progress when a bounded search stops early. Require a partial path
    # to improve on the jam too. A complete path is always eligible.
    if stall is not None and abs(start[1] - stall[1]) < 1.:
        best_partial_h = min(best_partial_h, dist(stall, goal) - 1.5 * cell)
    detour = None
    detour_score = float("inf")

    while queue and expanded < max_expansions and monotonic() < deadline:
        _, neg_cost, cur = heapq.heappop(queue)
        cost = -neg_cost
        if cost > best_g.get(cur, float("inf")) + 1e-9:
            continue
        expanded += 1
        ci, cj, cy = cur[:3]
        a_pt = best_pt[cur]
        near_goal = (ci - gi) ** 2 + (cj - gj) ** 2 <= tol2
        same_floor = abs(cy - goal[1]) <= floor_tol
        if goal_supported and near_goal and same_floor and shortcut_ok(a_pt, goal):
            found = cur
            break
        if allow_partial and cost >= 5.0 and (same_floor or not near_goal):
            remaining = dist(a_pt, goal)
            if remaining < best_partial_h:
                best_partial_h = remaining
                best_partial = cur
        # A dead end may have no reachable cell closer to the target. Once
        # a jam is confirmed, keep an exit along already checked edges. Do
        # not use it when the search found any route making real progress.
        if allow_partial and stall is not None and best_partial is None:
            travel = hypot(a_pt[0]-start[0], a_pt[2]-start[2])
            if travel >= 3. and dist(a_pt, stall) > dist(start, stall) + 1.:
                score = dist(a_pt, goal) + .25*cost + 2.*max(0., 6.-travel)
                if score < detour_score:
                    detour, detour_score = cur, score
        directions = _DIRS + ((0, 0),) if cur == start_node and off_centre else _DIRS
        for dx, dz in directions:
            ni, nj = ci + dx, cj + dz
            if not (i_min <= ni <= i_max and j_min <= nj <= j_max):
                continue
            x, z = ni * cell, nj * cell
            heights = supports(x, z, cy - max_drop, cy + max_step_up)
            if not heights:
                continue
            if dx and dz:
                if not (edge_ok(a_pt, (x, cy, cj * cell))
                        or edge_ok(a_pt, (ci * cell, cy, z))):
                    continue
            for h in heights:
                nxt = (ni, nj, h)
                b_pt = (x, h, z)
                if not (dx or dz) and (abs(h-cy) > step or not shortcut_ok(a_pt, b_pt)):
                    continue
                new_cost = cost + dist(a_pt, b_pt)
                if new_cost >= best_g.get(nxt, float("inf")) - 1e-9 or not edge_ok(a_pt, b_pt):
                    continue
                best_g[nxt] = new_cost
                best_pt[nxt] = b_pt
                prev[nxt] = cur
                heapq.heappush(queue, (new_cost + estimate(b_pt), -new_cost, nxt))

    node = found if found is not None else best_partial
    if node is None:
        node = detour
    if node is None:
        return None

    raw = []
    while node != start_node:
        raw.append(best_pt[node])
        node = prev[node]
    raw.append(start)
    raw.reverse()
    if found is not None and raw[-1] != goal:
        raw.append(goal)

    out = [raw[0]]
    i = 0
    while i < len(raw) - 1:
        j = min(len(raw) - 1, i + 4)
        while j > i + 1:
            a_pt, b_pt = out[-1], raw[j]
            if abs(b_pt[1] - a_pt[1]) <= 1.0 and shortcut_ok(a_pt, b_pt):
                break
            j -= 1
        # Adjacent edges were checked during expansion or the goal connection.
        out.append(raw[j])
        i = j
    return out[1:]
