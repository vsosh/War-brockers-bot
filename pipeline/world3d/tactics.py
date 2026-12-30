"""Mode-aware tactical goal planner for the live 3D bot.

Coordinates are world XYZ positions of the player's feet (metres, Y up).
The planner is deterministic for a fixed seed and never mutates ``agent``.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from time import monotonic

from .navigation import Navigator

_OBJECTIVE_MODES = frozenset((2, 3, 7, 8, 9, 10, 16))
_LOBBY_STATES = frozenset((0, 1))
_RESULTS_STATE = 3
_CELL_SIZE = 24.0
_ARRIVAL_RADIUS = 1.8
_MIN_GOAL_DIST = 2.5
_DEATH_MEMORY_S = 25.0
_NOVELTY_MEMORY_S = 15.0
_BLACKLIST_S = 20.0
_ROUTE_PROBE_BUDGET_S = 0.075


def _get(obj, name, default=None):
    if obj is None:
        return default
    try:
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)
    except Exception:
        return default


def _point(value):
    if value is None:
        return None
    try:
        if isinstance(value, (str, bytes)) or len(value) < 3:
            return None
        out = []
        for i in range(3):
            v = value[i]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            v = float(v)
            if not math.isfinite(v):
                return None
            out.append(v)
        return (out[0], out[1], out[2])
    except Exception:
        return None


def _point2(value):
    if value is None or isinstance(value, (str, bytes)):
        return None
    try:
        if len(value) != 2:
            return None
        x, z = value[0], value[1]
        if isinstance(x, bool) or isinstance(z, bool):
            return None
        x, z = float(x), float(z)
        return (x, z) if math.isfinite(x) and math.isfinite(z) else None
    except Exception:
        return None


def _xz_dist(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


def _xz_angle(dx, dz):
    return math.atan2(dx, dz)


def _angle_diff(a, b):
    d = (a - b) % math.tau
    if d > math.pi:
        d -= math.tau
    return abs(d)


def _mean_point(points, default_y=0.0):
    pts = list(points)
    if not pts:
        return None
    n = float(len(pts))
    return (
        sum(p[0] for p in pts) / n,
        sum(p[1] for p in pts) / n if len(pts[0]) > 2 else default_y,
        sum(p[2] for p in pts) / n,
    )


class TacticalPlanner:
    """Pick and hold strategic combat/objective goals for ``LiveAgent``."""

    def __init__(
        self,
        *,
        seed=0,
        goal_timeout_s=18.0,
        retarget_interval_s=2.5,
        objective_points=None,
        hysteresis_s=3.0,
    ):
        self._rng = random.Random(seed)
        self.goal_timeout_s = self._positive(goal_timeout_s, 18.0)
        self.retarget_interval_s = self._positive(retarget_interval_s, 2.5)
        self.hysteresis_s = max(0.0, self._number(hysteresis_s, 3.0))
        self.arrival_radius = _ARRIVAL_RADIUS
        self.objective_points = (
            dict(objective_points) if isinstance(objective_points, dict) else {}
        )
        self._map_names = self._load_map_names()

        self._goal = None
        self._goal_at = 0.0
        self._goal_reason = None
        self._goal_hint_pos = None
        self._goal_had_enemies = False
        self._last_strategic_check = 0.0
        self._next_retry_at = 0.0
        self.last_goal_change_at = None

        self._context = None
        self._last_now = None
        self._prev_local_pos = None
        self._prev_hp = None
        self._prev_dead = False

        self._blacklist = []
        self._recent_goals = []
        self._death_spots = []
        self._no_route_count = 0
        self._other_fail_count = 0
        self._failure_cooldown_until = 0.0

        self._hint_point = None
        self._hint_at = None
        self._hint_ttl = 15.0
        self._hint_seq = 0

        self._hot_cell_count = 0
        self._stats = {
            "goals_picked": 0,
            "goal_switches": 0,
            "refreshes": 0,
            "cached_returns": 0,
            "reason_counts": {},
            "no_route_events": 0,
            "nav_plan_calls": 0,
            "nav_budget_exhausted": 0,
            "blacklists_added": 0,
            "death_spots_recorded": 0,
        }

    @staticmethod
    def _number(value, default):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        value = float(value)
        return value if math.isfinite(value) else default

    @classmethod
    def _positive(cls, value, default):
        value = cls._number(value, default)
        return value if value > 0 else default

    @staticmethod
    def _load_map_names():
        try:
            path = Path(__file__).resolve().with_name("map_names.json")
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @property
    def goal(self):
        return self._goal

    def set_objective_hint(self, point, at=None, ttl=15.0):
        """Supply a seen objective position; ``at`` defaults to last tick time."""
        if point is None:
            if self._hint_point is not None:
                self._hint_seq += 1
            self._hint_point = None
            self._hint_at = None
            return
        p = _point(point)
        if p is None:
            return
        stamp = self._number(at, None) if at is not None else self._last_now
        ttl_value = self._number(ttl, 15.0)
        if ttl_value < 0:
            ttl_value = 15.0
        moved = (
            self._hint_point is None
            or math.dist(p, self._hint_point) > 3.0
            or self._hint_point is not None and self._hint_at is None
        )
        self._hint_point = p
        self._hint_at = stamp
        self._hint_ttl = ttl_value
        if moved:
            self._hint_seq += 1

    def stats(self) -> dict:
        now = self._last_now
        age = None
        if self._goal is not None and now is not None:
            age = round(max(0.0, now - self._goal_at), 4)
        active_blacklist = sum(
            1 for _, until in self._blacklist if now is None or until > now
        )
        area = self._context[2] if self._context is not None else None
        map_name = self._map_names.get(str(area)) if area is not None else None
        out = {
            "goals_picked": self._stats["goals_picked"],
            "goal_switches": self._stats["goal_switches"],
            "refreshes": self._stats["refreshes"],
            "cached_returns": self._stats["cached_returns"],
            "reason_counts": dict(self._stats["reason_counts"]),
            "current_goal": list(self._goal) if self._goal is not None else None,
            "current_goal_reason": self._goal_reason,
            "goal_reason": self._goal_reason,
            "current_goal_age_s": age,
            "goal_age_s": age,
            "last_goal_change_at": self.last_goal_change_at,
            "hot_cell_count": int(self._hot_cell_count),
            "blacklisted_count": active_blacklist,
            "no_route_events": self._stats["no_route_events"],
            "nav_plan_calls": self._stats["nav_plan_calls"],
            "nav_budget_exhausted": self._stats["nav_budget_exhausted"],
            "blacklists_added": self._stats["blacklists_added"],
            "death_spots_recorded": self._stats["death_spots_recorded"],
            "recent_death_spots": len(self._death_spots),
            "hint_active": self._hint_point is not None,
            "map_name": map_name,
        }
        return json.loads(json.dumps(out, allow_nan=False))

    def live_objective(self, agent, now):
        now_value = self._number(now, None)
        if now_value is None:
            return self._goal if self._is_finite_point(self._goal) else None
        now = now_value
        self._last_now = now

        feed = _get(agent, "feed")
        map_info = _get(feed, "map_info")
        if callable(map_info):
            try:
                map_info = map_info()
            except Exception:
                map_info = None
        state = self._int_or_none(_get(map_info, "state"))
        area = _get(map_info, "area")
        mode = self._int_or_none(_get(map_info, "mode"))
        mode = 0 if mode is None else mode
        use_teams = bool(_get(map_info, "use_teams", False))
        generation = _get(feed, "generation")
        connection = _get(feed, "connection")
        context = (generation, connection, area, mode, use_teams, state)

        if self._context != context:
            self._on_context_change(context, area, generation, now)
        self._context = context

        if state == _RESULTS_STATE:
            self._goal = None
            self._goal_reason = None
            return None
        if state in _LOBBY_STATES:
            return None

        nav = _get(agent, "nav")
        if nav is None:
            return None

        snap = self._feed_call(feed, "snapshot", now)
        local_track = _get(snap, "local")
        local = _point(_get(local_track, "pos"))
        self._update_death_tracking(feed, local, now)

        self._prune_transient(now)

        failure = self._observe_navigation(agent, now)
        self._prune_blacklist(now)

        if local is None:
            return self._goal if self._is_finite_point(self._goal) else None

        goal = self._goal
        goal_age = now - self._goal_at if goal is not None else None
        force_reason = None
        if goal is None or not self._is_finite_point(goal):
            self._goal = None
            force_reason = "initial"
            if now < self._next_retry_at:
                return None
        elif failure:
            force_reason = "nav_failure"
        elif math.dist(local, goal) <= self.arrival_radius:
            force_reason = "arrived"
        elif goal_age is not None and goal_age > self.goal_timeout_s:
            force_reason = "timeout"

        if force_reason is None:
            if self._strategic_change_due(agent, feed, now, snap, local, use_teams, mode):
                force_reason = "situation"

        if force_reason is None:
            self._stats["cached_returns"] += 1
            return goal

        if (
            failure
            and goal is not None
            and self._is_finite_point(goal)
        ):
            self._add_blacklist(goal, now + _BLACKLIST_S)
            self._stats["no_route_events"] += 1

        self._no_route_count = 0
        self._other_fail_count = 0

        picked = self._pick_goal(
            agent, feed, nav, now, local, snap, mode, use_teams,
            prefer_reason=force_reason,
        )
        self._stats["refreshes"] += 1
        if picked is None:
            self._goal = None
            self._goal_reason = None
            self._next_retry_at = now + min(1.0, self.retarget_interval_s)
            return None

        point, reason, used_hint, hint_pos, had_enemies = picked
        if not self._valid_goal_point(point, local):
            self._goal = None
            self._goal_reason = None
            self._next_retry_at = now + min(1.0, self.retarget_interval_s)
            return None

        previous = self._goal
        self._goal = (float(point[0]), float(point[1]), float(point[2]))
        self._goal_at = now
        self._goal_reason = reason
        self._goal_hint_pos = hint_pos
        self._goal_had_enemies = had_enemies
        self.last_goal_change_at = now
        self._last_strategic_check = now
        self._next_retry_at = 0.0
        self._failure_cooldown_until = (
            now + 1.0 if force_reason == "nav_failure" else 0.0
        )
        self._recent_goals.append((self._goal, now))
        self._stats["goals_picked"] += 1
        if previous is not None:
            self._stats["goal_switches"] += 1
        reasons = self._stats["reason_counts"]
        reasons[reason] = reasons.get(reason, 0) + 1
        return self._goal

    def _on_context_change(self, context, area, generation, now):
        prev = self._context
        if (
            prev is not None
            and prev[0] != generation
            and prev[2] == area
            and self._prev_local_pos is not None
        ):
            self._record_death_spot(self._prev_local_pos, now)
        self._context = context
        self._goal = None
        self._goal_reason = None
        self._goal_hint_pos = None
        self._no_route_count = 0
        self._other_fail_count = 0
        self._next_retry_at = 0.0
        self._blacklist.clear()

    def _strategic_change_due(self, agent, feed, now, snap, local, use_teams, mode):
        if now - self._goal_at < self.hysteresis_s:
            return False
        hint = self._fresh_hint(now)
        if hint is not None:
            if self._goal_reason != "objective_hint" or self._goal_hint_pos is None:
                return True
            if math.dist(hint, self._goal_hint_pos) > 4.0:
                return True
        if now - self._last_strategic_check < self.retarget_interval_s:
            return False
        self._last_strategic_check = now
        if self._goal_had_enemies and self._goal_reason in (
            "flank", "hot_zone", "flank_cluster", "hot_direct", "team_front",
        ):
            infos = self._actor_infos(feed, now)
            remotes = _get(snap, "remotes", ()) or ()
            enemies, _ = self._collect_actors(remotes, infos, use_teams)
            if not enemies:
                return True
        return False

    def _observe_navigation(self, agent, now):
        if now < self._failure_cooldown_until:
            return False
        plan = _get(agent, "_last_plan")
        if plan is None:
            self._no_route_count = 0
            self._other_fail_count = 0
            return False
        status = _get(plan, "status")
        action = _get(plan, "action")
        replan = bool(_get(plan, "replan", False))
        if status == "no_route":
            self._no_route_count += 1
            self._other_fail_count = 0
        elif status in ("stuck", "replan") or action == "stuck" or replan:
            self._other_fail_count += 1
            self._no_route_count = max(0, self._no_route_count - 1)
        else:
            self._no_route_count = 0
            self._other_fail_count = 0
        return self._no_route_count >= 3 or self._other_fail_count >= 8

    def _update_death_tracking(self, feed, local, now):
        status = self._feed_call(feed, "local_status", now)
        hp_value = self._number(_get(status, "hp"), None)
        local_dead = bool(_get(feed, "local_dead", False))
        dead_now = local_dead or (hp_value is not None and hp_value <= 0)
        was_dead = self._prev_dead or (
            self._prev_hp is not None and self._prev_hp <= 0
        )
        pos = local or self._prev_local_pos
        if dead_now and not was_dead and pos is not None and self._prev_local_pos is not None:
            self._record_death_spot(pos, now)
        if hp_value is not None:
            self._prev_hp = hp_value
        self._prev_dead = dead_now
        if local is not None:
            self._prev_local_pos = local

    def _record_death_spot(self, pos, now):
        self._death_spots = [
            (p, t) for p, t in self._death_spots if now - t <= _DEATH_MEMORY_S
        ]
        if not self._death_spots or math.dist(pos, self._death_spots[-1][0]) > 4.0:
            self._death_spots.append((pos, now))
            self._stats["death_spots_recorded"] += 1

    def _prune_transient(self, now):
        self._recent_goals = [
            (p, t) for p, t in self._recent_goals if now - t <= _NOVELTY_MEMORY_S
        ]
        self._death_spots = [
            (p, t) for p, t in self._death_spots if now - t <= _DEATH_MEMORY_S
        ]

    def _prune_blacklist(self, now):
        self._blacklist = [(p, t) for p, t in self._blacklist if t > now]

    def _add_blacklist(self, point, until):
        for p, _ in self._blacklist:
            if math.dist(p, point) < 8.0:
                return
        self._blacklist.append((point, until))
        self._stats["blacklists_added"] += 1

    def _is_blacklisted(self, point):
        return any(math.dist(point, p) <= 8.0 for p, _ in self._blacklist)

    def _fresh_hint(self, now):
        if self._hint_point is None:
            return None
        if self._hint_at is None:
            self._hint_at = now
        if now - self._hint_at <= self._hint_ttl:
            return self._hint_point
        return None

    # ---------- feed adapters ----------

    @staticmethod
    def _feed_call(feed, name, now, **kwargs):
        fn = _get(feed, name)
        if not callable(fn):
            return None
        try:
            return fn(now, **kwargs)
        except TypeError:
            try:
                return fn(now)
            except Exception:
                return None
        except Exception:
            return None

    def _actor_infos(self, feed, now):
        out = self._feed_call(feed, "actor_infos", now)
        if not out:
            return ()
        try:
            return tuple(out)
        except Exception:
            return ()

    @staticmethod
    def _events(feed, name, now, window=8.0):
        fn = _get(feed, name)
        if not callable(fn):
            return ()
        for args, kwargs in (
            ((now,), {"window": window}),
            ((now, window), {}),
            ((now,), {}),
        ):
            try:
                out = fn(*args, **kwargs)
                return tuple(out) if out else ()
            except TypeError:
                continue
            except Exception:
                return ()
        return ()

    # ---------- candidate selection ----------

    def _pick_goal(
        self, agent, feed, nav, now, local, snap, mode, use_teams, prefer_reason
    ):
        scene = _get(agent, "scene")
        infos = self._actor_infos(feed, now)
        remotes = _get(snap, "remotes", ()) or ()
        try:
            remotes = tuple(remotes)
        except Exception:
            remotes = ()
        enemies, allies = self._collect_actors(remotes, infos, use_teams)

        effects = self._events(feed, "effects", now, window=8.0)
        hits = self._events(feed, "hits", now, window=8.0)
        cells = self._build_heat_cells(effects, hits, enemies)
        self._hot_cell_count = len(cells)
        hot_cells = sorted(
            cells.values(), key=lambda c: (-c["heat"], c["x"], c["z"])
        )

        hint = self._fresh_hint(now)
        raw = []
        seen = set()
        add = lambda p, kind, anchor=None, hint_pos=None, bonus=0.0: self._add_raw(
            raw, seen, p, kind, anchor, hint_pos, bonus, local
        )

        if hint is not None:
            self._gen_hint_candidates(hint, local, add)

        obj_pts = self._objective_points_for(mode, local)
        if obj_pts:
            for p in obj_pts:
                add(p, "objective_point", anchor=p, bonus=50.0)
                for k in range(4):
                    a = math.tau * k / 4.0
                    q = (p[0] + math.cos(a) * 4.5, p[1], p[2] + math.sin(a) * 4.5)
                    add(q, "objective_point", anchor=p, bonus=46.0)

        team_anchor = None
        ally_centroid = _mean_point(allies) if allies else None
        enemy_centroid = _mean_point([e[0] for e in enemies]) if enemies else None
        if use_teams and ally_centroid is not None:
            focus = enemy_centroid
            if focus is None and hot_cells:
                top = hot_cells[0]
                focus = (top["x"], top["y"], top["z"])
            if focus is not None:
                team_anchor = (
                    ally_centroid[0] + 0.7 * (focus[0] - ally_centroid[0]),
                    ally_centroid[1] + 0.7 * (focus[1] - ally_centroid[1]),
                    ally_centroid[2] + 0.7 * (focus[2] - ally_centroid[2]),
                )
                kind = (
                    "objective_contested" if mode in _OBJECTIVE_MODES else "team_front"
                )
                self._gen_anchor_candidates(
                    team_anchor, local, kind, add, bonus=24.0
                )

        if mode in _OBJECTIVE_MODES and ally_centroid is not None and enemy_centroid is not None:
            mid = (
                0.5 * (ally_centroid[0] + enemy_centroid[0]),
                0.5 * (ally_centroid[1] + enemy_centroid[1]),
                0.5 * (ally_centroid[2] + enemy_centroid[2]),
            )
            self._gen_anchor_candidates(mid, local, "objective_contested", add, bonus=28.0)

        self._gen_hot_candidates(hot_cells, local, add)

        for radius, count in ((24.0, 12), (34.0, 12), (44.0, 8)):
            phase = self._rng.uniform(0.0, math.tau / count)
            for k in range(count):
                a = phase + math.tau * k / count
                p = (
                    local[0] + math.sin(a) * radius,
                    local[1],
                    local[2] + math.cos(a) * radius,
                )
                add(p, "patrol", bonus=0.0)

        scored = []
        for cand in raw:
            score = self._base_score(
                cand, local, hot_cells, enemies, team_anchor, ally_centroid
            )
            cand["score"] = score
            scored.append(cand)
        scored.sort(key=lambda c: (-c["score"], c["pos"]))

        pool = scored[:12]
        self._apply_cover_scores(scene, pool, enemies, local)

        plan_calls = 0
        fallback_near = []
        deadline = monotonic() + _ROUTE_PROBE_BUDGET_S if isinstance(nav, Navigator) else None
        for cand in pool:
            if deadline is not None and monotonic() >= deadline:
                self._stats["nav_budget_exhausted"] += 1
                return None
            p = cand["pos"]
            if math.dist(p, local) < _MIN_GOAL_DIST or _xz_dist(p, local) < _MIN_GOAL_DIST:
                continue
            if self._is_blacklisted(p) or self._near_death(p, now):
                continue
            q = self._near_point(nav, p)
            if q is None:
                continue
            if math.dist(q, local) < _MIN_GOAL_DIST or _xz_dist(q, local) < _MIN_GOAL_DIST:
                continue
            if self._is_blacklisted(q) or self._near_death(q, now):
                continue
            if cand["hint_pos"] is not None and not (2.4 <= math.dist(q, cand["hint_pos"]) <= 11.0):
                continue
            fallback_near.append((cand, q))
            if plan_calls >= 4:
                continue
            if callable(_get(nav, "plan")):
                plan_calls += 1
                self._stats["nav_plan_calls"] += 1
                route = self._plan_route(nav, local, q, deadline)
                if route is None:
                    if deadline is not None and monotonic() >= deadline:
                        self._stats["nav_budget_exhausted"] += 1
                        return None
                    continue
            used_hint = cand["kind"] == "objective_hint" and hint is not None
            reason = cand["kind"]
            had_enemies = bool(enemies)
            return (
                q, reason, used_hint,
                hint if used_hint else None, had_enemies,
            )

        if fallback_near and plan_calls == 0:
            cand, q = fallback_near[0]
            used_hint = cand["kind"] == "objective_hint" and hint is not None
            return (
                q, cand["kind"], used_hint,
                hint if used_hint else None, bool(enemies),
            )
        return None

    @staticmethod
    def _int_or_none(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            iv = int(value)
        except Exception:
            return None
        return iv if math.isfinite(iv) else None

    @staticmethod
    def _is_finite_point(p):
        return _point(p) is not None

    def _valid_goal_point(self, p, local):
        q = _point(p)
        return (
            q is not None
            and math.dist(q, local) >= _MIN_GOAL_DIST
            and _xz_dist(q, local) >= _MIN_GOAL_DIST
            and not self._is_blacklisted(q)
        )

    def _add_raw(self, raw, seen, p, kind, anchor, hint_pos, bonus, local):
        if p is None:
            return
        if len(p) == 2:
            p = (p[0], local[1], p[1])
        q = _point(p)
        if q is None:
            return
        key = (round(q[0] * 2) / 2, round(q[2] * 2) / 2, kind)
        if key in seen:
            return
        seen.add(key)
        raw.append({
            "pos": q,
            "kind": kind,
            "anchor": anchor,
            "hint_pos": hint_pos,
            "bonus": bonus,
            "jitter": self._rng.uniform(0.0, 0.7),
            "score": 0.0,
        })

    def _gen_hint_candidates(self, hint, local, add):
        dx, dz = local[0] - hint[0], local[2] - hint[2]
        base = _xz_angle(dx, dz) if math.hypot(dx, dz) > 1e-6 else self._rng.uniform(0, math.tau)
        for radius in (4.5, 6.0, 3.5, 7.5):
            for off in (0.0, 0.55, -0.55, 1.1, -1.1, 2.2, -2.2):
                a = base + off
                p = (
                    hint[0] + math.sin(a) * radius,
                    hint[1],
                    hint[2] + math.cos(a) * radius,
                )
                add(p, "objective_hint", anchor=hint, hint_pos=hint, bonus=130.0)

    def _gen_anchor_candidates(self, anchor, local, kind, add, bonus=0.0):
        dx, dz = anchor[0] - local[0], anchor[2] - local[2]
        d = math.hypot(dx, dz)
        base = _xz_angle(dx, dz) if d > 1e-6 else self._rng.uniform(0, math.tau)
        r = min(max(d * 0.82, 20.0), 40.0)
        for off in (0.0, 0.4, -0.4, 0.8, -0.8):
            a = base + off
            p = (local[0] + math.sin(a) * r, local[1], local[2] + math.cos(a) * r)
            add(p, kind, anchor=anchor, bonus=bonus)
        for k in range(4):
            a = math.tau * k / 4.0 + 0.4
            p = (anchor[0] + math.sin(a) * 6.0, anchor[1], anchor[2] + math.cos(a) * 6.0)
            add(p, kind, anchor=anchor, bonus=bonus * 0.9)

    def _gen_hot_candidates(self, hot_cells, local, add):
        for cell in hot_cells[:5]:
            hx, hy, hz = cell["x"], cell["y"], cell["z"]
            dx, dz = hx - local[0], hz - local[2]
            d = math.hypot(dx, dz)
            if d > 95.0:
                continue
            theta = _xz_angle(dx, dz) if d > 1e-6 else self._rng.uniform(0, math.tau)
            r = min(max(d * 0.78, 20.0), 42.0)
            for off in (0.68, -0.68, 1.02, -1.02):
                a = theta + off
                p = (local[0] + math.sin(a) * r, local[1], local[2] + math.cos(a) * r)
                add(p, "flank", anchor=(hx, hy, hz), bonus=5.0)
            if d >= 12.0:
                add((hx, hy, hz), "hot_zone", anchor=(hx, hy, hz), bonus=4.0)
            p = (local[0] + math.sin(theta) * r, local[1], local[2] + math.cos(theta) * r)
            add(p, "hot_direct", anchor=(hx, hy, hz), bonus=0.0)
            ux, uz = (dx / d, dz / d) if d > 1e-6 else (0.0, 1.0)
            px, pz = -uz, ux
            for side in (1.0, -1.0):
                q = (hx + px * 12.0 * side - ux * 8.0, hy, hz + pz * 12.0 * side - uz * 8.0)
                add(q, "flank_cluster", anchor=(hx, hy, hz), bonus=5.5)
                q2 = (hx + px * 6.0 * side - ux * 3.0, hy, hz + pz * 6.0 * side - uz * 3.0)
                add(q2, "flank_cluster", anchor=(hx, hy, hz), bonus=4.0)

    def _objective_points_for(self, mode, local):
        pts = self.objective_points.get(mode)
        if pts is None:
            return []
        out = []
        try:
            items = list(pts)
        except Exception:
            return []
        for item in items:
            if _point(item) is not None:
                out.append(_point(item))
            else:
                xz = _point2(item)
                if xz is not None:
                    out.append((xz[0], local[1], xz[1]))
        return out

    def _collect_actors(self, remotes, infos, use_teams):
        info_by_uid = {}
        for info in infos:
            uid = _get(info, "uid")
            if uid is not None:
                info_by_uid[uid] = info

        enemies = []
        allies = []
        seen_uids = set()
        for track in remotes:
            pos = _point(_get(track, "pos"))
            if pos is None:
                continue
            uid = _get(track, "uid")
            seen_uids.add(uid)
            info = info_by_uid.get(uid)
            team = _get(info, "team", None) or _get(track, "team", "unknown")
            hp = _get(info, "hp", None)
            if hp is not None and self._number(hp, 1.0) <= 0:
                continue
            facing = _get(info, "facing", None) or _get(track, "facing", None)
            facing = _point(facing) if facing is not None else None
            if team == "enemy" or (team != "ally" and not use_teams):
                enemies.append((pos, facing, uid))
            elif team == "ally":
                allies.append(pos)

        for info in infos:
            uid = _get(info, "uid")
            if uid in seen_uids:
                continue
            pos = _point(_get(info, "pos"))
            if pos is None:
                continue
            team = _get(info, "team", "unknown")
            hp = _get(info, "hp", None)
            if hp is not None and self._number(hp, 1.0) <= 0:
                continue
            facing = _get(info, "facing", None)
            facing = _point(facing) if facing is not None else None
            if team == "enemy" or (team != "ally" and not use_teams):
                enemies.append((pos, facing, uid))
            elif team == "ally":
                allies.append(pos)
        return enemies, allies

    def _build_heat_cells(self, effects, hits, enemies):
        cells = {}

        def add_pos(pos, weight):
            p = _point(pos)
            if p is None or weight <= 0:
                return
            key = (math.floor(p[0] / _CELL_SIZE), math.floor(p[2] / _CELL_SIZE))
            cell = cells.setdefault(key, {"sw": 0.0, "sx": 0.0, "sy": 0.0, "sz": 0.0})
            cell["sw"] += weight
            cell["sx"] += p[0] * weight
            cell["sy"] += p[1] * weight
            cell["sz"] += p[2] * weight

        for item in effects:
            pos = item[2] if isinstance(item, (tuple, list)) and len(item) >= 3 else _get(item, "pos")
            add_pos(pos, 1.0)
        for item in hits:
            pos = item[1] if isinstance(item, (tuple, list)) and len(item) >= 2 else _get(item, "pos")
            add_pos(pos, 2.5)
        for pos, _, _ in enemies:
            add_pos(pos, 3.5)

        out = {}
        for key, c in cells.items():
            sw = c["sw"]
            out[key] = {
                "x": c["sx"] / sw,
                "y": c["sy"] / sw,
                "z": c["sz"] / sw,
                "heat": sw,
            }
        return out

    @staticmethod
    def _heat_at(x, z, hot_cells):
        total = 0.0
        two_sigma2 = 2.0 * 22.0 * 22.0
        for cell in hot_cells[:14]:
            d2 = (x - cell["x"]) ** 2 + (z - cell["z"]) ** 2
            total += cell["heat"] * math.exp(-d2 / two_sigma2)
        return total

    def _base_score(self, cand, local, hot_cells, enemies, team_anchor, ally_centroid):
        x, y, z = cand["pos"]
        d_local = math.hypot(x - local[0], z - local[2])
        heat = self._heat_at(x, z, hot_cells)
        score = cand["bonus"] + 22.0 * math.log1p(heat) + cand["jitter"]
        score -= 0.11 * abs(d_local - 30.0)
        if d_local < 14.0:
            score -= (14.0 - d_local) * 1.5
        if d_local > 80.0 and cand["kind"] != "objective_hint":
            score -= (d_local - 80.0) * 1.5

        for recent, _ in self._recent_goals:
            d = math.hypot(x - recent[0], z - recent[2])
            if d < 12.0:
                score -= 11.0 * (1.0 - d / 12.0)
                break

        if hot_cells and cand["kind"] != "objective_hint":
            top = hot_cells[0]
            target_angle = _xz_angle(top["x"] - local[0], top["z"] - local[2])
            cand_angle = _xz_angle(x - local[0], z - local[2])
            diff = _angle_diff(cand_angle, target_angle)
            if cand["kind"] in ("flank", "flank_cluster"):
                if 0.30 <= diff <= 1.30:
                    score += 8.0
            lateral = d_local * math.sin(min(diff, math.pi * 0.5))
            if lateral < 3.0 and d_local > 15.0:
                score -= 5.0
            elif cand["kind"] in ("flank", "flank_cluster", "patrol"):
                score += min(lateral, 18.0) * 0.35

        if enemies:
            nearest = sorted(enemies, key=lambda e: math.hypot(x - e[0][0], z - e[0][2]))[:2]
            for pos, facing, _ in nearest:
                ex, ez = pos[0], pos[2]
                if facing is not None:
                    fx, fz = facing[0], facing[2]
                    fl = math.hypot(fx, fz)
                    if fl > 1e-4:
                        fx, fz = fx / fl, fz / fl
                        vx, vz = x - ex, z - ez
                        t = vx * fx + vz * fz
                        perp = abs(vx * fz - vz * fx)
                        if 0.0 <= t <= 75.0 and perp < 7.0:
                            score -= (7.0 - perp) * 1.8
                ed = math.hypot(x - ex, z - ez)
                if ed < 5.0 and cand["kind"] != "objective_hint":
                    score -= (5.0 - ed) * 3.0

        if team_anchor is not None and ally_centroid is not None and cand["kind"] != "objective_hint":
            d_blend = math.hypot(x - team_anchor[0], z - team_anchor[2])
            score += 24.0 * math.exp(-(d_blend * d_blend) / (2.0 * 24.0 * 24.0))
            d_ally = math.hypot(x - ally_centroid[0], z - ally_centroid[2])
            if d_ally > 55.0:
                score -= (d_ally - 55.0) * 0.8

        for spot, _ in self._death_spots:
            d = math.hypot(x - spot[0], z - spot[2])
            if d < 15.0:
                score -= 34.0 * (1.0 - d / 15.0)
        return score

    def _near_death(self, point, now):
        for spot, at in self._death_spots:
            if now - at <= _DEATH_MEMORY_S and math.dist(point, spot) < 15.0:
                return True
        return False

    def _apply_cover_scores(self, scene, pool, enemies, local):
        visible_fn = _get(scene, "visible")
        if not callable(visible_fn) or not pool:
            return
        budget = 24
        for cand in pool:
            q = cand["pos"]
            q_eye = (q[0], q[1] + 1.6, q[2])
            cover = 0.0
            nearest = sorted(enemies, key=lambda e: math.hypot(q[0] - e[0][0], q[2] - e[0][2]))[:2]
            for idx, (epos, _, _) in enumerate(nearest):
                if budget <= 0:
                    break
                eye = (epos[0], epos[1] + 1.6, epos[2])
                vis = self._safe_visible(visible_fn, eye, q_eye)
                budget -= 1
                if vis is False:
                    cover += 5.5
                elif vis is True and idx == 0 and budget > 0:
                    dx, dz = epos[0] - q[0], epos[2] - q[2]
                    d = math.hypot(dx, dz)
                    if d > 1e-3:
                        px, pz = -dz / d, dx / d
                        alt = (q[0] + px * 2.4, q[1] + 1.6, q[2] + pz * 2.4)
                        vis_alt = self._safe_visible(visible_fn, eye, alt)
                        budget -= 1
                        if vis_alt is False:
                            cover += 3.0
            cand["score"] += cover
        pool.sort(key=lambda c: (-c["score"], c["pos"]))

    @staticmethod
    def _safe_visible(fn, a, b):
        try:
            return bool(fn(a, b))
        except Exception:
            return None

    @staticmethod
    def _near_point(nav, pos):
        fn = _get(nav, "near")
        if not callable(fn):
            return pos
        result = None
        for args, kwargs in (((pos,), {"radius": 3.0}), ((pos,), {})):
            try:
                result = fn(*args, **kwargs)
                break
            except TypeError:
                continue
            except Exception:
                return None
        else:
            return None
        if result is None or result is False:
            return None
        q = _point(result)
        return q if q is not None else pos

    @staticmethod
    def _plan_route(nav, start, goal, deadline=None):
        fn = _get(nav, "plan")
        if not callable(fn):
            return True
        try:
            if deadline is not None:
                return fn(start, goal, (), exposure_weight=0.0, fast=True, deadline=deadline)
            return fn(start, goal, (), exposure_weight=0.0, fast=True)
        except TypeError:
            if deadline is not None:
                return None
            try:
                return fn(start, goal)
            except Exception:
                return None
        except Exception:
            return None
