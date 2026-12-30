"""Transport-independent live loop: decoder -> WorldFeed -> Runtime -> Plan.

The browser/Playwright layer only delivers timestamps, decoded WebSocket
packets and vision/HUD facts.  Fire and autonomous navigation are disabled by
default.  The policy gates every fire decision on fresh observations and a
calibrated weapon.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
import json
import math
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from .ballistics import Body, Weapon
from .geometry import Scene, point
from .jump_route import JumpControl
from .ladder_route import LadderControl
from .model import BODY_HEIGHT, MOVE_RADIUS, Camera, Mark, add, forward, wrap
from .navigation import Agent, Controller, Navigator
from .policy import SNIPER_WEAPONS
from .reload_control import ReloadControl, RoundClock, screened
from .weapon_control import OPENING_RIFLES, SlotController, SniperOpening
from .runtime import LOCAL_UID, Perception, Plan, Runtime, WorldFeed, _hp_units
from .telemetry import Decoder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAPS = ROOT / "exp" / "world3d" / "maps"

# Public-wiki facts (verified v539): AR Rifle has 30 rounds, 8.108 rounds/s
# (interval ~0.1233 s), 1.61 s reload and 60/120 body/head damage. Recordings
# confirm the HUD shows 0 during an AR reload (~1.5-1.7 s) and respawn restock
# (~0.4-0.7 s, with a purple protected health bar); the wiki gives spawn
# protection ~10 s. Bullets have finite speed and a ~1219.2 m generic range,
# but speed/gravity and enemy protected state are not measured here;
# ``calibrated=False`` keeps the profile out of aim/fire decisions.
AR_RIFLE = Weapon("ar_rifle", 600.0, 4.0, 1219.2, 0.12333498150110245,
                  calibrated=False, radius=0.12)
def _bullet_speed_summary(bullets):
    from statistics import median
    out = {}
    last_seen = {}
    inst_speeds = {}
    for b in bullets[-256:]:
        t = getattr(b, "type", None)
        s = getattr(b, "speed", None)
        inst = getattr(b, "instance", None)
        pos = getattr(b, "pos", None)
        at = getattr(b, "at", None)
        if s is not None:
            out.setdefault(str(t), []).append(float(s))
        if inst is not None and pos is not None and at is not None:
            prev = last_seen.get(inst)
            if prev is not None and 0.015 <= at - prev[0] <= 1.5:
                d = math.sqrt(sum((a - c) ** 2 for a, c in zip(pos, prev[1])))
                sp = d / (at - prev[0])
                if sp < 50000:
                    inst_speeds.setdefault(str(t), []).append(sp)
            last_seen[inst] = (at, pos)
    summary = {k: {"n": len(v), "field_med": round(median(v), 1)}
               for k, v in sorted(out.items())}
    for k, v in sorted(inst_speeds.items()):
        summary.setdefault(k, {})["inst_n"] = len(v)
        summary[k]["inst_speed_med"] = round(median(v), 1)
        summary[k]["inst_speed_p90"] = round(sorted(v)[int(len(v) * 0.9)], 1)
    return summary


UNKNOWN_WEAPON = Weapon("unknown", 600.0, 4.0, 1219.2, 0.2,
                        calibrated=False, radius=0.12)
WEAPONS = {"ar_rifle": AR_RIFLE}
_FALLBACK_WEAPON_NAMES = {0: "ar_rifle", 1: "ak_rifle"}
_CALIBRATABLE_WEAPONS = {"ar_rifle"}
_REFLEX_OPTIC_WEAPONS = {
    "ar_rifle", "ak_rifle", "scar", "sub_machine_gun", "g3a3", "fr36", "mutant",
}
_DAMAGE_WINDOW = .7
_RECENT_RELOAD_S = .25

# Safe look-around used only by an explicit --scan in non-navigation modes.
# Each 30-degree waypoint is held for at least 1.2 s so the slower full-frame
# vision worker gets several stationary captures before the next turn.
SCAN_STEP_DEG = 30.0
SCAN_HOLD_S = 1.2
SCAN_TOL_DEG = 1.5
SCAN_MAX_PX = 90
# The standard controller and the faster local steering loop have different
# stopping distances. The runner must filter goals with the active radius.
LIVE_CONTROLLER_TOLERANCE = 0.55
LOCAL_ROUTE_RADIUS = 1.6


@dataclass(frozen=True)
class LiveConfig:
    """Camera, mouse and policy parameters for a live connection.

    ``eye`` is an offset above the feet.  The public client metadata stores
    ``webguy.kPersonViewHeight = 2.3780488968`` m and reprojection of saved
    map landmarks agrees within ~0.2 px with ``focal = 360/tan(30deg)`` for
    the 1276x720 canvas (60 deg vertical FOV).  The AR reflex/ADS view halves
    the vertical FOV (30 deg, magnification 2.1547x), giving ``focal_ads``.
    Mouse gain remains a bounded closed-loop estimate.
    """

    focal: float = 623.5383
    eye: tuple[float, float, float] = (0.0, 2.378048897, 0.0)
    cx: float = 638.0
    cy: float = 360.0
    focal_ads: float = 1343.5383
    # Live settled synthetic calibration on GPU-rendered Chromium (2026-12-27):
    # ~0.041-0.047 deg/px yaw and pitch for the guest AR hip view.  The older
    # 0.1053 deg/px figure came from a software-rendered run and depends on
    # frame timing; live guidance is closed-loop with bounded per-tick turns.
    gain: tuple[float, float] = (0.043, 0.043)
    kick: tuple[float, float] = (0.0, 0.0)
    turn_gain: float = 0.5
    max_turn_deg: float = 7.5
    turn_deadband_deg: float = 1.5
    latency: float = 0.12
    weapon: Weapon = AR_RIFLE
    assume_unprotected: bool = False
    auto_chase: bool = True
    chase_hysteresis: float = 2.5
    track_window: float = 0.20
    # Full-frame marks are timestamped when captured; detection adds
    # ~0.1-0.3 s of latency, so the live window must cover capture -> tick.
    mark_window: float = 0.60
    camera_window: float = 0.20
    policy_options: dict | None = None
    spare_weapon: Weapon | None = None
    enable_calibrated_weapon: bool = False
    nominal_reload_s: float = 1.61
    route_only: bool = False
    arrival_radius: float = LOCAL_ROUTE_RADIUS
    tactical_reload: bool = False
    route_jumps: str = "single"
    manual_assist: bool = False
    speed_autoplay: bool = False

    def __post_init__(self):
        if not isfinite(self.arrival_radius) or self.arrival_radius <= 0:
            raise ValueError("Invalid arrival radius")
        if not isfinite(self.focal) or self.focal <= 0:
            raise ValueError("Invalid focal length")
        if not isfinite(self.focal_ads) or self.focal_ads <= 0:
            raise ValueError("Invalid ADS focal length")
        point(self.eye)
        if len(self.gain) != 2 or min(self.gain) <= 0:
            raise ValueError("Invalid live mouse gain")
        if not all(isfinite(v) for v in (self.cx, self.cy, *self.gain, *self.kick,
                                         self.latency, self.chase_hysteresis)):
            raise ValueError("Invalid live calibration")
        if not (isfinite(self.turn_gain) and 0 < self.turn_gain <= 1
                and isfinite(self.max_turn_deg)
                and 0 < self.max_turn_deg <= 30
                and isfinite(self.turn_deadband_deg)
                and 0 <= self.turn_deadband_deg < self.max_turn_deg):
            raise ValueError("Invalid live turn control")
        if not (0 <= self.latency <= 0.5 and self.chase_hysteresis >= 0):
            raise ValueError("Invalid live timing")
        if not isinstance(self.weapon, Weapon):
            raise ValueError("Expected a weapon profile")
        if self.spare_weapon is not None and not isinstance(self.spare_weapon, Weapon):
            raise ValueError("Expected a spare weapon profile")
        if self.policy_options is not None and not isinstance(self.policy_options, dict):
            raise ValueError("Expected policy options as a dict")
        if type(self.enable_calibrated_weapon) is not bool:
            raise ValueError("Invalid weapon calibration flag")
        if type(self.tactical_reload) is not bool:
            raise ValueError("Invalid tactical reload flag")
        if type(self.manual_assist) is not bool:
            raise ValueError("Invalid manual assist flag")
        if type(self.speed_autoplay) is not bool:
            raise ValueError("Invalid SPEED autoplay flag")
        if self.route_jumps not in ("off", "single", "auto"):
            raise ValueError("Invalid route jump mode")
        if not isfinite(self.nominal_reload_s) or self.nominal_reload_s <= 0:
            raise ValueError("Invalid reload duration")


def area_levels():
    """Map protocol area IDs to compiled level names.

    ``areas.json`` comes from the public client area table corroborated by
    local minimap matching and captures.  Areas without compiled geometry map
    to ``None`` (e.g. 12, 16 and Dead End City 17=``cube002a_125``); they must
    never fall back to another map.  If the table is unavailable, fall back to
    unambiguous local image matches.
    """
    path = HERE / "areas.json"
    try:
        table = json.loads(path.read_text())["areas"]
    except (OSError, ValueError, KeyError, TypeError):
        table = None
    if isinstance(table, dict):
        result = {}
        for key, level in table.items():
            try:
                area = int(key)
            except (TypeError, ValueError):
                continue
            result[area] = level if isinstance(level, str) and level else None
        return result
    path = HERE / "matches.json"
    try:
        rows = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    best = {}
    for row in rows:
        area, level = row.get("candidate_id"), row.get("level")
        if (type(area) is not int or not isinstance(level, str)
                or not isinstance(row.get("match"), str)
                or row.get("inliers", 0) < 50):
            continue
        if area not in best or row["inliers"] > best[area][0]:
            best[area] = (row["inliers"], level)
    return {area: level for area, (_, level) in best.items()}


def find_level_file(level, maps=MAPS):
    """Return the newest compiled NPZ for a level prefix, if present."""
    maps = Path(maps)
    if not maps.is_dir():
        return None
    candidates = sorted(maps.glob(f"{level}_*.npz"))
    return candidates[-1] if candidates else None


def load_scene(area, maps=MAPS):
    """Load ``(Scene, ladder_zones, level_file)`` for a protocol area ID."""
    level = area_levels().get(area)
    if not level:
        return None
    path = find_level_file(level, maps)
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as data:
        triangles = data["triangles"]
        ladders = data["ladders"] if "ladders" in data else np.empty((0, 2, 3))
    scene = Scene(triangles)
    return scene, ladders, path


class LiveAgent:
    """One connection-local agent driven by explicit observations.

    ``ingest`` is called by the transport for every binary game WebSocket
    frame with a monotonic time in seconds.  ``tick`` is called with the same
    clock after a frame/vision pass.  Both are deterministic for a fixed
    sequence of inputs.
    """

    def __init__(self, *, scene=None, ladders=None, maps=MAPS,
                 fire=False, auto_navigate=False, objective=None,
                 config=LiveConfig(), navigator=None, feed=None, runtime=None,
                 scan=False):
        if type(fire) is not bool or type(auto_navigate) is not bool:
            raise ValueError("Flags must be booleans")
        if type(scan) is not bool:
            raise ValueError("Scan flag must be boolean")
        if not isinstance(config, LiveConfig):
            raise ValueError("Expected LiveConfig")
        self.config = config
        self.policy_options = dict(config.policy_options or {})
        if config.manual_assist:
            if auto_navigate or scan or config.route_only or config.tactical_reload:
                raise ValueError("Manual assist requires player-controlled movement and reload")
            self.policy_options.update(combat_strafe=False, pre_aim_juke=False, retreat_hp=0,
                                       knife_enabled=False, knife_slot=None, sniper_slot=None,
                                       manual_assist=True, allow_track_preaim=False)
        self.los_stats = {"captures": 0, "frames_with_los_target": 0, "los_targets": 0}
        self._chase_blacklist = {}
        self.fire_trace = deque(maxlen=3000)
        self.route_trace = deque(maxlen=1024)
        self.late_topups_skipped = deque(maxlen=32)
        self.dead_diag = Counter()
        self.dead_samples = deque(maxlen=48)
        self._hud_alive_since = None
        self.steer_fallback_enabled = False
        self.gain_adapt_enabled = False
        self._gain_est = list(self.config.gain)
        self._gain_est_scoped = [v / 2 for v in self.config.gain]
        self._gain_n_scoped = [0, 0]
        self._gain_n = [0, 0]
        self._last_ot = None
        self._last_orient = None
        self._mouse_cmds = deque(maxlen=256)
        self.net_kills = 0
        self.kill_log = deque(maxlen=64)
        self._chase_nr_count = 0
        self._chase_enemy_uid = None
        self._chase_enemy_anchor = None
        self._chase_goal_at = None
        self._direct_route = None
        self._direct_route_goal = None
        self._direct_route_at = -100.0
        self._direct_last_plan_try = -100.0
        self._direct_wp_index = 0
        self._enemy_pos_mem = {}
        self._blocked_pursuits = {}
        self._pursuit_uid = None
        self._pos_hist = deque(maxlen=80)
        self.nav_debug = Counter()
        self._floor_goal = None
        self._floor_retry = self._floor_until = self._wall_until = -100.
        self._edge_rejections = 0
        self._ramp = None
        self._ramp_retry = -100.
        self._ramp_attempt = 0
        self.jumps = JumpControl(self.nav_debug)
        self.jump_check = None
        self.ladders = LadderControl(self.nav_debug)
        self.check_ladder = False
        self._escape_until = 0.0
        self._escape_target = None
        self._stall_pos = None
        self._stall_until = 0.
        self._cover_goal = None
        self._cover_goal_at = -10.0
        self._cover_route_goal = None
        self._nav_path = None
        self._nav_path_goal = None
        self._nav_path_idx = 0
        self._nav_path_at = -100.0
        self._nav_last_build = -100.0
        self._nav_retry_at = -100.
        self.tactical_objective_fn = None
        self.maps = Path(maps)
        self._fixed_scene = scene
        self._fixed_ladders = () if ladders is None else ladders
        self._fixed_scene_known = scene is not None
        self._fixed_navigator = navigator
        self.fire = fire
        self.auto_navigate = auto_navigate
        self.scan = scan
        self._scan_base = None
        self._scan_index = 0
        self._scan_hold_until = 0.0
        self.feed = feed if feed is not None else WorldFeed(
            window=0.5, actor_window=1.0)
        self._tick_generation = None
        self._reset_life_estimates()
        self.set_objective(objective)
        self._connection = None
        self._decoder = None
        self._decoder_generation = None
        self._ms = None
        self._scene_area = None
        self.scene = None
        self.scene_known = False
        self.level = None
        self.runtime = runtime
        self.nav = navigator
        self._chase_goal = None
        self._last_plan = None
        self._last_local = None
        self._last_perception = None
        self._vision = None
        self._started = None
        self._runtime_external = runtime is not None
        self.packets = Counter()
        self.actions = Counter()
        self.reasons = Counter()
        self.ingest_errors = 0
        self.tick_errors = 0
        self.ticks = 0
        self._seen_map_keys = set()
        self._area_resets = 0
        self._scene_cache_key = None
        self._scene_cache = None
        self._scene_setup_ms = deque(maxlen=32)
        self._stage_max = {}
        self._slow_ticks = deque(maxlen=120)
        if self._fixed_scene is not None and runtime is None:
            self._build_runtime(self._fixed_scene, self._fixed_scene_known,
                                ladders=self._fixed_ladders)

    def set_objective(self, objective):
        """Set an explicit world goal (feet position) or return to chase mode."""
        objective = None if objective is None else point(objective)
        if objective != getattr(self, "_explicit_objective", None):
            self._clear_local_route()
        self._explicit_objective = objective
        self._arrived = False
        self._objective_set_generation = self.feed.generation
        if self._explicit_objective is None or self.feed.connection is None:
            self._objective_generation = None
        else:
            self._objective_generation = self.feed.generation

    def _clear_local_route(self):
        self.jumps.cancel()
        self.ladders.cancel()
        self._floor_goal = None
        self._floor_until = self._wall_until = -100.
        self._ramp = None
        self._edge_rejections = 0
        self._cover_route_goal = None
        self._nav_retry_at = -100.
        self._last_fail_goal = None
        self._goal_fail_streak = 0
        self._nav_path = None
        self._nav_path_goal = None
        self._nav_path_idx = 0
        self._nav_last_build = -100.0
        self._escape_until = 0.0
        self._escape_target = None
        self._stall_pos = None
        self._stall_until = 0.
        self._pos_hist.clear()

    def _reconcile_objective_generation(self):
        if self._explicit_objective is None:
            return
        if self._objective_generation is None:
            self._objective_generation = self.feed.first_observed_generation_after(
                self._objective_set_generation)
        if (self._objective_generation is not None
                and self._objective_generation != self.feed.generation):
            self.set_objective(None)

    # -- feed/decoder -----------------------------------------------------
    def open_connection(self, now=0.0):
        """Start a new game WebSocket connection (resets all tracks)."""
        self._connection = (self._connection or 0) + 1
        self._decoder = Decoder()
        self._ms = None
        self._scene_area = None
        self._seen_map_keys = set()
        self._chase_goal = None
        self._scan_base = None
        self.feed.reset(new_connection=True)
        self.jumps = JumpControl(self.nav_debug)
        self._reset_life_estimates()
        self._decoder_generation = self.feed.generation
        return self._connection

    def _build_runtime(self, scene, known, area=None, ladders=(),
                       navigation=None):
        nav = navigation
        if nav is not None:
            pass
        elif self._fixed_navigator is not None and self._fixed_scene is not None:
            nav = self._fixed_navigator
        elif self.auto_navigate and known:
            # Bound live A* expansions so an unreachable/far live goal can
            # never hold the bridge lock for seconds on a large map.
            nav = Navigator(scene, agent=Agent(height=2.5, eye_height=2.378048897, radius=.3),
                            ladder_zones=ladders, max_nodes=4000)
        self.scene, self.scene_known = scene, bool(known)
        self.ladders = LadderControl(self.nav_debug, ladders)
        self.nav = nav
        self._scene_area = area
        self.runtime = Runtime(
            self.feed, scene=scene, navigator=nav,
            objective=self._explicit_objective,
            auto_navigate=self.auto_navigate and self.scene_known,
            fire=self.fire and self.scene_known,
            retreat_hp=self.policy_options.get("retreat_hp", 90),
            track_window=self.config.track_window,
            mark_window=self.config.mark_window,
            camera_window=self.config.camera_window,
            exposure_weight=0.0,
            fast_navigation=True,
            strafe_walk=True,
            smooth_paths=True,
            policy_options=self.policy_options,
            controller=Controller(tolerance=1.6,
                                  pass_radius=2.0, strafe_walk=True),
        )
        self._chase_goal = None

    def _ensure_scene(self):
        info = self.feed.map_info
        if info is None:
            return
        area = info.area
        if self._scene_area == area and self.runtime is not None:
            return
        if self._fixed_scene is not None:
            self._build_runtime(self._fixed_scene, self._fixed_scene_known, area,
                                ladders=self._fixed_ladders)
            return
        if self._scene_cache_key == area and self._scene_cache is not None:
            # Reuse the immutable scene and navigation graph across stream
            # reconnects; a fresh Runtime still resets all route state.
            scene, ladders, path, nav = self._scene_cache
            self.level = path.name
            self._build_runtime(scene, True, area, ladders=ladders, navigation=nav)
            return
        loaded = load_scene(area, self.maps)
        if loaded is None:
            # Unknown/uncompiled map: safe observation shell only.  No
            # navigation or fire is permitted without geometry.
            empty = Scene(np.empty((0, 3, 3)))
            self.level = None
            self._build_runtime(empty, False, area)
            return
        scene, ladders, path = loaded
        self.level = path.name
        self._build_runtime(scene, True, area, ladders=ladders)
        self._scene_cache_key = area
        self._scene_cache = (scene, ladders, path, self.nav)

    def ingest(self, direction, payload, now):
        """Feed one decoded WebSocket frame; never raises on malformed data."""
        if direction not in ("in", "out"):
            raise ValueError("Unknown direction")
        if not isfinite(now) or now < 0:
            raise ValueError("Invalid clock")
        if self._connection is None:
            self.open_connection(now)
        ms = round(float(now) * 1000.0, 3)
        if self._ms is not None and ms < self._ms:
            ms = self._ms
        feed_ms = self.feed.observation_ms
        if (self.feed.connection in (None, self._connection)
                and feed_ms is not None and ms < feed_ms):
            ms = feed_ms
        self._decoder.reconcile_world(
            self._decoder_generation != self.feed.generation, self.feed.local_dead)
        self._decoder_generation = self.feed.generation
        try:
            positions, fields = self._decoder.decode(direction, payload)
        except (ValueError, TypeError, IndexError, OverflowError):
            self.ingest_errors += 1
            return False
        if not positions and not fields:
            return False
        row = dict(ms=ms, connection=self._connection, direction=direction)
        if positions:
            row["positions"] = positions
        row.update(fields)
        try:
            self.feed.observe(row)
        except (ValueError, TypeError):
            self.ingest_errors += 1
            return False
        victims = {r[0] for r in fields.get("deaths", ())}
        # Do not keep chasing or extrapolating a slot's previous life when
        # the same message already includes a new position or positive HP.
        victims.update(r[0] for r in fields.get("kill_events", ()))
        victims.update(fields.get("revived", ()))
        victims.update(r[0] for r in fields.get("players", ()) if r[2] <= 0)
        for uid in victims:
            if uid != self.feed.local_uid:
                self._forget_enemy(uid)
                if self.runtime is not None:
                    self.runtime.policy.forget_target(uid)
        for ev in fields.get("kill_events") or ():
            if isinstance(ev, (list, tuple)) and len(ev) == 3:
                victim, killer, cause = ev
                mine = (killer is not None and killer == self.feed.local_uid
                        and victim != killer)
                if mine:
                    self.net_kills += 1
                self.kill_log.append({
                    "at": round(ms / 1000.0, 3), "victim": victim,
                    "killer": killer, "mine": mine,
                })
        self._decoder_generation = self.feed.generation
        self._reconcile_objective_generation()
        self._ms = ms
        self._started = ms if self._started is None else self._started
        self.packets[direction] += 1
        for key in fields:
            self.packets["field_" + key] += 1
        if not self._runtime_external:
            area = self.feed.map_info.area if self.feed.map_info is not None else None
            if area is not None and (self.runtime is None or self._scene_area != area):
                previous = self._scene_area
                started = perf_counter()
                self._ensure_scene()
                self._scene_setup_ms.append({"area": area, "ms": round(
                    (perf_counter() - started) * 1000.0, 2)})
                if previous is not None and self._scene_area != previous:
                    self._area_resets += 1
        return True

    # -- perception/tick --------------------------------------------------
    def _camera_from_view(self, view, at, sight):
        # 0x81 pitch is positive down. Camera pitch is positive up.
        focal = self.config.focal_ads if sight == "reflex" else self.config.focal
        zoom_byte = getattr(view, "zoom", 0)
        if zoom_byte and zoom_byte > 20:
            z = max(1.0, zoom_byte / 20.0)
            focal = 360.0 / math.tan(math.radians(30.0 / z))
        return Camera(
            add(view.pos, self.config.eye), view.yaw, -view.pitch, at, focal,
            self.config.cx, self.config.cy,
        )

    def _camera(self, now, sight="hip"):
        view = self.feed.view(now)
        if view is None:
            return None, None
        orientation_at = view.orientation_time
        if not 0 <= now - orientation_at <= self.config.camera_window:
            return None, None
        # Keep the actual orientation age for the policy freshness check.
        return self._camera_from_view(view, orientation_at, sight), view

    def _pending_turn(self, now, camera_at, gain):
        # A newer orientation can still predate several queued mouse moves.
        # Estimate their unobserved fraction on the camera clock. Decay the
        # estimate within 150 ms of the sample even if the angle is static.
        x = y = 0.
        for at, dx, dy in self._mouse_cmds:
            if not 0 <= now - at <= .4:
                continue
            weight = max(0., min(1., (at + .15 - camera_at) / .11))
            x += weight * dx
            y -= weight * dy
        return x * gain[0], y * gain[1]

    def _route_heading(self, now, camera):
        """Estimate the bearing after the outstanding mouse events have arrived."""
        gain = self._current_gain(self.feed.view(now))
        previous = self._route_yaw_state
        if previous is None or not 0 < now - previous[0] <= .20:
            pending = self._pending_turn(now, camera.at, gain)[0]
        else:
            at, yaw, outstanding = previous
            # Subtract measured yaw, including wraparound, instead of assuming
            # that each camera report has consumed exactly one command.
            sent = sum(dx for t, dx, _ in self._mouse_cmds if at <= t < now)
            pending = outstanding + sent * gain[0] - wrap(camera.yaw - yaw)
        # A dropped/cancelled browser event must not permanently bias the
        # estimate. Use only the feasible interval of recent signed inputs.
        recent = [dx * gain[0] for t, dx, _ in self._mouse_cmds if 0 <= now-t <= .26]
        pending = max(sum(min(x, 0.) for x in recent),
                      min(sum(max(x, 0.) for x in recent), pending))
        self._route_yaw_state = now, camera.yaw, pending
        return wrap(camera.yaw + pending), gain[0]

    def _route_turn(self, error, gain, *, precise=False):
        """Accelerate broad turns, braking as the waypoint approaches center."""
        deadband = min(self.config.turn_deadband_deg, .08) if precise else self.config.turn_deadband_deg
        if abs(error) <= deadband:
            return 0
        damping = self.config.turn_gain if precise else min(self.config.turn_gain, .35 + abs(error) * .007)
        limit = min(600, int(self.config.max_turn_deg / gain))
        return max(-limit, min(limit, round(error * damping / gain)))

    def _orbit_brake(self, now, yaw, distance, dx):
        """Stop circling a local waypoint without delaying a normal U-turn."""
        history = self._steer_history
        if history and not 0 < now - history[-1][0] <= .20:
            history.clear()
            self._strafe_until = -1.
        while history and now-history[0][0] > 1.8:
            history.popleft()
        # Unwrap successive camera samples. Summing mouse requests instead
        # would mistake a lost pointer lock for an actual turn.
        bearing = yaw if not history else history[-1][1] + wrap(yaw - history[-1][1])
        history.append((now, bearing))
        if now < self._strafe_until:
            return True
        swept = bearing - history[0][1]
        if distance < 7. and abs(swept) > 205. and swept * dx > 0:
            self.nav_debug["orbit_brake"] += 1
            self._strafe_until = now + .55
            history.clear()
            return True
        return False

    def _current_gain(self, view):
        zb = (getattr(view, "zoom", 0) or 0) if view is not None else 0
        scoped = zb > 20
        if self.gain_adapt_enabled:
            est = self._gain_est_scoped if scoped else self._gain_est
            cnt = self._gain_n_scoped if scoped else self._gain_n
            if cnt[0] >= 2 and cnt[1] >= 2 and zb in (0, 20, 40):
                base = tuple(v / 2 if scoped else v for v in self.config.gain)
                return tuple(max(.75 * b, min(1.25 * b, e)) for b, e in zip(base, est))
        scale = min(1.0, 20.0 / zb) if scoped else 1.0
        if self.gain_adapt_enabled and zb == 160 and self.slot_control.weapon == 6:
            # At 8x, measured yaw was ~0.009 deg/count. Pitch did not show
            # the same improvement on held-out recordings.
            return (self.config.gain[0] * .20, self.config.gain[1] * scale)
        return (self.config.gain[0] * scale, self.config.gain[1] * scale)

    def _update_gain_estimate(self, view):
        if view is None or view.orientation_time is None:
            return
        ot = view.orientation_time
        if self._last_ot is not None and ot > self._last_ot + 0.005:
            cmds = [(t, dx, dy) for (t, dx, dy) in self._mouse_cmds if self._last_ot < t <= ot]
            sdx = sum(x[1] for x in cmds)
            sdy = sum(x[2] for x in cmds)
            pyaw, ppitch = self._last_orient
            scoped = (getattr(view, "zoom", 0) or 0) > 20
            est = self._gain_est_scoped if scoped else self._gain_est
            cnt = self._gain_n_scoped if scoped else self._gain_n
            lo_g = 0.0015 if scoped else 0.012
            if abs(sdx) >= 15:
                dyaw = wrap(view.yaw - pyaw)
                gx = dyaw / sdx
                if lo_g <= gx <= 0.15:
                    est[0] = 0.8 * est[0] + 0.2 * gx
                    cnt[0] += 1
            if abs(sdy) >= 15:
                dcp = (-view.pitch) - ppitch
                gy = -dcp / sdy
                if lo_g <= gy <= 0.15:
                    est[1] = 0.8 * est[1] + 0.2 * gy
                    cnt[1] += 1
        if self._last_ot is None or ot > self._last_ot:
            self._last_ot = ot
            self._last_orient = (view.yaw, -view.pitch)

    def _effective_sight(self, at, sight, weapon_name=None):
        if sight != "hip":
            return sight
        flags = self.feed.local_flags(at)
        if (flags and flags.get("iron_sight")
                and (weapon_name is None or weapon_name in _REFLEX_OPTIC_WEAPONS)):
            return "reflex"
        return sight

    def camera_for_time(self, at: float, sight: str = "hip") -> Camera | None:
        """Return a capture-time camera using nearby orientation samples."""
        sight = self._effective_sight(at, sight, (self._vision or {}).get("weapon"))
        view = self.feed.view_at(at)
        return None if view is None else self._camera_from_view(view, view.at, sight)

    def _weapon(self, name=None, *, code=None):
        if name is None and code is None:
            name = self.config.weapon.name
        if name == "sniper":
            name = "sniper_rifle"
        profiles = {}
        weapon_name_from_code = None
        if (code is not None or name != self.config.weapon.name
                or name in (None, "unknown", "")):
            try:
                from .weapon_profiles import WEAPON_PROFILES, weapon_name_from_code
            except ImportError:
                weapon_name_from_code = _FALLBACK_WEAPON_NAMES.get
            else:
                profiles = WEAPON_PROFILES
        code_name = None
        if code is not None and weapon_name_from_code is not None:
            cand = weapon_name_from_code(code)
            if cand == "knife" or cand in profiles or cand in WEAPONS:
                code_name = cand
        if code_name is not None:
            name = code_name
        elif code is not None:
            return UNKNOWN_WEAPON
        if name == "knife":
            return Weapon("knife", speed=800.0, gravity=0.0, reach=5.0,
                          interval=0.45, calibrated=True, radius=0.5)
        if name in (None, "unknown", ""):
            return UNKNOWN_WEAPON
        weapon = (self.config.weapon if name == self.config.weapon.name
                  else profiles.get(name, WEAPONS.get(name)))
        if weapon is None:
            return UNKNOWN_WEAPON
        if (self.config.enable_calibrated_weapon and not weapon.calibrated
                and (name in _CALIBRATABLE_WEAPONS or weapon is self.config.weapon)):
            profile = profiles.get(name)
            if profile is not None and profile.speed >= 4000.0:
                weapon = profile
            return replace(weapon, calibrated=True)
        return weapon

    def _near_miss(self, now, pos):
        if pos is None:
            return False
        try:
            for _, code, _, point_xyz in self.feed.effects_timed(now, window=0.3):
                if code == 11 and (point_xyz[0] - pos[0]) ** 2 + (point_xyz[2] - pos[2]) ** 2 < 3.5 ** 2:
                    return True
        except Exception:
            pass
        return False

    def _reset_ammo_estimate(self):
        self._ammo_weapon = None
        self._ammo_est = None
        self._ammo_est_at = None
        self._hud_ammo_at = None
        self._refill_grace_until = float("-inf")
        self._last_fire_until = None
        self._burst_shots = 0
        self._reload_started_at = None
        self._reload_finished_at = None

    def _reset_life_estimates(self):
        self._reset_ammo_estimate()
        self._spawn_refill_until = float("-inf")
        self.round_clock = RoundClock()
        self.jumps.cancel()
        self.ladders.cancel()
        self.slot_control = SlotController()
        self.sniper = SniperOpening()
        self.reload_control = ReloadControl()
        self._last_known_weapon_code = None
        self._last_srv_at = float("-inf")
        self._last_srv_ammo = None
        self._last_srv_rel = None
        self._hp_samples = deque(maxlen=128)
        self._damage_at = None
        self._mouse_cmds.clear()
        self._route_yaw_state = None
        self._steer_history = deque(maxlen=64)
        self._strafe_until = -1.
        self._last_ot = self._last_orient = None

    def _weapon_state(self, now, status, state, name, ammo, reloading):
        code = status.weapon if status is not None else (state or {}).get("weapon")
        if code is not None:
            self._last_known_weapon_code = code
            self._last_known_weapon_code_at = getattr(status, "at", (state or {}).get("at", now))
        elif self._last_known_weapon_code is not None and now - self._last_known_weapon_code_at <= .8:
            code = self._last_known_weapon_code
        weapon = self._weapon(name, code=code)
        changed = weapon.name != self._ammo_weapon
        if changed:
            self._reset_ammo_estimate()
            self._ammo_weapon = weapon.name
            self.reload_control = ReloadControl()
        self.slot_control.observe(state)
        if state and state["weapon"] == code:
            count, busy = state["ammo"], state["reloading"]
            fresh = state["at"] > self._last_srv_at
            if self.slot_control.slots:
                # The live slot packet supersedes cached HUD values. Never
                # re-apply the same sample over an intervening burst estimate.
                ammo, reloading = None, None
                if fresh:
                    ammo, reloading = count, busy
                    if code == 0 and not count and now < self._spawn_refill_until:
                        reloading = True
                    if count or code != 0:
                        self._spawn_refill_until = float("-inf")
                    if busy:
                        self._refill_grace_until = state["at"] + .4
                    if code != 13 and count == 0 and (now < self._refill_grace_until or
                                       now - self.slot_control.changed_at < .7):
                        reloading = True
                    elif count > 0 and not busy:
                        self._refill_grace_until = float("-inf")
                else:
                    reloading = self._reload_started_at is not None
            else:
                # Older recordings may repeat the same placeholder state.
                if ammo is None and (changed or count != self._last_srv_ammo):
                    ammo = count
                if reloading is None and (changed or busy != self._last_srv_rel):
                    reloading = busy
            if fresh:
                self._last_srv_at = state["at"]
                self._last_srv_ammo, self._last_srv_rel = count, busy
        elif self.slot_control.slots:
            ammo = reloading = None
        ammo, reloading = self._predict_ammo(now, weapon, ammo, reloading)
        return code, weapon, ammo, reloading

    def _predict_ammo(self, now, weapon, ammo, reloading):
        if ammo is not None:
            self._ammo_est = ammo
            self._ammo_est_at = self._hud_ammo_at = now
        if reloading is True:
            if self._reload_started_at is None:
                self._reload_started_at = now
        elif self._reload_started_at is not None:
            if (reloading is False or (ammo is not None and ammo > 0
                    and now - self._reload_started_at >= self.config.nominal_reload_s)):
                self._reload_started_at = None
                self._reload_finished_at = now
            else:
                # The timer alone cannot confirm that a reload completed.
                reloading = True

        if ammo is None and self._ammo_est_at is not None and 0 <= now - self._ammo_est_at < 2.0:
            ammo = self._ammo_est
        if (reloading is None and ammo is not None and ammo > 0
                and self._hud_ammo_at is not None and 0 <= now - self._hud_ammo_at < 1.5
                and (self._reload_finished_at is None
                     or now - self._reload_finished_at >= _RECENT_RELOAD_S)):
            reloading = False
        return ammo, reloading

    def _record_burst(self, now, weapon, press_ms):
        duration = press_ms / 1000
        capacity = getattr(weapon, "magazine_capacity", None) or 30
        self._burst_shots = max(1, round(min(capacity, duration / weapon.interval)))
        self._last_fire_until = max(self._last_fire_until or now, now + duration)
        if self._ammo_est_at is not None and 0 <= now - self._ammo_est_at < 2.0:
            self._ammo_est = max(0, self._ammo_est - self._burst_shots)
            self._ammo_est_at = now

    def _incoming_damage(self, now, hp, status):
        samples = self._hp_samples
        while samples and now - samples[0][0] > _DAMAGE_WINDOW:
            samples.popleft()
        if hp is not None:
            direction = status.hit_direction if status is not None else None
            if samples and hp < samples[-1][1]:
                old_direction = samples[-1][2]
                changed_hit = (direction is not None and old_direction is not None
                               and direction != old_direction)
                if changed_hit or any(old_hp - hp >= 15 for _, old_hp, _ in samples):
                    self._damage_at = now
            samples.append((now, hp, direction))
        return self._damage_at is not None and 0 <= now - self._damage_at <= _DAMAGE_WINDOW

    def _projectiles(self, now):
        bodies = []
        for event in self.feed.bullets(now):
            # The decoder currently omits owner aliases. Only explicit
            # ownership and non-placeholder speed can describe a trajectory.
            if event.owner is None or event.speed <= 50:
                continue
            pitch, yaw, _ = event.rotation
            velocity = tuple(event.speed * v for v in forward(yaw, -pitch))
            owner = LOCAL_UID if event.owner == self.feed.local_uid else event.owner
            bodies.append(Body(add(event.pos, velocity, now - event.at), velocity, owner=owner))
        return tuple(bodies)

    def _forget_enemy(self, uid):
        self._blocked_pursuits.pop(uid, None)
        self._enemy_pos_mem.pop(uid, None)
        if self._chase_enemy_uid == uid:
            self._chase_goal = self._chase_enemy_uid = self._chase_enemy_anchor = None
        if self._pursuit_uid == uid:
            self._pursuit_uid = None
            # Finish a committed crossing or a return to the deck even if
            # the enemy dies mid-shaft. The walk to the ladder may stop.
            if not (self.ladders.active and self.ladders.descent is not None
                    and self.ladders.stage != "approach"):
                self._clear_local_route()
            self.nav_debug["pursuit_cancelled"] += 1

    def _defer_pursuit(self, uid, now):
        # A fresh observation in the next frame is not a new route.
        _, anchor = self._enemy_pos_mem.pop(uid)
        self._blocked_pursuits[uid] = (now + 5., anchor)
        self._pursuit_uid = self._nav_path = None
        self._nav_last_build = -100.
        self._scout_goal = None
        self.nav_debug["pursuit_deferred"] += 1

    def _live_actors(self, now):
        infos = self.feed.actor_infos(now)
        if not self.config.assume_unprotected:
            return infos
        return tuple(
            replace(info, protected=False)
            if info.team == "enemy" and info.protected is None else info
            for info in infos
        )

    def _chase_objective(self, now, snapshot, actors):
        if not (self.auto_navigate and self.config.auto_chase
                and self.runtime is not None):
            return self._chase_goal
        last_plan = getattr(self, "_last_plan", None)
        if last_plan is not None and getattr(last_plan, "status", None) == "no_route":
            self._chase_nr_count += 1
        else:
            self._chase_nr_count = 0
        local = snapshot.local.pos if snapshot.local is not None else None
        if local is None:
            return self._chase_goal

        if self._chase_enemy_uid is not None and any(
                a.uid == self._chase_enemy_uid and (a.team != "enemy" or a.hp == 0)
                for a in actors):
            self._forget_enemy(self._chase_enemy_uid)
        if self._chase_goal is not None and self._chase_enemy_anchor is not None:
            enemy_now = next(
                (t for t in snapshot.remotes if t.uid == self._chase_enemy_uid), None)
            moved_anchor = (enemy_now is None or sum(
                (x - y) ** 2 for x, y in zip(enemy_now.pos, self._chase_enemy_anchor)) > 36.0)
            dist_goal = sum((x - y) ** 2 for x, y in zip(local, self._chase_goal)) ** 0.5
            expired = self._chase_goal_at is not None and now - self._chase_goal_at > 8.0
            if not moved_anchor and dist_goal >= 6.0 and not expired:
                return self._chase_goal

        enemy_ids = {
            a.uid for a in actors
            if a.team == "enemy" and (a.hp is None or a.hp > 0)
            and self._chase_blacklist.get(a.uid, -1.0) < now
        }
        enemies = [t for t in snapshot.remotes if t.uid in enemy_ids]
        if not enemies:
            try:
                shooters = self.feed.shooter_positions(now, window=6.0)
            except Exception:
                shooters = ()
            enemies_pos = [sp[0] for sp in shooters]
            if enemies_pos:
                lp = local
                near_pos = min(enemies_pos, key=lambda p: sum((x - y) ** 2 for x, y in zip(lp, p)))
                target_t = type("PursuitT", (), {"uid": -int(sum((x-y)**2 for x,y in zip(local, near_pos))) % 100000 - 1, "pos": near_pos})()
                enemies = [target_t]
        if not enemies:
            self._chase_goal = None
            self._chase_enemy_uid = None
            return None
        local_yaw = 0.0
        view = self.feed.view(now)
        target_t = min(
            enemies,
            key=lambda t: (sum((a - b) ** 2 for a, b in zip(local, t.pos)), t.uid),
        )
        d = sum((x - y) ** 2 for x, y in zip(local, target_t.pos)) ** 0.5
        base_dir = (target_t.pos[0] - local[0], target_t.pos[2] - local[2])
        base_ang = math.degrees(math.atan2(base_dir[0], base_dir[1])) if d > 1e-6 else (view.yaw if view else 0.0)

        goal = None
        nav = self.nav
        # Target a point near the enemy (on our side of them) so the planner
        # builds one long route to the enemy instead of blind 18 m hops that
        # keep resetting the route and walking the bot in circles.
        standoff = min(10.0, max(2.0, d * 0.18)) if d > 14.0 else max(1.5, d * 0.5)
        dir_ux = (local[0] - target_t.pos[0]) / max(d, 1e-6)
        dir_uz = (local[2] - target_t.pos[2]) / max(d, 1e-6)
        anchor_x = target_t.pos[0] + dir_ux * standoff
        anchor_z = target_t.pos[2] + dir_uz * standoff
        offsets = (0, 25, -25, 55, -55, 90, -90, 135, -135)
        radii = (0.0, 4.0, 8.0) if d > 10.0 else (0.0, 3.0)
        for rad in radii:
            for off in offsets:
                if rad == 0.0 and off != 0:
                    continue
                if rad > 0 and off == 0:
                    continue
                ang = math.radians(base_ang + 180.0 + off)
                cand = (anchor_x + math.sin(ang) * rad,
                        target_t.pos[1],
                        anchor_z + math.cos(ang) * rad)
                if nav is not None and hasattr(nav, "near"):
                    node = nav.near(cand)
                    if node is None:
                        continue
                    cand = node
                # Check a bounded local route when possible so unreachable nodes are skipped once.
                if nav is not None and hasattr(nav, "plan") and self._route_ok_for_chase(local, cand):
                    goal = cand
                    break
                if nav is None or not hasattr(nav, "plan"):
                    goal = cand
                    break
            if goal is not None:
                break
        if goal is None:
            # Fall back to the snapped nearest point near the enemy or local projection.
            node = nav.near(target_t.pos) if (nav is not None and hasattr(nav, "near")) else target_t.pos
            goal = node if node is not None else target_t.pos

        self._chase_enemy_uid = target_t.uid
        self._chase_enemy_anchor = target_t.pos
        self._chase_goal_at = now
        self._chase_goal = goal
        return goal

    def _route_ok_for_chase(self, local, goal):
        nav = self.nav
        if nav is None:
            return True
        key = (round(local[0], 1), round(local[1], 1), round(local[2], 1),
               goal[0], goal[1], goal[2])
        now_s = self._ms / 1000.0 if self._ms is not None else 0.0
        cache = getattr(self, "_chase_route_cache", None)
        if cache is None:
            cache = self._chase_route_cache = {}
        hit = cache.get(key)
        if hit is not None and now_s - hit[0] < 4.0:
            return hit[1]
        ok = True
        try:
            ok = nav.plan(local, goal, (), exposure_weight=0, fast=True) is not None
        except TypeError:
            try:
                ok = nav.plan(local, goal) is not None
            except Exception:
                ok = False
        except Exception:
            ok = False
        if len(cache) > 64:
            cache.clear()
        cache[key] = (now_s, ok)
        return ok

    def _find_hard_cover(self, now, local_pos, camera, threats_pos):
        if not threats_pos:
            return None
        # A full search on large maps can block several camera updates.
        # Keep the best fully tested spot when the per-tick budget runs out.
        deadline = perf_counter() + .020 if self.runtime.policy.classic_autoplay else None
        threats_sorted = sorted(threats_pos, key=lambda p: math.hypot(
            p[0] - local_pos[0], p[2] - local_pos[2]))[:4]

        def cover_strength(q, required=0):
            blocked = 0
            for i, enemy in enumerate(threats_sorted):
                if deadline is not None and perf_counter() >= deadline:
                    return None
                try:
                    if screened(self.scene, q, enemy):
                        blocked += 1
                except Exception:
                    pass
                if blocked + len(threats_sorted) - i - 1 < required:
                    return None
            return blocked

        # A player already screened from every tracked threat can recover
        # here. Do not select another hiding spot just because the cache aged.
        if cover_strength(local_pos) == len(threats_sorted):
            self._cover_goal = local_pos
            self._cover_goal_at = now
            return local_pos
        if (self._cover_goal is not None and now - self._cover_goal_at < 2.2
                and math.dist(local_pos, self._cover_goal) > .5):
            cached = cover_strength(self._cover_goal)
            if cached is not None and cached >= max(1, len(threats_sorted) // 2):
                return self._cover_goal

        nearest = threats_sorted[0]
        d_enemy_now = math.hypot(nearest[0] - local_pos[0], nearest[2] - local_pos[2])
        best = None
        for rad in (3.2, 6.5, 10.5, 14.5):
            # Never spend a full tick ray-casting farther rings once even
            # perfect cover with a clear path cannot improve the score.
            ceiling = 45. * len(threats_sorted) - rad + 7.
            if best and best[0] >= ceiling:
                break
            for k in range(12):
                if deadline is not None and perf_counter() >= deadline:
                    break
                if best and best[0] >= ceiling:
                    break
                ang = math.radians(k * 30.0)
                qx = local_pos[0] + math.sin(ang) * rad
                qz = local_pos[2] + math.cos(ang) * rad
                d_enemy_after = math.hypot(nearest[0] - qx, nearest[2] - qz)
                approach_pen = 6.0 if d_enemy_after < d_enemy_now - 1.0 else 0.0
                if best and best[0] >= ceiling - approach_pen:
                    continue
                qy = local_pos[1]
                if self.scene is not None and hasattr(self.scene, "floors"):
                    try:
                        fl = self.scene.floors(qx, qz)
                        cand_y = [h for h in fl if local_pos[1] - 3.0 <= h <= local_pos[1] + 1.2]
                        if not cand_y:
                            continue
                        qy = max(cand_y)
                    except Exception:
                        pass
                q = (qx, qy, qz)
                # One more screened enemy is worth more than any distance
                # or approach penalty. Reject inferior candidates early.
                required = max(1, best[2]) if best else 1
                blocked = cover_strength(q, required)
                if blocked is None or (best and blocked * 45. - rad + 7. - approach_pen <= best[0]):
                    continue
                # Path ray from bot chest to candidate at similar height
                try:
                    path_ok = self.scene.visible(
                        (local_pos[0], local_pos[1] + 1.1, local_pos[2]),
                        (qx, qy + 1.1, qz))
                except Exception:
                    path_ok = True
                score = blocked * 45.0 - rad + (7.0 if path_ok else -5.0) - approach_pen
                if best is None or score > best[0]:
                    best = (score, q, blocked)
        chosen = best[1] if best is not None else None
        if chosen is None:
            # No hard cover found nearby: fall back to moving directly away from the shooter
            dx_away = local_pos[0] - nearest[0]
            dz_away = local_pos[2] - nearest[2]
            dl = math.hypot(dx_away, dz_away) or 1.0
            chosen = (local_pos[0] + dx_away / dl * 8.0, local_pos[1], local_pos[2] + dz_away / dl * 8.0)
        self._cover_goal = chosen
        self._cover_goal_at = now
        return chosen

    def _can_descend(self, now, snapshot, actors, uid):
        """Only pursue fresh lower-floor contacts on the two verified SPEED links."""
        info = self.feed.map_info
        if (not self.config.speed_autoplay or self.config.manual_assist
                or not self.fire or not self.auto_navigate or self.check_ladder
                or self.runtime.policy.classic_autoplay or self._explicit_objective is not None
                or not info or info.area != 28 or info.state != 2 or self.feed.local_dead
                or uid is None or uid != self._pursuit_uid or self.feed.remote_down(uid, now)):
            return False
        me = self.feed.local_status(now, window=.3)
        flags = self.feed.local_player_state(now, window=.3)
        if (not me or me.hp <= self.runtime.policy.retreat_hp or not flags
                or any(flags.get(k) for k in ("free_fall", "parachute", "jump_higher", "reloading"))
                or (self.feed.local_flags(now, window=.3) or {}).get("jump")):
            return False
        return (any(a.uid == uid and a.team == "enemy" and (a.hp or 0) > 0
                    and a.protected is False for a in actors)
                and any(t.uid == uid and t.fresh(now, .25) and snapshot.local.pos[1] - t.pos[1] >= 4.
                        for t in snapshot.remotes))

    def _ladder_step(self, now, camera, local, heading, gain):
        self._pos_hist.clear()
        self._nav_last_build = -100.
        self._nav_path = self._escape_target = None
        self._escape_until = 0.
        gains = self._current_gain(self.feed.view(now))
        pitch = camera.pitch + self._pending_turn(now, camera.at, gains)[1]
        plan = self.ladders.step(
            now, self.scene, local, self.feed._local_entity, camera, heading, pitch,
            lambda error: self._route_turn(error, gain, precise=self.ladders.descent is not None),
            lambda error: -self._route_turn(error, gains[1]))
        if plan.reason == "ladder_climb":
            self.check_ladder = False
        return plan

    def _ramp_target(self, now, pos):
        if self._ramp is None:
            if (self._edge_rejections < 6 or now < self._ramp_retry
                    or not isinstance(self.scene, Scene)):
                return None
            from .floor_route import ramp_exit
            self._ramp_retry = now + .55
            ramp = ramp_exit(self.scene, pos, attempt=self._ramp_attempt)
            self._ramp_attempt += 1
            if not ramp:
                return None
            self._ramp = (*ramp, now+4., False)
            self._nav_path = self._floor_goal = None
            self._nav_last_build = -100.
            self.nav_debug["ramp_approach"] += 1
        foot, top, expires, climbing = self._ramp
        landed = abs(pos[1]-top[1]) < .45 and math.dist(pos,top) < 2.2
        if landed or now >= expires or math.dist(pos,foot) > 16.:
            self.nav_debug["ramp_landed" if landed else "ramp_timeout"] += 1
            self._ramp = None
            self._ramp_retry = now+2.
            self._nav_path = None
            self._nav_last_build = -100.
            self._edge_rejections = 0
            return None
        if not climbing and math.dist(foot,pos) < 1.15:
            self._ramp = foot, top, expires, True
            self.nav_debug["ramp_start"] += 1
            self._nav_path = None
            climbing = True
        return top if climbing else foot

    def _floor_detour(self, now, pos):
        """Find a longer approach after blocked edges or a failed pursuit."""
        if self._floor_goal:
            uid, waypoint, anchor, stamp = self._floor_goal
            contact = self._enemy_pos_mem.get(uid)
            if (contact and now-stamp <= 2.8 and math.dist(anchor, contact[1]) < 18.
                    and abs(waypoint[1]-pos[1]) < 1.3 and math.dist(pos, waypoint) > 4.):
                return uid, waypoint
            self._floor_goal = None
        wall = now <= self._wall_until and self._edge_rejections < 12
        if (now < self._floor_retry or not isinstance(self.scene, Scene)
                or (not wall and self._edge_rejections < 12 and now > self._floor_until)):
            return None
        from .floor_route import detour
        self._floor_retry = now + 1.2
        self._edge_rejections = 0
        targets = {uid: p for uid, (at, p) in self._enemy_pos_mem.items()
                   if now-at <= self.config.track_window and math.dist(p, pos) > 24.}
        suggestion = detour(self.scene, pos, targets, wall=wall)
        if suggestion:
            uid, waypoint = suggestion
            self._floor_goal = uid, waypoint, targets[uid], now
            if wall:
                self.nav_debug["wall_detour"] += 1
            else:
                self._floor_until = now + 4.
            # The old partial route can point straight back into the wall.
            self._nav_path = None
            self._nav_last_build = self._nav_retry_at = -100.
            self._last_fail_goal = None
            self._goal_fail_streak = 0
            self.nav_debug["floor_detour"] += 1
        return suggestion

    def _route_navigation_plan(self, now, camera, snapshot, actors, objective,
                               force_goal=None, reason_label="route_steer"):
        from .local_astar import (crosses_stall, ground_ahead, plan_local_path,
                                  threshold_clear, uphill_clear)
        from .threat_geo import KEY_DIRECTIONS
        self._last_astar_ms = 0.0
        self._last_steer_ms = 0.0

        pos = snapshot.local.pos
        classic = self.runtime.policy.classic_autoplay
        climbing = False

        def safe_step(end):
            if not classic or ground_ahead(self.scene, pos, end):
                return True
            if climbing:
                from .floor_route import rising_path
                if rising_path(self.scene, pos, end) is not None:
                    return True
            self.nav_debug["drop_rejected"] += 1
            self._edge_rejections += 1
            return False

        # A pursuit path may remain cached for 1.2 s, nearly an entire
        # reload. Never follow it under a new cover order or vice versa.
        if ((force_goal is None) != (self._cover_route_goal is None)
                or (force_goal is not None and math.dist(force_goal, self._cover_route_goal) > .5)):
            self._clear_local_route()
            self._cover_route_goal = force_goal

        if self.ladders.active is not None:
            if (self.ladders.stage == "approach" and self.ladders.descent is not None
                    and not self._can_descend(now, snapshot, actors, self._pursuit_uid)):
                self.ladders.cancel(now, cause="ineligible")
            elif (self.ladders.stage == "approach" and self._pursuit_uid is not None
                    and self.feed.remote_down(self._pursuit_uid, now)):
                self._forget_enemy(self._pursuit_uid)
            else:
                return self._ladder_step(now, camera, snapshot.local, *self._route_heading(now, camera))
        if now < self.ladders.level_until:
            if abs(camera.pitch) > 6.:
                gains = self._current_gain(self.feed.view(now))
                pitch = camera.pitch + self._pending_turn(now, camera.at, gains)[1]
                return Plan(now, "navigate", "ladder_recover", dy=self._route_turn(pitch, gains[1]),
                            status="ladder")
            self.ladders.level_until = -1.

        # Include shoulder clearance and the head, also on diagonal shortcuts.
        radius = MOVE_RADIUS
        stall = self._stall_pos if now < self._stall_until else None
        explicit = self._explicit_objective if force_goal is None else None
        if explicit is not None and stall and math.dist(explicit, stall) < 1.2:
            stall = None

        def _free_seg(a_pt, b_pt, lift=0.25, clearance=radius):
            if crosses_stall(a_pt, b_pt, stall):
                return False
            a2 = (a_pt[0], a_pt[1] + lift, a_pt[2])
            b2 = (b_pt[0], b_pt[1] + lift, b_pt[2])
            try:
                try:
                    if self.scene.free(a2, b2, clearance, BODY_HEIGHT - lift, 0.35):
                        return True
                    if (classic and clearance == radius and lift == .25
                            and threshold_clear(self.scene, a_pt, b_pt, radius, BODY_HEIGHT)):
                        self.nav_debug["threshold_clear"] += 1
                        return True
                    return False
                except TypeError:
                    return bool(self.scene.free(a2, b2, clearance, BODY_HEIGHT - lift))
            except Exception:
                return False

        # A deliberate stop at cover is not a blocked navigation command.
        # Do not publish "arrived": it would complete an unrelated patrol.
        if force_goal is not None and reason_label == "cover_move" and math.dist(pos,force_goal) <= .5:
            self._pos_hist.clear()
            self._escape_target = self._nav_path = None
            self._escape_until = 0.
            self._nav_last_build = -100.
            self.nav_debug["cover_hold_ticks"] += 1
            return Plan(now, "wait", "in_cover")
        if (explicit is not None and self.jumps.active is None
                and math.dist(pos, explicit) <= self.config.arrival_radius
                and abs(pos[1] - explicit[1]) <= 0.6 and _free_seg(pos, explicit)):
            self._clear_local_route()
            return Plan(now, "navigate", reason_label, status="arrived", waypoint=explicit)
        if self._pos_hist and now - self._pos_hist[-1][0] > .32:
            self._pos_hist.clear()
        self._pos_hist.append((now, pos))
        while self._pos_hist and now - self._pos_hist[0][0] > 2.2:
            self._pos_hist.popleft()

        live_ids = set()
        for actor in actors:
            if (actor.team == "enemy" and getattr(actor, "hp", None) != 0
                    and getattr(actor, "protected", None) is not True):
                live_ids.add(actor.uid)
            else:
                self._forget_enemy(actor.uid)
        for t in snapshot.remotes:
            if t.uid in live_ids and t.fresh(now, self.config.track_window) and not self.feed.remote_down(t.uid, now):
                blocked = self._blocked_pursuits.get(t.uid)
                if blocked is not None:
                    until, anchor = blocked
                    if now < until and math.dist(t.pos, anchor) < 6. and abs(t.pos[1]-anchor[1]) < 2.:
                        continue
                    self._blocked_pursuits.pop(t.uid)
                self._enemy_pos_mem[t.uid] = (t.at, t.pos)
        for uid, (at, _) in list(self._enemy_pos_mem.items()):
            if now - at > 1.25 or self.feed.remote_down(uid, now):
                self._forget_enemy(uid)

        def _xz(p, q):
            return math.hypot(p[0] - q[0], p[2] - q[2])

        # Test the actual WASD bearing, including after a camera change.
        def escape_step(keys, angle, distance):
            yaw = math.radians(camera.yaw + angle)
            end = (pos[0] + distance * math.sin(yaw), pos[1],
                   pos[2] + distance * math.cos(yaw))
            if not safe_step(end):
                return None
            if _free_seg(pos, end, lift=0.22):
                return tuple(k.upper() for k in keys), end
            # A wall can already touch our margin. Only shed the margin
            # while exiting into full clearance, never when entering a gap.
            if not _free_seg(pos, pos, lift=.22) and _free_seg(end, end, lift=.22):
                # The last delayed step can leave one foot on a stair lip.
                # Permit the full step height only while exiting this contact.
                lift = .22 if _free_seg(pos, pos, lift=.22, clearance=.34) else .35
                if _free_seg(pos, end, lift=lift, clearance=.34) and supported(end):
                    self.nav_debug["margin_exit_candidate" if lift == .22 else "step_exit_candidate"] += 1
                    return tuple(k.upper() for k in keys), end
            return None

        def supported(end):
            for f in (0.25, 0.5, 0.75, 1.0):
                x = pos[0] + f * (end[0] - pos[0])
                z = pos[2] + f * (end[2] - pos[2])
                if not any(abs(y - pos[1]) <= 0.6 for y in self.scene.floors(x, z)):
                    return False
            return True

        if now < self._escape_until and self._escape_target is not None:
            target = self._escape_target
            distance = _xz(pos, target)
            if 0.5 < distance <= 2.3 and abs(pos[1] - target[1]) <= 0.6:
                bearing = math.degrees(math.atan2(target[0] - pos[0], target[2] - pos[2]))
                keys, angle = min(KEY_DIRECTIONS,
                                  key=lambda kv: abs(wrap(camera.yaw + kv[1] - bearing)))
                step = escape_step(keys, angle, distance)
                if step:
                    return Plan(now, "navigate", "stuck_escape", keys=step[0], status="walk")
            self._escape_until = 0.0

        # Detect a wall without waiting for a full 2.2 s history. A burst
        # of combat, jumping, or a single crossing of the old path is not a jam.
        recent = [p for t, p in self._pos_hist if now - t <= .85]
        stuck = (len(recent) >= 6 and now - self._pos_hist[0][0] >= .65 and
                 all(_xz(p, pos) < .45 and abs(p[1] - pos[1]) < .45 for p in recent))
        if not stuck and len(self._pos_hist) >= 6 and now - self._pos_hist[0][0] >= 1.2:
            stuck = all(_xz(p, pos) < .85 and abs(p[1] - pos[1]) < .6
                        for _, p in self._pos_hist)

        # Choose overall movement goal
        pursuit = None
        if force_goal is not None:
            goal = force_goal
        elif explicit is not None:
            goal = explicit
        elif self._enemy_pos_mem:
            def pursuit_cost(uid):
                stamp, target = self._enemy_pos_mem[uid]
                distance = math.dist(target, pos)
                if classic:
                    # The closest 3D point is often on another floor. A
                    # live contact on our level is usually quicker to reach.
                    distance += 2. * max(0., abs(target[1]-pos[1])-2.)
                    distance += 6. * max(0., now-stamp-.25)
                return distance
            uid = min(self._enemy_pos_mem, key=pursuit_cost)
            # Avoid throwing away a checked route when two opponents cross
            # at nearly the same range. Combat selection is independent.
            if self._pursuit_uid in self._enemy_pos_mem and self._pursuit_uid != uid:
                margin = min(7., max(2., .10*pursuit_cost(uid))) if classic else 2.
                if pursuit_cost(self._pursuit_uid) <= pursuit_cost(uid) + margin:
                    uid = self._pursuit_uid
            detour = None
            if (classic and not self._ramp and not self.jumps.active and not self.jumps.preparing
                    and math.dist(self._enemy_pos_mem[uid][1], pos) > 24.):
                detour = self._floor_detour(now, pos)
                if detour:
                    uid = detour[0]
            pursuit = uid
            if self._pursuit_uid != uid:
                self._nav_path = None
                self._nav_last_build = -100.
                self._last_fail_goal = None
            self._pursuit_uid = uid
            ep = self._enemy_pos_mem[uid][1]
            ed = _xz(ep, pos)
            # A short distance through a wall is not arrival. Keep the
            # opponent's side of the wall as the pathfinding destination.
            near_open = abs(ep[1] - pos[1]) < 1. and (ed > 4. or _free_seg(pos, ep))
            if detour:
                goal = detour[1]
            elif ed > 0.6:
                standoff = (min(ed, max(2., min(3.5, ed * .12)))
                            if near_open else 0.)
                goal = (ep[0] + (pos[0] - ep[0]) / ed * standoff,
                        ep[1], ep[2] + (pos[2] - ep[2]) / ed * standoff)
            else:
                goal = ep
        elif objective is not None:
            goal = objective
        else:
            # Stable scout goal chosen among directions with a real reachable path
            goal = getattr(self, "_scout_goal", None)
            scout_bad = (goal is None or now - getattr(self, "_scout_goal_at", 0.0) > 9.0
                         or _xz(goal, pos) < 4.5)
            if scout_bad and now - getattr(self, "_scout_last_try", -10.0) >= 1.2:
                self._scout_last_try = now
                base_ang = camera.yaw + (int(now / 9.0) % 5 - 2) * 32.0 + getattr(self, "_scout_bias", 0.0)
                picked = None
                for off in (0.0, 35.0, -35.0, 75.0, -75.0):
                    rad = math.radians(base_ang + off)
                    cand = (pos[0] + math.sin(rad) * 32.0, pos[1], pos[2] + math.cos(rad) * 32.0)
                    p_test = plan_local_path(pos, cand, self.scene, cell=1.5, max_expansions=500,
                                             radius=radius, height=BODY_HEIGHT - .25, min_cos=0.75, stall=stall,
                                             time_budget_s=0.012, allow_partial=True)
                    if p_test:
                        picked = p_test[-1] if len(p_test) else cand
                        break
                if picked is not None:
                    self._scout_goal = picked
                    self._scout_goal_at = now
                    goal = picked
            if goal is None:
                rad = math.radians(camera.yaw)
                goal = (pos[0] + math.sin(rad) * 25.0, pos[1], pos[2] + math.cos(rad) * 25.0)

        ramp_goal = None
        if (classic and pursuit is not None and ed > 8. and not self.jumps.active
                and not self.jumps.preparing and (self._ramp or self._floor_goal is None)):
            ramp_goal = self._ramp_target(now, pos)
            if ramp_goal:
                goal = ramp_goal
                climbing = self._ramp[3]
        heading, gain = self._route_heading(now, camera)
        if pursuit is not None and ed <= 2. and near_open:
            self._pos_hist.clear()
            yaw = math.degrees(math.atan2(ep[0]-pos[0], ep[2]-pos[2]))
            dx = self._route_turn(wrap(yaw-heading), gain)
            return Plan(now, "navigate", "hold_distance", dx=dx, turn=dx*gain, status="walk")
        def begin_escape(*, early_bearing=None):
            early = early_bearing is not None

            def clear_exit(angle):
                # Leave full reversals to the regular dead-end recovery.
                # A quick sidestep must not send us farther down a dead end.
                if early and abs(wrap(camera.yaw + angle - early_bearing)) > 96.:
                    return False
                # With delayed input the last step can carry us beyond the
                # 2.2 m exit. Require support through three extra sprint ticks.
                # Drop the safety margin only for the first 35 cm of an
                # existing contact, never to squeeze through a narrow gap.
                clearance = radius if _free_seg(pos, pos, lift=.22) else .34
                for yaw in {camera.yaw, heading}:
                    direction = forward(yaw + angle)
                    start = add(pos, direction, .35)
                    end = add(pos, direction, 4.2)
                    if (not _free_seg(pos, start, lift=.22, clearance=clearance)
                            or not _free_seg(start, end, lift=.22)
                            or not supported(end) or not ground_ahead(self.scene, pos, end)):
                        return False
                return True

            candidates = [(angle, step) for keys, angle in KEY_DIRECTIONS
                          if (step := escape_step(keys, angle, 2.2))]
            exits = [step for _, step in candidates]
            if early or (not classic and not self._nav_path and len(exits) > 1
                         and explicit is None and force_goal is None and hasattr(self.scene, "floors")):
                # When a real jam requires backing up, prefer a route that
                # remains safe beyond the nominal stop. Preserve the short
                # fallback when the entire room is smaller than that.
                longer = [step for angle, step in candidates if clear_exit(angle)]
                if early and not longer:
                    return None
                if longer:
                    if len(longer) < len(exits):
                        self.nav_debug["exit_clearance"] += 1
                    exits = longer
            path_before_stall = self._nav_path
            self._nav_path = None
            self._move_key_set = ()
            self._nav_last_build = now - 2.0
            self._pos_hist.clear()
            if not exits and hasattr(self.scene, "floors"):
                # Tight corners can have a short, supported step back but
                # no long corridor. Keep the same swept volume at all lengths.
                for keys, angle in KEY_DIRECTIONS:
                    step = escape_step(keys, angle, 1.2)
                    if step and supported(step[1]):
                        exits.append(step)
                if exits:
                    self.nav_debug["short_escape"] += 1
            if not exits:
                if pursuit is not None:
                    self._defer_pursuit(pursuit, now)
                return Plan(now, "navigate", "blocked", status="no_route")
            # A delayed step can graze a wall while already following a
            # checked bypass. Preserve that side if a safe exit gets us
            # closer to the next corner. Otherwise prefer a lateral exit.
            corner = (path_before_stall[self._nav_path_idx]
                      if path_before_stall and self._nav_path_idx < len(path_before_stall)
                      else None)
            exits_ahead = ([step for step in exits if _xz(step[1],corner)+.3 < _xz(pos,corner)]
                           if corner and _xz(corner,goal) > 2.2 else [])
            if exits_ahead:
                ekeys, self._escape_target = min(exits_ahead, key=lambda step: _xz(step[1],corner))
                self.nav_debug["escape_to_corner"] += 1
            else:
                ekeys, self._escape_target = min(
                    exits, key=lambda step: abs(_xz(step[1], goal) - _xz(pos, goal)))
            self._escape_until = now + 0.85
            # Keep the jam for the full fine-grid search. Forgetting it
            # halfway down a long detour can send a partial path right back.
            self._stall_pos, self._stall_until = pos, now + 8.0
            if classic and pursuit is not None and ed > 24.:
                # First allow a bypass on this floor. A different enemy
                # behind the same wall would reproduce the failed approach.
                self._floor_goal = None
                self._wall_until = now + 5.
            elif pursuit is not None:
                self._defer_pursuit(pursuit, now)
            self.nav_debug["stuck_escape"] += 1
            if early:
                self.nav_debug["early_exit"] += 1
            return Plan(now, "navigate", "stuck_escape", keys=ekeys, status="walk")

        if stuck:
            return begin_escape()

        # Build and cache local collision-checked route
        path = self._nav_path
        goal_moved = (self._nav_path_goal is None or _xz(self._nav_path_goal, goal) > 6.0
                      or abs(self._nav_path_goal[1] - goal[1]) >= 2.)
        expired = now - self._nav_path_at > 3.5
        finished = (path is None or self._nav_path_idx >= len(path))
        # A first search may exhaust its budget before rounding the corner.
        # Subsequent passes reuse mesh queries and can search farther.
        retry = path is None and now >= self._nav_retry_at and self._nav_retry_at >= 0.
        cooldown_ok = now - self._nav_last_build >= 1.2 or retry
        need_build = cooldown_ok and (path is None or goal_moved or expired or finished)
        crossing = self.jumps.preparing is not None
        if need_build and not crossing and not climbing:
            self._nav_last_build = now
            _ta = perf_counter()
            cell = 1. if stall is not None and abs(goal[1]-pos[1]) < 1. else 1.5
            if classic and (retry or stall is not None):
                cell = .75
            built = plan_local_path(pos, goal, self.scene, cell=cell, max_expansions=700,
                                    max_step_up=1.3, max_drop=1.3 if classic else 3.5, margin_cells=16,
                                    radius=radius, height=BODY_HEIGHT - .25, min_cos=0.75, stall=stall, goal_tol_cells=2,
                                    time_budget_s=0.025, allow_partial=True, thresholds=classic)
            self._last_astar_ms = (perf_counter() - _ta) * 1000.0
            # The sampled steering trace only sees the next waypoint. Keep
            # the search goal and final reachable point for floor/loop audits.
            self.route_trace.append({
                "at": round(now, 3), "generation": self.feed.generation,
                "pursuit": pursuit, "reason": reason_label,
                "pos": [round(float(v), 2) for v in pos],
                "goal": [round(float(v), 2) for v in goal],
                "end": [round(float(v), 2) for v in built[-1]] if built else None,
                "waypoints": len(built) if built else 0,
                "retry": retry, "ms": round(self._last_astar_ms, 2),
            })
            if built:
                self._nav_retry_at = -100.
                self._last_fail_goal = None
                self._goal_fail_streak = 0
                self._nav_path = path = built
                self._nav_path_goal = tuple(goal)
                self._nav_path_at = now
                self._nav_path_idx = 0
                self.nav_debug["smooth_path_ok"] += 1
            else:
                self._nav_retry_at = now + .18
                self._nav_path = path = None
                self._nav_path_at = now - 3.5 + 2.5
                self.nav_debug["smooth_path_none"] += 1
                last_fail = getattr(self, "_last_fail_goal", None)
                if last_fail is not None and _xz(last_fail, goal) < 6.0:
                    self._goal_fail_streak = getattr(self, "_goal_fail_streak", 0) + 1
                else:
                    self._goal_fail_streak = 1
                self._last_fail_goal = tuple(goal)
                if (classic and pursuit is not None and ed > 24.
                        and not detour and not ramp_goal and self._goal_fail_streak == 3):
                    self._wall_until = now + 5.
                    self.nav_debug["wall_detour_requested"] += 1
                if self._goal_fail_streak >= 7 and force_goal is None:
                    self._goal_fail_streak = 0
                    if pursuit is not None:
                        self._defer_pursuit(pursuit, now)
                    self._scout_goal = None
                    self._scout_goal_at = 0.0
                    self._scout_bias = getattr(self, "_scout_bias", 0.0) + 110.0

        # Compare with the direct bearing *before* committing to the
        # walking detour. Keep a landing even when A* has no ground route.
        flags = self.feed.local_player_state(now, window=.30) or {}
        if (force_goal is None and self.ladders.zones and not self.jumps.active and not crossing
                and self.feed._local_entity is not None and self.feed._local_entity.fresh(now, .30)
                and 0 <= now-camera.at <= .25 and snapshot.local.fresh(now, .25)
                and not flags.get("free_fall") and not flags.get("parachute")):
            self.ladders.choose(now, self.scene, pos, goal,
                                path[self._nav_path_idx:] if path else (),
                                descend=(pos[1] - goal[1] >= 4. and
                                         self._can_descend(now, snapshot, actors, pursuit)),
                                scout=pursuit is None and objective is None and explicit is None,
                                probe=self.check_ladder and explicit is None, stall=stall)
            if self.ladders.active:
                return self._ladder_step(now, camera, snapshot.local, heading, gain)
        can_launch = ((stall is None or _xz(pos, stall) > 10.) and now >= self.runtime.policy._next_jump and
                      not any(flags.get(k) for k in ("free_fall", "parachute", "crouching", "jump_higher")))
        if (force_goal is None and not ramp_goal and self.config.route_jumps != "off"
                and (self.jumps.active or can_launch)
                and 0 <= now-camera.at <= .20 and hasattr(snapshot.local, "velocity")):
            jump_plan = self.jumps.step(
                now, self.scene, snapshot.local, goal, camera.yaw, heading,
                lambda e: self._route_turn(e, gain), allow_double=self.config.route_jumps == "auto",
                walk_path=path[self._nav_path_idx:] if path else ())
            if jump_plan:
                self._pos_hist.clear()
                if self.jumps.active:
                    self._nav_last_build = -100.
                    self._nav_path = None
                if jump_plan.jump:
                    self.runtime.policy._next_jump = now + 1.8
                return jump_plan
        if crossing and explicit is not None and not path:
            # The runner retires an explicit goal on the first no_route.
            # Give the next grounded tick a search from the landing first.
            self._nav_last_build = -100.
            return Plan(now, "navigate", "route_steer", status="replan", replan=True)

        target_wp = goal
        if path:
            idx = self._nav_path_idx
            while idx < len(path) and _xz(path[idx], pos) <= 2.2 and abs(path[idx][1] - pos[1]) <= .65:
                # Do not cut the final corner of a partial route. It may
                # deliberately lead away from the destination to clear a wall.
                if (idx == len(path)-1 and _xz(path[idx], goal) > 2.2
                        and _xz(path[idx], pos) > .65):
                    break
                # A corner is part of the path until we can turn past it.
                if idx + 1 < len(path) and not _free_seg(pos, path[idx+1]):
                    if (crosses_stall(pos, path[idx+1], stall) or
                            not uphill_clear(self.scene, pos, path[idx+1], radius, BODY_HEIGHT)):
                        break
                idx += 1
            self._nav_path_idx = idx
            if idx < len(path):
                # Forward lookahead ~4.5 m along remaining path, avoiding cutting into walls
                look = idx
                acc = _xz(pos, path[idx])
                while look + 1 < len(path) and acc < 4.5:
                    acc += _xz(path[look], path[look + 1])
                    look += 1
                wp_cand = path[look]
                if _free_seg(pos, (wp_cand[0], max(pos[1], wp_cand[1]), wp_cand[2])):
                    target_wp = wp_cand
                else:
                    target_wp = path[idx]
            else:
                # Do not oscillate around the end of a partial route.
                target_wp = goal
                if _xz(path[-1], goal) > 2.2:
                    self._nav_last_build = now - 1.2
                    self._nav_path = None

        if (explicit is not None and not path
                and (abs(pos[1] - goal[1]) > 0.6 or not _free_seg(pos, goal))):
            return Plan(now, "navigate", "blocked", status="no_route")

        steer_start = perf_counter()

        def passage(a, b):
            """The body fits straight through, but both lateral deviations clip a wall."""
            span = _xz(a, b)
            if not 1.4 <= span <= 8. or abs(a[1]-b[1]) > .15:
                return False
            side = ((b[2]-a[2])/span, 0., (a[0]-b[0])/span)
            return (not _free_seg(a, add(b, side, .32))
                    and not _free_seg(a, add(b, side, -.32))
                    and _free_seg(a, b) and ground_ahead(self.scene, a, b))

        backing = False
        check_passage = bool(path) and not climbing and stall is None
        if (check_passage and idx+1 < len(path) and target_wp == path[idx]
                and _xz(pos, target_wp) < 3.8 and abs(pos[1]-target_wp[1]) <= .15
                and passage(target_wp, path[idx+1])):
            # One delayed sideways step may overshoot the whole opening.
            # Move diagonally back towards its centreline, keeping the view
            # on the opening. Re-evaluate the direct leg on every report.
            a, b = target_wp, path[idx+1]
            span = _xz(a, b)
            axis = ((b[0]-a[0])/span, 0., (b[2]-a[2])/span)
            along = (pos[0]-a[0])*axis[0] + (pos[2]-a[2])*axis[2]
            if along <= 0. and not _free_seg(pos, b):
                approach = add(a, axis, along-2.)
                if (_free_seg(pos, approach) and ground_ahead(self.scene, pos, approach)
                        and _free_seg(approach, b) and ground_ahead(self.scene, approach, b)):
                    target_wp = approach
                    backing = True

        # Desired world movement direction toward waypoint
        vx, vz = target_wp[0] - pos[0], target_wp[2] - pos[2]
        vl = math.hypot(vx, vz)
        des_yaw = math.degrees(math.atan2(vx, vz)) % 360.0
        narrow = backing or (check_passage and passage(pos, target_wp))
        steer_yaw = des_yaw + 180. if backing else des_yaw
        tdx = self._route_turn(wrap(steer_yaw - heading), gain, precise=narrow)
        # A nearby corner can sweep through 180 degrees in one delayed
        # step. Finish it by strafing, keeping the view for the next leg.
        close_corner = (not narrow and vl <= 2.4 and abs(target_wp[1]-pos[1]) <= .65 and
                        abs(wrap(des_yaw - camera.yaw)) > 55.)
        braking = self._orbit_brake(now, camera.yaw, vl, tdx)
        if (close_corner or braking) and tdx:
            tdx = 0
            self.nav_debug["corner_strafe"] += 1
        move_yaw = wrap(heading + tdx * gain)
        # Large mouse commands can be cancelled midway by a newer plan.
        # A key must make progress both before and after the pending turn.
        sweep = wrap(move_yaw - camera.yaw)
        lagging = abs(sweep) > 80.
        turn_err = wrap(des_yaw - (camera.yaw + .5 * sweep if lagging else move_yaw))

        # Check each quantized direction at most once. When a waypoint is
        # behind us, walking forward during the turn increases the error.
        keys_s = ()
        for keys, angle in sorted(KEY_DIRECTIONS, key=lambda item: abs(wrap(item[1] - turn_err))):
            if abs(wrap(angle - turn_err)) >= 90:
                break
            if lagging and abs(wrap(angle - turn_err)) + .5 * abs(sweep) >= 90:
                continue
            yaw = math.radians(move_yaw + angle)
            length = min(1.8, max(.7, vl))
            probe = (pos[0] + math.sin(yaw) * length, pos[1],
                     pos[2] + math.cos(yaw) * length)
            if narrow:
                # Lateral movement during a delayed turn leaves an opening
                # before the new yaw arrives. Wait for the observed view too.
                tolerance = 4. if backing else 8.
                if (angle != (180. if backing else 0.)
                        or abs(wrap(steer_yaw-camera.yaw)) > tolerance
                        or abs(wrap(steer_yaw-move_yaw)) > tolerance):
                    continue
                initial = add(pos, forward(camera.yaw+angle), .8)
                if (not _free_seg(pos, initial) or not ground_ahead(self.scene, pos, initial)
                        or not ground_ahead(self.scene, pos, probe)):
                    continue
            if classic:
                # At sprint speed the next reported position can already be
                # past the 1.8 m collision probe. Check the pending step too.
                vx_now, _, vz_now = snapshot.local.velocity
                look = max(length, min(3., math.hypot(vx_now,vz_now) * (.15 + max(0., now-camera.at))))
                if not safe_step(add(pos, forward(move_yaw + angle), look)):
                    continue
                if abs(sweep) > 8. and not safe_step(add(pos, forward(camera.yaw + angle), min(look,1.3))):
                    continue
            if lagging or abs(tdx * gain) > 8.:
                # The client splits a turn over up to three mouse events.
                # Also clear the first part of the step before they finish.
                initial = add(pos, forward((camera.yaw if lagging else heading) + angle), .65)
                if not _free_seg(pos, initial):
                    continue
            if _free_seg(pos, probe):
                keys_s = tuple(k.upper() for k in keys)
                break
            if climbing and not crosses_stall(pos, probe, stall):
                from .floor_route import rising_path
                if rising_path(self.scene, pos, probe) is not None:
                    keys_s = tuple(k.upper() for k in keys)
                    break
            if (target_wp[1] > pos[1] + .18 and not crosses_stall(pos, probe, stall)
                    and uphill_clear(self.scene, pos, probe, radius, BODY_HEIGHT, follow_floor=True)):
                self.nav_debug["uphill_steps"] += 1
                keys_s = tuple(k.upper() for k in keys)
                break
        if backing and keys_s:
            self.nav_debug["passage_backstep"] += 1
        if not keys_s:
            self.nav_debug["no_free_forward_keys"] += 1
            # A failed search plus a blocked straight line and no legal WASD
            # step distinguish a wall from a turn into a clear doorway.
            if (not classic and not path and stall is None and not crossing
                    and explicit is None and force_goal is None and can_launch
                    and vl > 1.8 and abs(wrap(des_yaw-camera.yaw)) <= 12.
                    and abs(wrap(heading-camera.yaw)) <= 6.
                    and hasattr(self.scene, "floors")
                    and 0 <= now-camera.at <= .20 and snapshot.local.fresh(now, .20)
                    and not getattr(self, "_move_key_set", ())
                    and len(recent) >= 5 and .20 <= now-self._pos_hist[-5][0] <= .32
                    and all(math.dist(p, pos) < .10 for p in recent[-5:])
                    and not _free_seg(pos, add(pos, forward(des_yaw), .85))):
                step = begin_escape(early_bearing=des_yaw)
                if step:
                    self._last_steer_ms = (perf_counter()-steer_start)*1000
                    return step
            # Only measured rotation towards this passage earns extra time.
            # A lost mouse event or a stationary view still triggers escape.
            if narrow and len(self._steer_history) >= 2:
                before = abs(wrap(steer_yaw - self._steer_history[-2][1]))
                if before - abs(wrap(steer_yaw-camera.yaw)) > 6.:
                    self.nav_debug["passage_turn"] += 1
                    while self._pos_hist and now-self._pos_hist[0][0] > .30:
                        self._pos_hist.popleft()
        if keys_s and close_corner and vl > .01:
            velocity = getattr(snapshot.local, "velocity", (0., 0., 0.))
            closing = (vx*velocity[0] + vz*velocity[2]) / vl
            if closing > 1. and vl < min(1.7, closing * (.11 + max(0., now-camera.at))):
                keys_s = ()
                self.nav_debug["corner_brake"] += 1
        if keys_s and vl < .42 and abs(target_wp[1] - pos[1]) < .6 and target_wp == goal:
            keys_s = ()
        self._last_steer_ms = (perf_counter() - steer_start) * 1000
        self._move_key_set = keys_s
        self._move_key_yaw = des_yaw
        self._move_key_until = now + 0.25

        return Plan(now, "navigate", reason_label, dx=tdx, turn=tdx * gain, keys=tuple(keys_s),
                    status="walk", waypoint=tuple(target_wp))

    def _route_only_plan(self, now, *, dead, status, focused, manual):
        """Follow one explicit goal without running combat or scouting policies."""
        if dead:
            return Plan(now, "wait", "dead")
        if manual or not focused:
            return Plan(now, "wait", "manual" if manual else "unfocused")
        if not self.auto_navigate or not self.scene_known:
            return Plan(now, "wait", "no_map")
        info = self.feed._map_at(now)
        if info is None or info.state != 2:
            return Plan(now, "wait", "results" if info and info.state == 3 else "no_map")
        if status is None:
            return Plan(now, "wait", "no_local_status")
        goal = self._explicit_objective
        if goal is None:
            return Plan(now, "wait", "no_goal")
        if self._arrived:
            # The page polls less often than we tick. Do not lose a brief
            # arrival or steer back to a visited point after coasting past it.
            return Plan(now, "navigate", "route_steer", status="arrived", waypoint=goal)
        camera, _ = self._camera(now)
        snapshot = self.feed.snapshot(now)
        if camera is None or snapshot.local is None:
            return Plan(now, "wait", "stale_view" if snapshot.local else "no_local")
        plan = self._route_navigation_plan(now, camera, snapshot, (), goal)
        self._arrived = plan.status == "arrived"
        return plan

    def tick(self, now, *, marks=(), local_ammo=None, reloading=None,
             focused=True, manual=False, ready=False, weapon_name=None,
             sight="hip", local_hp=None, local_hp_generation=None):
        """Run one decision tick and return ``Plan``.

        ``marks`` must carry capture timestamps; the caller is responsible for
        running vision asynchronously and discarding stale results.  Missing
        runtime, view or local health yields a safe ``wait`` plan.  If a HUD
        health reading carries the feed generation it was captured in, a
        reading from an earlier generation (for example a pre-respawn zero
        left on screen) is ignored.
        """
        if not isfinite(now) or now < 0:
            raise ValueError("Invalid tick time")
        if local_hp_generation is not None:
            if (type(local_hp_generation) is not int
                    or local_hp_generation < 0):
                raise ValueError("Invalid local HP generation")
        marks = tuple(marks)
        for mark in marks:
            if not isinstance(mark, Mark):
                raise ValueError("Expected Mark instances")
        tick_started = perf_counter()
        self.ticks += 1
        generation = self.feed.generation
        if generation != self._tick_generation:
            self._chase_goal = None
            self._direct_route = None
            self._clear_local_route()
            self._enemy_pos_mem.clear()
            self._blocked_pursuits.clear()
            self._cover_goal = None
            self._cover_goal_at = -10.
            self._pursuit_uid = None
            self._scout_goal = None
            self._scout_last_try = -100.0
            self._reset_life_estimates()
            # At respawn the raise timer can expire one server update
            # before the AR magazine appears. Never wait on initial join.
            if (self.config.speed_autoplay and self._tick_generation is not None
                    and self._last_plan and self._last_plan.reason == "dead"):
                self._spawn_refill_until = now + .25
        self._tick_generation = generation
        self._reconcile_objective_generation()
        if self.feed.recover_local_from_view(now):
            self.nav_debug["local_rebind_pos"] += 1
        dead_latch = self.feed.local_dead
        if self.runtime is None:
            plan = Plan(now, "wait", "dead" if dead_latch else "no_map")
            self._record(plan)
            return plan
        if (local_hp_generation is not None
                and local_hp_generation != generation):
            local_hp = None
        status = self.feed.local_status(now)
        status_hp = None if status is None else status.hp
        if local_hp is not None and local_hp >= 100:
            if self._hud_alive_since is None:
                self._hud_alive_since = now
        else:
            self._hud_alive_since = None
        srv_dead_fresh = (status is not None and status.hp == 0
                          and 0 <= now - status.at <= 0.6)
        if (dead_latch and not srv_dead_fresh and local_hp is not None
                and local_hp >= 100 and self._hud_alive_since is not None
                and now - self._hud_alive_since >= 0.35):
            self.feed.clear_local_death_latch()
            dead_latch = False
            self.dead_diag["latch_cleared_by_hud"] += 1
        dead = dead_latch or status_hp == 0 or (local_hp is not None and local_hp <= 0)
        if dead:
            if dead_latch:
                self.dead_diag["latch"] += 1
            if status_hp == 0:
                self.dead_diag["srv_hp0"] += 1
            if local_hp is not None and local_hp <= 0:
                self.dead_diag["hud_hp0"] += 1
        if (self.dead_diag and (self.ticks % 15 == 0 or not dead)) or (dead and self.ticks % 15 == 0):
            lps_dbg = self.feed.local_player_state(now, window=1.5)
            self.dead_samples.append({
                "t": round(now, 2), "dead": bool(dead), "latch": bool(dead_latch),
                "srv_hp": status_hp, "hud_hp": local_hp,
                "ps_hp": None if lps_dbg is None else lps_dbg.get("ammo") and lps_dbg.get("hp"),
                "dead_latch_ts": getattr(self.feed, "_local_dead_at", None),
            })
        if dead:
            self._reset_life_estimates()
            hp = 0
        elif status_hp is not None and local_hp is not None:
            hp = min(status_hp, local_hp)
        else:
            hp = status_hp if local_hp is None else local_hp
        if self.config.route_only:
            plan = self._route_only_plan(now, dead=dead, status=status,
                                         focused=focused, manual=manual)
            if plan.dx or plan.dy:
                self._mouse_cmds.append((now, plan.dx, plan.dy))
            self._last_plan = plan
            self._record(plan)
            elapsed = (perf_counter() - tick_started) * 1000
            self._stage_max["total_ms"] = max(self._stage_max.get("total_ms", 0), round(elapsed, 2))
            return plan
        local_pos_now = self.feed.snapshot(now).local
        incoming_damage = (not dead and self._incoming_damage(now, hp, status)
                           or not dead and self._near_miss(
                               now, None if local_pos_now is None else local_pos_now.pos))
        lps = None if dead else self.feed.local_player_state(now, window=.6)
        local_protected = bool(lps and lps.get("protected"))
        if dead:
            weapon_code, weapon = None, UNKNOWN_WEAPON
        else:
            weapon_code, weapon, local_ammo, reloading = self._weapon_state(
                now, status, lps, weapon_name, local_ammo, reloading)
            if self.reload_control.pending(now, lps):
                reloading = True
        if self.slot_control.slots and now - self.slot_control.changed_at < .4:
            sight = "hip"
        effective_sight = self._effective_sight(now, sight, weapon.name)
        camera, view = self._camera(now, effective_sight)
        if self.gain_adapt_enabled:
            self._update_gain_estimate(view)
        if dead and camera is None:
            # A confirmed zero HP must still emit wait/dead (so the browser
            # can respawn) even when camera/orientation data is stale.
            self.runtime._reset_navigation()
            self.runtime.policy.reset()
            plan = Plan(now, "wait", "dead")
            self._record(plan)
            return plan
        if camera is None:
            self.reload_control.quiet_since = None
            plan = Plan(now, "wait", "no_local" if self.feed.snapshot(now).local is None
                        else "stale_view")
            self._record(plan)
            return plan
        if local_hp is None and status is None and not dead_latch:
            self.reload_control.quiet_since = None
            plan = Plan(now, "wait", "no_local_status")
            self._record(plan)
            return plan
        self._vision = dict(weapon=weapon.name, sight=effective_sight)
        snapshot = self.feed.snapshot(now)
        actors = self._live_actors(now)
        objective = self._explicit_objective
        tactical_ms = 0.0
        if objective is None and self.auto_navigate and self.tactical_objective_fn is not None:
            tactical_started = perf_counter()
            try:
                tactical_point = self.tactical_objective_fn(self, now)
                if tactical_point is not None:
                    objective = point(tactical_point)
            except Exception:
                objective = None
            finally:
                tactical_ms = (perf_counter() - tactical_started) * 1000.0
        chase_started = perf_counter()
        if objective is None and not self.steer_fallback_enabled:
            objective = self._chase_objective(now, snapshot, actors)
        chase_ms = (perf_counter() - chase_started) * 1000.0
        perception = Perception(
            at=now,
            camera=camera,
            weapon=weapon,
            marks=marks,
            actors=actors,
            projectiles=() if self.config.manual_assist else self._projectiles(now),
            local_hp=None if hp is None else _hp_units(hp),
            local_ammo=local_ammo,
            reloading=reloading,
            protected=local_protected,
            focused=bool(focused),
            manual=bool(manual),
            ready=bool(ready),
            spare=None if self.config.manual_assist else self.config.spare_weapon,
            incoming_damage=incoming_damage,
            # Keep tracking while the magazine update lags the slot change.
            # This only postpones empty-mag movement. Firing still requires ammo.
            raising_weapon=bool(lps and weapon_code == lps["weapon"] and not lps["ammo"]
                                and 0 <= now-lps["at"] <= .6
                                and now < self.slot_control.raising_until),
            automatic=bool(not dead and lps and now - lps["at"] <= .20
                           and lps.get("fire_mode") == 2 and weapon_code == 0
                           and self.slot_control.slots and self.slot_control.permits(
                               "fire", lps, weapon_code, local_ammo, reloading)),
            gain=self._current_gain(view),
            kick=self.config.kick,
            turn_gain=self.config.turn_gain,
            max_turn_deg=self.config.max_turn_deg,
            turn_deadband_deg=self.config.turn_deadband_deg,
            latency=self.config.latency,
        )
        self._last_perception = perception
        self.runtime.set_objective(objective)
        pol = self.runtime.policy
        # A player mid-shaft cannot resume a ground route. Finish the
        # crossing before acquiring a new target, without advancing the
        # firing cooldown for a shot we won't deliver. The approach remains
        # interruptible. step() checks server height, freshness and timeouts.
        can_climb = (self.ladders.zones and self.steer_fallback_enabled and self.auto_navigate
                     and not self.config.manual_assist and not dead and focused and not manual
                     and hp and hp > 0 and snapshot.local and self.feed.map_info
                     and self.feed.map_info.state == 2)
        if (can_climb and not self.ladders.active and not self.jumps.active and not self.jumps.preparing
                and abs(view.vertical_speed) < .55 and lps and now-lps["at"] <= .30
                and not any(lps.get(flag) for flag in ("free_fall", "parachute", "jump_higher"))
                and not (self.feed.local_flags(now, window=.3) or {}).get("jump")):
            self.ladders.resume(now, self.scene, snapshot.local, self.feed._local_entity,
                                self.feed._server_positions,
                                speed_descent=(self.config.speed_autoplay and not pol.classic_autoplay
                                               and self.feed.map_info.area == 28 and self.fire
                                               and not self.check_ladder and self._explicit_objective is None))
        if can_climb and self.ladders.active and self.ladders.stage in ("resume", "climb", "exit", "descend"):
            pol._last_debug = None
            plan = self._ladder_step(now, camera, snapshot.local, *self._route_heading(now, camera))
            if plan.dx or plan.dy:
                self._mouse_cmds.append((now, plan.dx, plan.dy))
            self._last_plan = plan
            self._record(plan)
            return plan
        slots = self.slot_control.slots
        primary_slot = None
        if slots and not self.config.manual_assist:
            pol.knife_slot = slots.index(13) + 1 if 13 in slots else None
            pol.sniper_slot = next((i for i, code in enumerate(slots, 1)
                                    if code in OPENING_RIFLES), None)
            primary_slot = next((slots.index(code) + 1 for code in (0, 23, 1, 20, 28, 6)
                                 if code in slots), None)
        else:
            pol.knife_slot = self.policy_options.get("knife_slot")
            pol.sniper_slot = self.policy_options.get("sniper_slot")
        if slots and lps and lps["weapon"] == weapon_code and 0 <= now-lps["at"] <= .25:
            self.sniper.sync(pol, weapon_code, now)
        if self.config.manual_assist and (manual or not focused):
            self.sniper.hold = None
            self._mouse_cmds.clear()
        pol.set_inflight(*self._pending_turn(now, view.orientation_time, perception.gain))
        fire_state_before = (
            getattr(pol, "trigger", None), getattr(pol, "peek", None),
            getattr(pol, "peek_until", None), getattr(pol, "_last_fired_uid", None),
            getattr(pol, "_last_fired_at", -1e9),
        )
        local_nav = bool(self.steer_fallback_enabled and self.auto_navigate)
        rt_auto = getattr(self.runtime, "auto_navigate", None)
        if local_nav and rt_auto is not None:
            self.runtime.auto_navigate = False
        step_started = perf_counter()
        try:
            plan = self.runtime.step(perception)
        except (ValueError, TypeError) as error:
            pol.set_inflight(0.0, 0.0)
            self.tick_errors += 1
            self._last_plan = Plan(now, "wait", f"error:{type(error).__name__}")
            self._record(self._last_plan)
            return self._last_plan
        finally:
            if local_nav and rt_auto is not None:
                self.runtime.auto_navigate = rt_auto
        idle = (plan.action == "navigate"
                and plan.reason == "no_confirmed_target"
                and plan.status == "manual_control")
        if (idle and self.fire and weapon_code in OPENING_RIFLES and primary_slot and
                slots[primary_slot-1] not in OPENING_RIFLES and self.sniper.target is not None
                and self.sniper.shot_at is None and not self.sniper.returning
                and not incoming_damage and not pol.focus and not self.ladders.active
                and not self.jumps.active and 0 <= now-self.sniper.seen_at <= .55
                and lps and 0 <= now-lps["at"] <= .25 and lps["weapon"] == weapon_code):
            # A brief break in line of sight used to turn the camera to a
            # ground waypoint while the scope was still being raised.
            plan = Plan(now, "aim", "sniper_reacquire")
            idle = False
        if (self.scan and not self.auto_navigate and idle
                and view is not None and view.yaw is not None):
            plan = self._scan_plan(now, view.yaw)
        else:
            self._scan_base = None
        mi = self.feed.map_info
        if self.config.speed_autoplay:
            self.round_clock.observe(mi)
        if mi is not None and mi.state == 3:
            self.runtime._reset_navigation()
            plan = Plan(now, "wait", "results")
        if self.config.tactical_reload and self.fire and not dead and weapon.name not in SNIPER_WEAPONS:
            eligible = (self.scene_known and mi is not None and mi.state == 2
                        and self.jumps.active is None and self.ladders.active is None
                        and plan.reason in ("no_confirmed_target", "low_hp")
                        and plan.action in ("navigate", "cover")
                        and not plan.slot and not plan.ads and not pol.focus
                        and effective_sight == "hip" and (getattr(view, "zoom", 0) or 0) <= 20
                        and now - self.slot_control.changed_at >= .7
                        and now >= pol.trigger and now >= (self._last_fire_until or 0.)
                        and weapon is not UNKNOWN_WEAPON and weapon_code != 13
                        and slots and self.slot_control.permits(
                            "reload", lps, weapon_code, local_ammo, reloading))
            choice = self.reload_control.opportunity(
                self.scene, snapshot, perception, lps, eligible=eligible,
                reload_s=self.config.nominal_reload_s)
            if choice and self.config.speed_autoplay and weapon_code == 0:
                # After the refill, the first extra round can be fired only
                # after N intervals, where N is the number we already have.
                left = self.round_clock.remaining(now)
                needed = self.config.nominal_reload_s + 2 * perception.latency + local_ammo * weapon.interval
                if left is not None and left <= needed:
                    if choice != "reload_check":
                        self.late_topups_skipped.append(dict(
                            at=round(now, 3), ammo=local_ammo, remaining_s=round(left, 3),
                            required_s=round(needed, 3), rate=self.round_clock.rate))
                        self.reload_control.quiet_since = None
                    choice = None
            if choice:
                plan = Plan(now, "wait" if choice == "reload_check" else "reload", choice)
        step_ms = (perf_counter() - step_started) * 1000.0
        probe = None
        if self.jump_check is not None:
            eligible = (not dead and self.scene_known and mi is not None and mi.state == 2
                        and plan.action == "navigate" and plan.reason == "no_confirmed_target"
                        and not pol.focus and self.jumps.active is None and not plan.slot
                        and weapon_code not in (None, 13) and effective_sight == "hip"
                        and (getattr(view, "zoom", 0) or 0) <= 20)
            probe = self.jump_check.step(self.scene, snapshot, perception, lps,
                                         self.feed._local_entity, generation,
                                         eligible=eligible, ready_at=pol._next_jump)
            if probe is not None:
                plan = probe
                if plan.jump:
                    pol._next_jump = now + 1.8
        step_stage = getattr(self.runtime, "last_stage_ms", None) or {}
        cover_ms = 0.0
        route_ms = 0.0
        cover_q = None
        need_cover = False
        if (not dead and self.auto_navigate and self.scene_known and self.steer_fallback_enabled
                and camera is not None and snapshot.local is not None and hp is not None and hp > 0):
            need_cover = (plan.reason in ("low_hp", "watched")
                          or plan.reason == "reloading" and plan.action == "cover")
            if need_cover:
                pos_by_uid = {t.uid: t.pos for t in snapshot.remotes}
                threats_pos = [pos_by_uid[a.uid] for a in actors
                               if a.team == "enemy" and (a.hp is None or a.hp > 0) and a.uid in pos_by_uid]
                if not threats_pos and plan.reason != "reloading":
                    threats_pos = [tp[1] for tp in self._enemy_pos_mem.values()]
                if not threats_pos and plan.reason != "reloading":
                    try:
                        threats_pos = [sp[0] for sp in self.feed.shooter_positions(now, window=4.0)]
                    except Exception:
                        threats_pos = []
                if threats_pos:
                    try:
                        cover_started = perf_counter()
                        cover_q = self._find_hard_cover(now, snapshot.local.pos, camera, threats_pos)
                        cover_ms = (perf_counter() - cover_started) * 1000.0
                    except Exception:
                        cover_q = None
        if not dead and plan.action == "cover" and plan.reason == "reloading":
            plan = replace(plan, action="wait", reason="reloading")
        elif not dead and plan.action == "cover" and plan.reason == "empty":
            plan = replace(plan, action="reload", reason="empty")
        if plan.action == "reload" and (now - self.reload_control.sent < .9 or
                (slots and (not lps or now - lps["at"] > .2 or lps["ammo"] != local_ammo))):
            plan = Plan(now, "wait", "reload_wait")
        if (probe is None and self.steer_fallback_enabled and not dead and plan.reason != "results"
                and self.auto_navigate and self.scene_known
                and (cover_q is not None or plan.action == "navigate")
                and camera is not None and snapshot.local is not None):
            try:
                route_started = perf_counter()
                plan = self._route_navigation_plan(
                    now, camera, snapshot, actors, objective,
                    force_goal=cover_q, reason_label=("cover_move" if cover_q is not None else "route_steer"))
                route_ms = (perf_counter() - route_started) * 1000.0
            except Exception:
                self.nav_debug["route_error"] += 1
        requested_fire = plan.action == "fire"
        if (self.fire and not dead and focused and not manual and slots and primary_slot
                and slots[primary_slot-1] not in OPENING_RIFLES and pol.sniper_slot is not None):
            nearby = down = False
            distance = None
            if weapon.name in SNIPER_WEAPONS:
                # The policy keeps its lock on verify/guard ticks even when
                # the resulting wait plan carries no target or debug sample.
                uid = plan.target if plan.target is not None else (pol.lock[0] if pol.lock else None)
                distance = next((math.dist(camera.pos, t.pos) for t in snapshot.remotes
                                 if t.uid == uid and t.fresh(now, self.config.track_window)), None)
                down = (self.sniper.target is not None and
                        self.feed.remote_down(self.sniper.target, now))
                enemies = {a.uid for a in actors if a.team == "enemy" and a.hp != 0
                           and a.protected is not True}
                nearby = any(t.uid in enemies and t.fresh(now, .20) and math.dist(t.pos,camera.pos) < 30
                             and self.scene.visible(camera.pos, add(t.pos,(0.,2.,0.)))
                             for t in snapshot.remotes)
            plan = self.sniper.decide(pol, plan, primary_slot, lps, close_threat=nearby,
                                       distance=distance, target_down=down)
        if not self.config.manual_assist and plan.action != "wait" and plan.slot is None:
            if weapon.name == "knife" and not plan.reason.startswith("knife"):
                plan = replace(plan, slot=primary_slot)
            elif plan.action == "switch" and perception.spare is not None:
                from .weapon_profiles import GUN_NAMES
                spare_slot = next((i for i, code in enumerate(slots, 1)
                                   if GUN_NAMES.get(code) == perception.spare.name), None)
                plan = replace(plan, slot=spare_slot)
        if not self.config.manual_assist:
            plan = self.slot_control.resolve(plan, lps)
        elif plan.action not in ("wait", "aim", "fire") or plan.slot is not None:
            plan = Plan(now, "wait", plan.reason)
        if plan.action in ("fire", "reload") and (
                weapon is UNKNOWN_WEAPON or not self.slot_control.permits(
                    plan.action, lps, weapon_code, local_ammo, reloading)):
            plan = replace(plan, action="aim", reason="weapon_wait", press_ms=0, ads=False,
                           sustain=False, cooldown_ms=0, repeat_ms=None)
        if (not dead and plan.action == "wait" and plan.ads
                and plan.reason in ("guard", "verify")):
            plan = replace(plan, action="aim")
        if plan.action in ("aim", "fire") and weapon.name in SNIPER_WEAPONS:
            preserve_hold = self.config.manual_assist or pol.classic_autoplay
            flags = self.feed.local_flags(now, window=.25 if preserve_hold else .20) or {}
            scope_open = (view.orientation_time > self.slot_control.changed_at and
                          (effective_sight in ("green", "pso")
                           or bool(flags.get("iron_sight"))
                           or (getattr(view, "zoom", 0) or 0) > 20))
            if (self.fire and weapon_code == 6 and slots and plan.ads and not plan.slot
                    and not dead and focused and not manual):
                uid = plan.target if plan.target is not None else (pol.lock[0] if pol.lock else None)
                ready_scope = (scope_open and lps and 0 <= now-lps["at"] <= .25
                               and self.slot_control.permits("fire", lps, 6, local_ammo, reloading))
                plan = self.sniper.steady(plan, uid, snapshot.local, view, flags, lps, ready_scope,
                                           preserve_hold=preserve_hold)
            elif plan.action == "fire" and (not scope_open or not plan.ads):
                plan = replace(plan, action="aim", reason="ads_open", press_ms=0, cooldown_ms=0)
        if self.config.manual_assist:
            uid = plan.target if plan.target is not None else (pol.lock[0] if pol.lock else None)
            if manual or not focused or dead or plan.action not in ("aim", "fire"):
                plan = Plan(now, "wait", plan.reason if plan.action == "wait" else "no_control")
            elif (uid is None or weapon is UNKNOWN_WEAPON or weapon_code in (None, 13)
                  or not lps or lps["weapon"] != weapon_code):
                plan = Plan(now, "wait", "weapon_wait")
            elif now - lps["at"] > .25:
                # A delayed inventory update must not close and immediately
                # reopen the scope. Never sustain a press from stale ammo.
                plan = Plan(now, "aim", "weapon_wait", target=uid, weapon_code=weapon_code,
                            ads=bool(plan.ads and self._last_plan and self._last_plan.ads
                                     and self._last_plan.target == uid
                                     and self._last_plan.weapon_code == weapon_code))
            else:
                plan = replace(plan, keys=(), jump=False, crouch=False, sprint=False,
                               taps=(), target=uid, weapon_code=weapon_code)
        if requested_fire and plan.action != "fire" and fire_state_before[0] is not None:
            (pol.trigger, pol.peek, pol.peek_until,
             pol._last_fired_uid, pol._last_fired_at) = fire_state_before
        if not dead and (plan.action == "fire" or plan.sustain):
            plan = replace(plan, weapon_code=weapon_code)
        if not dead and plan.action == "fire":
            if weapon.name in SNIPER_WEAPONS:
                self.sniper.shot_at = now
                self.sniper.target = plan.target
            self._record_burst(now, weapon, plan.press_ms)
        if not dead and plan.action == "reload":
            self.reload_control.issued(now, lps)
        if (not dead and (plan.dx or plan.dy)
                and plan.action in ("aim", "fire", "navigate", "cover", "switch", "evade")):
            self._mouse_cmds.append((now, plan.dx, plan.dy))
        self._last_plan = plan
        self._record(plan)
        if (plan.action in ("aim", "fire", "evade") or plan.reason.startswith("sniper_")
                or plan.reason in ("verify", "guard", "unverified", "obstructed", "watched",
                                   "sniper_draw", "ads_open", "reloading")):
            dbg = dict(getattr(pol, "_last_debug", None) or {})
            lfl = self.feed.local_flags(now) or {}
            dbg.update({"at": round(now, 3), "plan": plan.action, "why": plan.reason,
                        "ads": plan.ads, "breath": plan.breath, "sustain": plan.sustain, "jump": plan.jump,
                        "px_dx": plan.dx, "px_dy": plan.dy, "mark_n": len(marks),
                        "weapon": weapon.name, "wcode": weapon_code,
                        "zoom": getattr(view, "zoom", None) if view is not None else None,
                        "iron": bool(lfl.get("iron_sight")),
                        "trigger_in": (round(pol.trigger - now, 3)
                                       if pol is not None and math.isfinite(getattr(pol, "trigger", float("-inf"))) else None)})
            self.fire_trace.append(dbg)
        total_ms = (perf_counter() - tick_started) * 1000.0
        stages = {
            **step_stage, **(getattr(pol, "_sub_ms", None) or {}),
            "total_ms": total_ms, "tactical_ms": tactical_ms, "chase_ms": chase_ms,
            "step_ms": step_ms, "route_ms": route_ms, "cover_ms": cover_ms,
            "astar_ms": self._last_astar_ms if route_ms else 0.0,
            "steer_ms": self._last_steer_ms if route_ms else 0.0,
        }
        for stage, elapsed in stages.items():
            if isinstance(elapsed, (int, float)) and elapsed > self._stage_max.get(stage, 0.0):
                self._stage_max[stage] = round(elapsed, 2)
        if total_ms > 120.0 or step_ms > 80.0 or route_ms > 80.0:
            sample = {key: round(value, 1) if isinstance(value, float) else value
                      for key, value in stages.items()}
            sample.update(at=round(now, 2), action=plan.action, reason=plan.reason)
            self._slow_ticks.append(sample)
        return plan

    def _scan_plan(self, now, yaw):
        """Hold at each 30-degree waypoint, then turn toward the next one."""
        if self._scan_base is None:
            self._scan_base = yaw
            self._scan_index = 0
            self._scan_hold_until = now + SCAN_HOLD_S
        if now < self._scan_hold_until:
            return Plan(now, "aim", "scan_hold")
        target = wrap(self._scan_base + SCAN_STEP_DEG * (self._scan_index + 1))
        error = wrap(target - yaw)
        if abs(error) <= SCAN_TOL_DEG:
            self._scan_index = (self._scan_index + 1) % round(360 / SCAN_STEP_DEG)
            self._scan_hold_until = now + SCAN_HOLD_S
            return Plan(now, "aim", "scan_hold")
        pixels = round(error / self.config.gain[0])
        pixels = max(-SCAN_MAX_PX, min(SCAN_MAX_PX, pixels))
        return Plan(now, "aim", "scan", dx=pixels)

    def _record(self, plan):
        if not plan.breath:
            self.sniper.hold = None
        if plan.action != "navigate" or not plan.reason.startswith("ladder_"):
            self.ladders.cancel(plan.at, cause=plan.action)
        if plan.action != "navigate":
            self._steer_history.clear()
            self._strafe_until = -1.
        if (self.jump_check is not None and self.jump_check.started is not None
                and not plan.reason.startswith("check_")):
            self.jump_check.stop("interrupted")
        if not plan.reason.startswith("jump_"):
            if self.jumps.active:
                self.nav_debug["jump_interrupted"] += 1
                self.jumps.retry_at = plan.at + 1.8
            self.jumps.cancel()
        self.actions[plan.action] += 1
        self.reasons[plan.reason] += 1

    def _own_bullet_calibration(self):
        from statistics import median
        luid = getattr(self.feed, "_local_uid", None)
        if luid is None:
            return {}
        fires = [(r["at"], r["weapon"]) for r in list(self.fire_trace)
                 if r.get("plan") == "fire" and r.get("weapon") and "at" in r]
        last = {}
        samples = {}
        for b in sorted(getattr(self.feed, "_bullets", ()),
                        key=lambda e: getattr(e, "at", 0.0)):
            if getattr(b, "owner", None) != luid or getattr(b, "instance", None) is None:
                continue
            inst, pos, at = b.instance, b.pos, b.at
            prev = last.get(inst)
            last[inst] = (at, pos)
            if prev is None or not (0.02 <= at - prev[0] <= 0.8):
                continue
            cand = [w for (t, w) in fires if 0 <= at - t <= 0.6]
            if not cand:
                continue
            d = math.sqrt(sum((a - c) ** 2 for a, c in zip(pos, prev[1])))
            sp = d / (at - prev[0])
            if sp < 50000:
                samples.setdefault(cand[-1], []).append(sp)
        return {w: {"n": len(v), "med": round(median(v), 1),
                    "p25": round(sorted(v)[len(v) // 4], 1),
                    "p75": round(sorted(v)[int(len(v) * 0.75)], 1)}
                for w, v in samples.items()}

    def summary(self):
        lps_now = (self.feed.local_player_state(self._ms / 1000.0, window=5.0)
                   if self._ms is not None else None)
        return {
            "fire": self.fire,
            "auto_navigate": self.auto_navigate,
            "scan": self.scan,
            "scene_known": self.scene_known,
            "level": self.level,
            "area": None if self.feed.map_info is None else self.feed.map_info.area,
            "area_resets": self._area_resets,
            "scene_setup_ms": list(self._scene_setup_ms),
            "fire_trace": list(self.fire_trace),
            "route_trace": list(self.route_trace),
            "late_topups_skipped": list(self.late_topups_skipped),
            "gain_est": [round(g, 5) for g in self._gain_est],
            "los_stats": dict(self.los_stats),
            "nav_debug": dict(self.nav_debug),
            "slow_ticks": list(self._slow_ticks),
            "stage_max": dict(self._stage_max),
            "bullet_speed_by_type": _bullet_speed_summary(getattr(self.feed, "_bullets", ())),
            "own_bullet_speeds": self._own_bullet_calibration(),
            "dead_diag": dict(self.dead_diag),
            "dead_samples": list(self.dead_samples),
            "local_adopt_count": getattr(self.feed, "_local_adopt_count", 0),
            "net_kills": self.net_kills,
            "kill_log": list(self.kill_log),
            "last_weapon_slots": (
                list(lps_now["weapon_slots"])
                if lps_now and lps_now.get("weapon_slots") is not None else None),
            "local_kills": None if self.feed.local_status(self._ms / 1000.0 if self._ms else 0.0) is None else self.feed.local_status(self._ms / 1000.0 if self._ms else 0.0).kills,
            "packets": dict(self.packets),
            "ticks": self.ticks,
            "actions": dict(self.actions),
            "reasons": dict(self.reasons),
            "ingest_errors": self.ingest_errors,
            "decoder": None if self._decoder is None else {
                "version": self._decoder.version, "diagnostics": {
                    "coalesced_kill_events": 0, "coalesced_local_kills": 0,
                    **self._decoder.diagnostics}},
            "tick_errors": self.tick_errors,
            "last_plan": None if self._last_plan is None else {
                "at": round(self._last_plan.at, 3),
                "action": self._last_plan.action,
                "reason": self._last_plan.reason,
                "status": self._last_plan.status,
                "target": self._last_plan.target,
            },
            "viewport": None if self._last_perception is None else {
                "hp": self._last_perception.local_hp,
                "ammo": self._last_perception.local_ammo,
                "reloading": self._last_perception.reloading,
                "weapon": self._last_perception.weapon.name,
                "calibrated": self._last_perception.weapon.calibrated,
                "focused": self._last_perception.focused,
                "ready": self._last_perception.ready,
                "marks": len(self._last_perception.marks),
                "actors": len(self._last_perception.actors),
            },
        }
