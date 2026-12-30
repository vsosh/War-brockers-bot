"""Join decoded positions, perception and tactics into safe motor plans.

The runtime never reads network bytes, files, or the browser. Callers feed it
decoded observations in the same shape as ``telemetry.Capture`` rows, plus an
explicit perception snapshot. Missing or stale evidence yields ``wait``.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass, replace
from inspect import Parameter, signature
from math import ceil, dist, isfinite
from typing import Iterable

from .ballistics import Body, Weapon
from .geometry import Point, Scene, point
from .model import Camera, Mark, Track, Tracks, Velocity, forward, wrap
from .navigation import Agent, Controller, Navigator, Route
from .policy import Decision, Policy, State

LOCAL_UID = -1
_POLICY_OPTIONS = (
    "assume_ready_when_clear", "allow_unprotected_by_time", "spawn_protection_s",
    "combat_strafe", "allow_track_preaim", "aim_max_px", "aim_settle_s",
    "fire_tolerance_px", "pre_aim_juke", "threat_base_angle", "threat_max_angle",
    "allow_network_fire", "body_target_height", "prefer_head",
    "aim_loop_gain", "net_engage_max_dist", "knife_enabled", "knife_slot",
    "knife_reach", "knife_approach_reach", "knife_head_height", "ads_enabled",
    "fine_aim_gain", "aim_radius_floor", "sniper_min_dist", "sniper_engage_max_dist",
    "prefer_network_targets", "adaptive_combat", "auto_fire", "manual_assist", "classic_autoplay",
)

_FIRE_EFFECT_CODES = frozenset((
    1, 2, 3, 9, 15, 16, 17, 28, 29, 51, 57, 63, 80, 81, 83, 86, 91,
))
_WEAPON_RANGE_CACHE = {}


def _threat_range_for_weapon(code):
    if code is None:
        return None
    if code not in _WEAPON_RANGE_CACHE:
        value = None
        try:
            from .weapon_profiles import GUN_NAMES, WEAPON_PROFILES
            name = GUN_NAMES.get(code)
            profile = WEAPON_PROFILES.get(name) if name else None
            if profile is not None:
                value = min(float(profile.reach), 300.0)
        except (ImportError, KeyError, TypeError, ValueError):
            value = None
        _WEAPON_RANGE_CACHE[code] = value
    return _WEAPON_RANGE_CACHE[code]


def _hp_units(value):
    """Keep any positive health alive while exposing an integer to policy."""
    if value <= 0:
        return 0
    return max(1, int(round(value)))


@dataclass(frozen=True)
class ActorInfo:
    """Per-actor facts that are not part of the confirmed position packet."""

    uid: int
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
        if type(self.uid) is not int:
            raise ValueError("Actor uid must be an integer")
        if self.team not in ("unknown", "ally", "enemy", "conflict"):
            raise ValueError("Unrecognized team")
        if self.facing is not None:
            point(self.facing)
        if self.hp is not None and (type(self.hp) is not int or self.hp < 0):
            raise ValueError("Invalid hp")
        if self.ammo is not None and (type(self.ammo) is not int or self.ammo < 0):
            raise ValueError("Invalid ammo")
        if self.protected is not None and type(self.protected) is not bool:
            raise ValueError("Invalid protection flag")
        if self.reloading is not None and type(self.reloading) is not bool:
            raise ValueError("Invalid reload flag")
        if self.weapon_range is not None and not (
            isfinite(self.weapon_range) and self.weapon_range >= 0
        ):
            raise ValueError("Invalid weapon range")
        if self.weapon is not None and (
            type(self.weapon) is not int or not 0 <= self.weapon <= 255
        ):
            raise ValueError("Invalid weapon")
        if self.vehicle_type is not None and (
            type(self.vehicle_type) is not int or not 0 <= self.vehicle_type <= 7
        ):
            raise ValueError("Invalid vehicle type")
        if self.last_shot_at is not None and not isfinite(self.last_shot_at):
            raise ValueError("Invalid last shot time")


@dataclass(frozen=True)
class Perception:
    """Vision and HUD facts for one instant, on the network clock in seconds."""

    at: float
    camera: Camera
    weapon: Weapon
    marks: tuple[Mark, ...] = ()
    actors: tuple[ActorInfo, ...] = ()
    projectiles: tuple[Body, ...] = ()
    local_hp: int | None = None
    local_ammo: int | None = None
    reloading: bool | None = None
    protected: bool | None = None
    focused: bool = False
    manual: bool = False
    ready: bool = False
    spare: Weapon | None = None
    latency: float = .12
    gain: tuple[float, float] = (.047, .047)
    kick: tuple[float, float] = (0., 0.)
    turn_gain: float = 1.0
    max_turn_deg: float = 180.0
    turn_deadband_deg: float = 0.0
    incoming_damage: bool = False
    automatic: bool = False
    raising_weapon: bool = False

    def __post_init__(self):
        if type(self.incoming_damage) is not bool:
            raise ValueError("Invalid incoming damage flag")
        if not (isfinite(self.turn_gain) and 0 < self.turn_gain <= 1
                and isfinite(self.max_turn_deg)
                and 0 < self.max_turn_deg <= 180
                and isfinite(self.turn_deadband_deg)
                and 0 <= self.turn_deadband_deg < 180):
            raise ValueError("Invalid turn control")


@dataclass(frozen=True)
class Snapshot:
    at: float
    local: Track | None
    remotes: tuple[Track, ...]


@dataclass(frozen=True)
class LocalView:
    """Local camera/input view decoded from outgoing ``0x81`` state."""

    at: float
    pos: Point
    yaw: float
    pitch: float
    roll: float
    heading: float
    button: int
    zoom: int
    flags: int
    flags2: int
    run_time_us: int
    vertical_speed: float
    simulation_source: int
    orientation_at: float | None = None

    def __post_init__(self):
        point(self.pos)
        if not all(isfinite(v) for v in (
            self.at, self.yaw, self.pitch, self.roll,
            self.heading, self.vertical_speed,
        )):
            raise ValueError("Invalid local view")
        if self.orientation_at is not None and (
                isinstance(self.orientation_at, bool)
                or not isinstance(self.orientation_at, (int, float))
                or not isfinite(self.orientation_at)):
            raise ValueError("Invalid local view orientation time")
        if any(abs(v) > 360.0 for v in (self.yaw, self.pitch, self.roll)):
            raise ValueError("Invalid local view angle")
        if not 0.0 <= self.heading <= 360.0:
            raise ValueError("Invalid local view heading")
        for value in (self.button, self.zoom, self.flags, self.flags2,
                      self.run_time_us, self.simulation_source):
            if type(value) is not int or value < 0:
                raise ValueError("Invalid local view field")

    @property
    def orientation_time(self):
        return self.at if self.orientation_at is None else self.orientation_at


@dataclass(frozen=True)
class PlayerStatus:
    """Decoded ``0x0a`` facts for one connection-local player alias."""

    at: float
    team: int
    hp: float
    max_hp: float
    weapon: int
    weapon2: int
    kills: int
    hit_direction: float

    def __post_init__(self):
        if type(self.team) is not int or self.team not in (0, 1, 2):
            raise ValueError("Invalid player team")
        if not all(isfinite(v) for v in (
            self.at, self.hp, self.max_hp, self.hit_direction,
        )) or self.hp < 0 or self.max_hp < 0:
            raise ValueError("Invalid player health")
        for value in (self.weapon, self.weapon2, self.kills):
            if type(value) is not int or not 0 <= value <= 255:
                raise ValueError("Invalid player field")


@dataclass(frozen=True)
class MapInfo:
    """Decoded ``0x12`` map/mode state."""

    at: float
    state: int
    area: int
    mode: int
    use_teams: bool
    game_time: float
    state_timer: float

    def __post_init__(self):
        for value in (self.state, self.area, self.mode):
            if type(value) is not int or value < 0:
                raise ValueError("Invalid map field")
        if type(self.use_teams) is not bool:
            raise ValueError("Invalid map teams flag")
        if not all(isfinite(v) for v in (self.at, self.game_time, self.state_timer)):
            raise ValueError("Invalid map clock")


@dataclass(frozen=True)
class BulletEvent:
    """One projectile observation from ``0x03``/``0x1b``/``0x32``."""

    at: float
    kind: int
    type: int | None
    pos: Point
    rotation: tuple[float, float, float]
    speed: float
    instance: int | None
    owner: int | None = None

    def __post_init__(self):
        if not isfinite(self.at) or self.kind not in (0x03, 0x1B, 0x32):
            raise ValueError("Invalid bullet event")
        if self.type is not None and (
            type(self.type) is not int or not 0 <= self.type <= 255
        ):
            raise ValueError("Invalid bullet type")
        if self.instance is not None and (
            type(self.instance) is not int or not 0 <= self.instance <= 65535
        ):
            raise ValueError("Invalid bullet instance")
        if self.owner is not None and (
            type(self.owner) is not int or not 0 <= self.owner <= 1 << 31
        ):
            raise ValueError("Invalid bullet owner")
        point(self.pos)
        if (not isinstance(self.rotation, (tuple, list))
                or len(self.rotation) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not isfinite(v) for v in self.rotation)):
            raise ValueError("Invalid bullet rotation")
        if (isinstance(self.speed, bool) or not isinstance(self.speed, (int, float))
                or not isfinite(self.speed) or not 0 <= self.speed <= 1000):
            raise ValueError("Invalid bullet speed")


class WorldFeed:
    """Maintain tracks and structured facts from timestamped observations.

    ``observe`` accepts rows shaped like ``world3d.telemetry.Capture`` output:
    ``ms``, ``connection``, ``direction`` (``"in"``/``"out"``), optional
    ``respawn``, ``positions`` as ``[[uid_or_None, x, y, z], ...]`` and the
    optional structured fields emitted by the current telemetry decoder:
    incoming ``entities``/``players``/``map``/``identity``/``bullets``/
    ``hits``/``deaths``/``effects`` and outgoing ``local``.  Rows without
    structured fields keep the old behavior.  Every field is validated before
    any state mutation, so a rejected row leaves the feed untouched.
    """

    def __init__(self, *, window=.5, actor_window=1.0, map_window=2.5,
                 orientation_window=1.0):
        if not isfinite(window) or not 0 < window <= 5:
            raise ValueError("Invalid track window")
        if not isfinite(actor_window) or not 0 < actor_window <= 10:
            raise ValueError("Invalid actor window")
        if not isfinite(map_window) or not 0 < map_window <= 60:
            raise ValueError("Invalid map window")
        if not isfinite(orientation_window) or not 0 < orientation_window <= 10:
            raise ValueError("Invalid orientation window")
        self.window = float(window)
        self.actor_window = float(actor_window)
        self.map_window = float(map_window)
        self.orientation_window = float(orientation_window)
        self.generation = 0
        self._generation_log = []
        self._observed_generations = []
        self.reset()

    def reset(self, at=None, *, new_connection=False):
        """Clear the world, retaining timed history within the same stream."""
        ms = None if at is None else self._ms(self._number(at, "reset time") * 1000)
        self._connection = None
        self._last_ms = ms
        self._seen_connection = False
        self._map = None
        self._map_key = None
        self._identity_key = None
        self._local_uid = None
        self._local_dead = False
        self._local_dead_at = None
        self._local_adopt_count = 0
        if new_connection:
            self._generation_log.clear()
        self._clear_world(clear_map=True, clear_identity=True, at=at)

    def _clear_world(self, *, clear_map=False, clear_identity=False,
                     keep_teams=False, at=None):
        self._tracks = Tracks(self.window)
        self._local = None
        self._local_velocity = Velocity()
        self._local_entity = None
        self._server_positions = deque(maxlen=128)
        self._local_entity_velocity = Velocity()
        self._local_view = None
        self._local_flags = None
        self._local_views = deque(maxlen=512)
        self._entities = {}
        self._players = {}
        self._player_states = {}
        self._last_pos_by_uid = {}
        self._down_at = {}
        self._all_slot_pos = {}
        self._ps_recent = {}
        self._last_ps_autodetect = -10.0
        # A guessed slot, unlike a server identity, belongs to one life.
        if self._identity_key is None:
            self._local_uid = None
            self._local_team = None
        if not keep_teams:
            self._team_cache = {}
            self._team_seen_at = {}
            self._local_team = None
        self._bullets = []
        self._hits = []
        self._effects = []
        self._kill_events = []
        self._local_dead = False
        self._local_dead_at = None
        if clear_map:
            self._map = None
            self._map_key = None
        if clear_identity:
            self._local_uid = None
            self._identity_key = None
        self.generation += 1
        if at is not None:
            self._generation_log.append((float(at), self.generation))

    def generation_at(self, now):
        """Return the feed generation that was current at server time ``now``.

        ``None`` means the time precedes the first observed packet of the
        current connection, so a capture at that time cannot belong to any
        observed epoch.
        """
        now = self._number(now, "generation time")
        for at, generation in reversed(self._generation_log):
            if now + 1e-9 >= at:
                return generation
        return None

    def generation_changes_since(self, generation):
        """Return the timed generation boundaries after ``generation``."""
        changes = []
        for at, current in reversed(self._generation_log):
            if current <= generation:
                break
            changes.append((at, current))
        return tuple(reversed(changes))

    def first_observed_generation_after(self, generation):
        """Find the first world observed after a goal was set without one."""
        index = bisect_right(self._observed_generations, generation)
        if index < len(self._observed_generations):
            return self._observed_generations[index]
        return None

    @property
    def connection(self):
        return self._connection

    @property
    def observation_ms(self):
        """Return the clock floor from the latest observation or timed reset."""
        return self._last_ms

    @property
    def local_uid(self):
        return self._local_uid

    def set_local_uid(self, uid):
        """Adopt a fallback only for streams missing the 0x01 identity."""
        if type(uid) is not int or self._identity_key is not None:
            return
        changed = self._local_uid != uid
        self._local_uid = uid
        if changed:
            self._local_adopt_count += 1
        st = self._players.get(uid)
        self._local_team = self._team_cache.get(uid) if st is None else st.team
        if st is not None:
            self._local_dead = st.hp <= 0
            self._local_dead_at = None if st.hp > 0 else st.at

    def recover_local_from_view(self, now):
        if self._identity_key is not None or self.local_status(now, window=0.8) is not None:
            return False
        view = self.view(now)
        if view is None:
            return False
        uid = self.find_uid_near_position(view.pos, now, window=1.6, max_dist=3.2)
        if uid is None or uid == self._local_uid:
            return False
        self.set_local_uid(uid)
        return True

    def find_uid_near_position(self, pos, now, *, window=1.5, max_dist=1.6):
        cands = []
        for uid, (pt, p) in list(self._all_slot_pos.items()):
            if not (0 <= now - pt <= window):
                continue
            state = self._player_states.get(uid)
            if (self._fresh_player(uid, now, window) is None
                    and (state is None or not self._fresh(state[0], now, window))):
                continue
            d = sum((a - b) ** 2 for a, b in zip(p, pos)) ** 0.5
            if d <= max_dist:
                cands.append((d, uid))
        cands.sort()
        if not cands:
            return None
        if len(cands) > 1 and cands[0][0] * 2.0 >= cands[1][0] and cands[0][0] > 0.25:
            return None
        return cands[0][1]

    def clear_local_death_latch(self):
        self._local_dead = False
        self._local_dead_at = None

    @property
    def local_dead(self):
        """Whether a server-confirmed local death is still latched.

        The latch survives actor-status expiry so a dead player keeps getting
        a respawn-capable ``wait/dead`` plan until a positive status or a
        world reset clears it.
        """
        return self._local_dead

    @property
    def map_info(self):
        return self._map

    @staticmethod
    def _number(value, name):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid {name}")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Invalid {name}") from None
        if not isfinite(number):
            raise ValueError(f"Invalid {name}")
        return number

    @staticmethod
    def _integer(value, name, *, maximum=None):
        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid {name}")
        if maximum is not None and value > maximum:
            raise ValueError(f"Invalid {name}")
        return value

    def _positions(self, raw, direction):
        if raw is None:
            return ()
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Positions must be a sequence")
        out = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 4:
                raise ValueError("Each position is [uid_or_None, x, y, z]")
            uid, x, y, z = item
            if uid is not None and (type(uid) is not int or uid == LOCAL_UID):
                raise ValueError("Invalid remote uid")
            x, y, z = point((x, y, z))
            if direction == "out" and uid is not None:
                raise ValueError("Outbound local position must use uid=None")
            out.append((uid, (x, y, z)))
        return tuple(out)

    def _local_fields(self, data, at):
        if not isinstance(data, dict):
            raise ValueError("Local view must be an object")
        pos = data.get("pos")
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise ValueError("Local view needs pos")
        pos = point(pos)
        if not any(abs(v) > 1e-4 for v in pos):
            # The client sends an all-zero 0x81 block before the first spawn.
            # Treat it as a placeholder instead of a world position.
            return None
        return LocalView(
            at=at,
            pos=pos,
            yaw=self._number(data.get("yaw"), "yaw"),
            pitch=self._number(data.get("pitch"), "pitch"),
            roll=self._number(data.get("roll"), "roll"),
            heading=self._number(data.get("heading"), "heading"),
            button=self._integer(data.get("button"), "button", maximum=255),
            zoom=self._integer(data.get("zoom"), "zoom", maximum=255),
            flags=self._integer(data.get("flags"), "flags", maximum=255),
            flags2=self._integer(data.get("flags2"), "flags2", maximum=255),
            run_time_us=self._integer(data.get("run_time_us"), "run time"),
            vertical_speed=self._number(data.get("vertical_speed"), "vertical speed"),
            simulation_source=self._integer(
                data.get("simulation_source"), "simulation source", maximum=255),
        )

    def _identity_fields(self, data):
        if not isinstance(data, dict):
            raise ValueError("Identity must be an object")
        local = self._integer(data.get("local"), "local alias", maximum=1 << 31)
        version = self._integer(data.get("version"), "protocol version",
                                maximum=1024)
        area = self._integer(data.get("area"), "area", maximum=255)
        if not version:
            raise ValueError("Invalid identity")
        return local, version, area

    def _map_fields(self, data, at):
        if not isinstance(data, dict):
            raise ValueError("Map state must be an object")
        use_teams = data.get("use_teams")
        if type(use_teams) is not bool:
            raise ValueError("Invalid map teams flag")
        return MapInfo(
            at=at,
            state=self._integer(data.get("state"), "map state", maximum=255),
            area=self._integer(data.get("area"), "area", maximum=255),
            mode=self._integer(data.get("mode"), "mode", maximum=255),
            use_teams=use_teams,
            game_time=self._number(data.get("game_time"), "game time"),
            state_timer=self._number(data.get("state_timer"), "state timer"),
        )

    def _players_fields(self, raw, at):
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Players must be a sequence")
        out = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 8:
                raise ValueError("Each player needs 8 fields")
            uid = self._integer(item[0], "player uid")
            team = item[1]
            hp = self._number(item[2], "hp")
            max_hp = self._number(item[3], "max hp")
            weapon = self._integer(item[4], "weapon")
            weapon2 = self._integer(item[5], "weapon2")
            kills = self._integer(item[6], "kills")
            hit_direction = self._number(item[7], "hit direction")
            status = PlayerStatus(at, team, hp, max_hp, weapon, weapon2,
                                  kills, hit_direction)
            out.append((uid, status))
        return out

    def _player_states_fields(self, raw):
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Player states must be a sequence")
        bool_keys = ("reloading", "protected", "active", "crouching", "visible", "healing")
        int_keys = ("ammo", "capacity", "ev_type", "weapon", "kills", "fire_mode", "grenades")
        out = []
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("Player state must be an object")
            uid = self._integer(item.get("uid"), "player state uid")
            for key in bool_keys:
                if type(item.get(key)) is not bool:
                    raise ValueError(f"Player state {key} must be bool")
            for key in ("free_fall", "parachute", "jump_higher"):
                if key in item and type(item[key]) is not bool:
                    raise ValueError(f"Player state {key} must be bool")
            for key in int_keys:
                self._integer(item.get(key), f"player state {key}", maximum=65535)
            for key, hi in (("reload_timer", 1000.0), ("vel", 100000.0)):
                val = self._number(item.get(key), f"player state {key}")
                if not 0 <= val <= hi:
                    raise ValueError(f"Player state {key} out of range")
            state = dict(item)
            if "weapon_slots" in state:
                slots = state["weapon_slots"]
                if not isinstance(slots, (tuple, list)) or len(slots) != 7:
                    raise ValueError("Expected seven weapon slots")
                state["weapon_slots"] = tuple(
                    self._integer(code, "weapon slot", maximum=255) for code in slots)
            out.append((uid, state))
        return out

    def _local_flags_fields(self, data, at):
        if not isinstance(data, dict) or not data or not all(
                type(v) is bool for v in data.values()):
            raise ValueError("Local flags must be a bool map")
        return at, dict(data)

    def _entities_fields(self, raw):
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Entities must be a sequence")
        out = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 9:
                raise ValueError("Each entity needs 9 fields")
            uid = self._integer(item[0], "entity uid")
            pos = point(item[1:4])
            angles = tuple(self._number(v, "entity angle") for v in item[4:9])
            if any(abs(v) > 360.0 for v in angles):
                raise ValueError("Entity angle out of range")
            out.append((uid, pos, angles))
        return out

    def _deaths_fields(self, raw):
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Deaths must be a sequence")
        out = set()
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("Each death is [victim_alias, cause]")
            out.add((
                self._integer(item[0], "death victim alias", maximum=1 << 31),
                self._integer(item[1], "death cause", maximum=255),
            ))
        return out

    def _revived_fields(self, raw):
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Revived must be a sequence")
        out = set()
        for item in raw:
            out.add(self._integer(item, "revived alias", maximum=1 << 31))
        return out

    def _bullets_fields(self, raw, at):
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Bullets must be a sequence")
        out = []
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("Each bullet must be an object")
            kind = self._integer(item.get("kind"), "bullet kind", maximum=255)
            if kind not in (0x03, 0x1B, 0x32):
                raise ValueError("Unsupported bullet kind")
            kind_type = item.get("type")
            if kind_type is not None:
                kind_type = self._integer(kind_type, "bullet type", maximum=255)
            instance = item.get("instance")
            if instance is not None:
                instance = self._integer(instance, "bullet instance", maximum=65535)
            pos = item.get("pos")
            rotation = item.get("rotation")
            if (not isinstance(pos, (list, tuple)) or len(pos) != 3
                    or not isinstance(rotation, (list, tuple)) or len(rotation) != 3):
                raise ValueError("Invalid bullet geometry")
            speed = self._number(item.get("speed"), "bullet speed")
            if not 0 <= speed <= 1000:
                raise ValueError("Bullet speed out of range")
            out.append(BulletEvent(
                at=at,
                kind=kind,
                type=kind_type,
                pos=point(pos),
                rotation=tuple(self._number(v, "bullet rotation") for v in rotation),
                speed=speed,
                instance=instance,
                owner=item.get("owner"),
            ))
        return out

    def _hits_fields(self, raw):
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Hits must be a sequence")
        out = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 4:
                raise ValueError("Each hit is [subtype, x, y, z]")
            out.append((self._integer(item[0], "hit subtype", maximum=255),
                        point(item[1:4])))
        return out

    def _effects_fields(self, raw):
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Effects must be a sequence")
        out = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 5:
                raise ValueError("Each effect is [code, source, x, y, z]")
            code = self._integer(item[0], "effect code", maximum=255)
            source = item[1]
            if source is not None:
                source = self._integer(source, "effect source", maximum=1 << 31)
            out.append((code, source, point(item[2:5])))
        return out

    def _kill_events_fields(self, raw):
        if not isinstance(raw, (list, tuple)):
            raise ValueError("Kill events must be a sequence")
        out = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ValueError("Each kill event is [victim, killer, cause]")
            victim = self._integer(item[0], "kill victim", maximum=1 << 31)
            killer = item[1]
            if killer is not None:
                killer = self._integer(killer, "kill killer", maximum=1 << 31)
            cause = self._integer(item[2], "kill cause", maximum=255)
            out.append((victim, killer, cause))
        return out

    def _update_local(self, p, t):
        previous = self._local
        velocity = self._local_velocity.estimate(
            LOCAL_UID, p, t,
            previous.velocity if previous is not None else (0., 0., 0.))
        self._local = Track(LOCAL_UID, p, t, velocity, team="ally")

    @staticmethod
    def _ms(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Invalid timestamp")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Invalid timestamp") from None
        if not isfinite(number):
            raise ValueError("Invalid timestamp")
        return number

    def _mark_local_dead(self, at):
        existing = self._players.get(self._local_uid)
        if existing is not None:
            status = replace(existing, at=max(existing.at, at), hp=0.0)
        else:
            status = PlayerStatus(at, 0, 0.0, 0.0, 0, 0, 0, 0.0)
        self._players[self._local_uid] = status
        self._local_dead = True
        self._local_dead_at = at

    def observe(self, packet):
        """Consume one decoded row; ignore rows without positions or fields.

        A new connection resets all tracks and structured facts.  Time may be
        negative (video-relative captures before frame zero) but must not move
        backwards on one connection.  All input is validated before any state
        mutation so a rejected row cannot partially change the feed.
        """
        if not isinstance(packet, dict):
            raise ValueError("Observation must be a dict")
        if packet.get("connection") is None:
            raise ValueError("Observation needs a connection")
        direction = packet.get("direction")
        if direction not in ("in", "out"):
            raise ValueError("Unknown observation direction")
        if direction == "in" and packet.get("local") is not None:
            raise ValueError("Local view is only valid outbound")
        if direction == "in" and packet.get("local_flags") is not None:
            raise ValueError("Local flags are only valid outbound")
        incoming = ("identity", "map", "players", "player_states", "bullets",
                    "entities", "deaths", "revived", "effects", "hits",
                    "kill_events", "all_positions")
        if direction == "out" and any(packet.get(key) is not None
                                      for key in incoming):
            raise ValueError("Incoming field on outbound observation")
        ms = self._ms(packet.get("ms"))
        respawn = packet.get("respawn", False)
        if type(respawn) is not bool:
            raise ValueError("Invalid respawn flag")
        connection = packet["connection"]
        changed_connection = self._seen_connection and connection != self._connection
        if (not changed_connection and self._last_ms is not None
                and ms < self._last_ms):
            raise ValueError("Non-monotone observation")
        t = ms / 1000.0

        identity = (None if packet.get("identity") is None
                    else self._identity_fields(packet["identity"]))
        map_new = (None if packet.get("map") is None
                   else self._map_fields(packet["map"], t))
        players = ([] if packet.get("players") is None
                   else self._players_fields(packet["players"], t))
        player_states = ([] if packet.get("player_states") is None
                         else self._player_states_fields(packet["player_states"]))
        local_flags = (None if packet.get("local_flags") is None
                       else self._local_flags_fields(packet["local_flags"], t))
        bullets = ([] if packet.get("bullets") is None
                   else self._bullets_fields(packet["bullets"], t))
        entities = ([] if packet.get("entities") is None
                    else self._entities_fields(packet["entities"]))
        deaths = (set() if packet.get("deaths") is None
                  else self._deaths_fields(packet["deaths"]))
        revived = (set() if packet.get("revived") is None
                   else self._revived_fields(packet["revived"]))
        hits = ([] if packet.get("hits") is None
                else self._hits_fields(packet["hits"]))
        effects = ([] if packet.get("effects") is None
                   else self._effects_fields(packet["effects"]))
        kill_events = ([] if packet.get("kill_events") is None
                       else self._kill_events_fields(packet["kill_events"]))
        local_view = (None if packet.get("local") is None
                      else self._local_fields(packet["local"], t))
        positions = self._positions(packet.get("positions"), direction)
        all_positions = ([] if packet.get("all_positions") is None
                         else self._positions(packet["all_positions"], direction))
        if direction == "out" and len(positions) > 1:
            raise ValueError("Outbound observation requires one local position")

        if not self._seen_connection or changed_connection:
            self.reset(at=t, new_connection=changed_connection)
            self._seen_connection = True
            self._connection = connection
            self._observed_generations.append(self.generation)
        self._last_ms = ms

        epoch_reset = False
        if respawn:
            self._clear_world(keep_teams=True, at=t)
            epoch_reset = True

        if identity is not None:
            local_uid, version, area = identity
            key = local_uid, version, area
            if self._identity_key is None:
                if self._local_uid is not None and self._local_uid != local_uid:
                    self._clear_world(at=t)
                    epoch_reset = True
                self._identity_key = key
            elif key != self._identity_key:
                self._clear_world(clear_map=True, at=t)
                self._identity_key = key
                epoch_reset = True
            self._local_uid = local_uid
            self._local_team = self._team_cache.get(local_uid)

        if map_new is not None:
            key = map_new.state, map_new.area
            if self._map_key is not None and key != self._map_key:
                self._clear_world(clear_map=False, at=t)
                epoch_reset = True
            self._map = map_new
            self._map_key = key

        # A same-map respawn usually appears only as a positive 0x0a status
        # after a death event or a zero-HP status record; there is no respawn
        # flag in the live decoder.  Advance the world generation before any
        # tick can move toward the previous life's goal.  ``revived`` covers
        # a death and a positive status carried by the same wire message,
        # where the final decoder state alone would hide the death->alive
        # transit.
        local_final = None
        if self._local_uid is not None:
            for uid, status in players:
                if uid == self._local_uid:
                    local_final = status
        local_revived = (self._local_uid is not None
                         and self._local_uid in revived)
        if ((local_revived
             or (local_final is not None and local_final.hp > 0
                 and self._local_dead))
                and not epoch_reset):
            self._clear_world(keep_teams=True, at=t)
            epoch_reset = True
        # A coalesced death may leave only a position echo, or only fresh
        # health. Discard both halves of the old life before observing either.
        if kill_events or revived:
            transitions = revived.union(victim for victim, _, _ in kill_events)
            transitions.difference_update(victim for victim, _ in deaths)
            for uid in transitions:
                if uid != self._local_uid:
                    self._forget_remote_life(uid, t)
        for uid, status in players:
            self._players[uid] = status
            if uid != self._local_uid and status.hp <= 0:
                self._down_at[uid] = t
                self._last_pos_by_uid.pop(uid, None)
            self._team_cache[uid] = status.team
            self._team_seen_at[uid] = status.at
        for uid, state in player_states:
            self._player_states[uid] = (t, state)
        if local_flags is not None:
            self._local_flags = local_flags
        if local_final is not None:
            self._local_team = local_final.team
            if local_final.hp > 0:
                self._local_dead = False
                self._local_dead_at = None
            else:
                self._local_dead = True
                self._local_dead_at = t
        elif local_revived:
            self._local_dead = False
            self._local_dead_at = None

        if self._identity_key is None and player_states:
            for uid, _state in player_states:
                self._ps_recent.setdefault(uid, []).append(t)
            for k in list(self._ps_recent):
                dq = self._ps_recent[k]
                cutoff = t - 3.0
                while dq and dq[0] < cutoff:
                    del dq[0]
                if not dq:
                    del self._ps_recent[k]
            if t - self._last_ps_autodetect >= 0.4 and self._ps_recent:
                self._last_ps_autodetect = t
                ranked = sorted(
                    ((len(dq), uid) for uid, dq in self._ps_recent.items()),
                    key=lambda item: (-item[0], item[1]))
                top_n, top_uid = ranked[0]
                second_n = ranked[1][0] if len(ranked) > 1 else 0
                cur_n = len(self._ps_recent.get(self._local_uid, ())) if self._local_uid is not None else 0
                if (top_n >= 12 and top_n >= 2.5 * max(1, second_n)
                        and (self._local_uid is None or self._local_uid != top_uid)
                        and (self._local_uid is None or top_n >= 2.5 * max(1, cur_n))):
                    self.set_local_uid(top_uid)

        if bullets:
            self._bullets.extend(bullets)
            if len(self._bullets) > 256:
                self._bullets = self._bullets[-256:]
        if hits:
            self._hits.extend((t, subtype, pos) for subtype, pos in hits)
            self._hits = self._hits[-256:]
        if effects:
            self._effects.extend((t, code, source, pos)
                                 for code, source, pos in effects)
            self._effects = self._effects[-256:]
        if kill_events:
            self._kill_events.extend((t, victim, killer, cause)
                                     for victim, killer, cause in kill_events)
            self._kill_events = self._kill_events[-256:]

        entity_positions = {}
        local_entity = None
        for uid, pos, angles in entities:
            if uid == self._local_uid:
                previous = self._local_entity
                velocity = self._local_entity_velocity.estimate(
                    LOCAL_UID, pos, t,
                    previous.velocity if previous is not None else (0., 0., 0.))
                local_entity = Track(LOCAL_UID, pos, t, velocity, team="ally")
                continue
            self._entities[uid] = (t, *angles)
            entity_positions[uid] = pos
        if local_entity is not None:
            self._local_entity = local_entity
            self._server_positions.append((t, local_entity.pos))

        dead = set()
        for victim, _ in deaths:
            dead.add(victim)
            self._all_slot_pos.pop(victim, None)
            self._ps_recent.pop(victim, None)
            if self._local_uid is not None and victim == self._local_uid:
                self._mark_local_dead(t)
                continue
            if victim in entity_positions:
                # A later 0x02 in the same row re-creates the entity; the
                # decoder already cancelled that death.  Keep raw rows safe.
                dead.discard(victim)
                continue
            self._forget_remote_life(victim, t)
            entity_positions.pop(victim, None)

        if local_view is not None:
            self._local_view = local_view
            # Raw outbound samples carry both orientation and position at t.
            if self._local_views and self._local_views[-1].orientation_time == t:
                self._local_views[-1] = local_view
            else:
                self._local_views.append(local_view)

        if direction == "out":
            if positions:
                p = positions[0][1]
            elif local_view is not None:
                p = local_view.pos
            else:
                return
            self._update_local(p, t)
            return

        remotes = {
            uid: p for uid, p in positions
            if uid is not None and uid != self._local_uid and uid not in dead
        }
        for uid, p in entity_positions.items():
            if uid != self._local_uid and uid not in dead:
                remotes[uid] = p
        for uid, p in all_positions:
            if uid is not None and uid not in dead:
                self._all_slot_pos[uid] = (t, tuple(p))
        # Decoder.entities already contains the final valid positions for
        # this epoch, including single 0x02 records and reconstructed deltas.
        for uid, p, _angles in entities:
            if uid not in dead:
                self._all_slot_pos[uid] = (t, p)
        self.recover_local_from_view(t)
        for k in list(self._last_pos_by_uid):
            if t - self._last_pos_by_uid[k][0] > 20.0:
                del self._last_pos_by_uid[k]
        if not positions and not entity_positions:
            return
        self._tracks.observe(
            dict(ms=ms, connection=connection,
                 positions=[[uid, *p] for uid, p in remotes.items()],
                 respawn=False)
        )
        for uid, p in remotes.items():
            if not self.remote_down(uid, t):
                self._last_pos_by_uid[uid] = (t, tuple(p))

    def closest_server_distance(self, goal, start, end):
        """Minimum distance across actual local entity samples in this life."""
        return min((dist(pos, goal) for at, pos in self._server_positions
                    if start <= at <= end), default=None)

    def snapshot(self, now):
        if isinstance(now, bool) or not isinstance(now, (int, float)):
            raise ValueError("Invalid snapshot time")
        if not isfinite(now):
            raise ValueError("Invalid snapshot time")
        now = float(now)
        local = (
            self._local
            if self._local is not None and self._local.fresh(now, self.window)
            else None
        )
        if (local is None and self._local_entity is not None
                and self._local_entity.fresh(now, self.window)):
            # The client sends 0x81 on input events, not continuously.  The
            # incoming 0x02 for the same local slot is server-authoritative
            # and keeps the ground position fresh between 0x81 updates.
            local = self._local_entity
        remotes = tuple(
            sorted(
                (t for t in self._tracks.items.values()
                 if t.fresh(now, self.window) and t.uid != self._local_uid),
                key=lambda t: t.uid,
            )
        )
        return Snapshot(now, local, remotes)

    def _fresh(self, at, now, limit):
        return 0 <= now - at <= limit

    def view(self, now):
        """Return the freshest local camera/input view, or ``None``.

        When the 0x81 position update is stale but a local 0x02 entity
        update is fresh, use the fresh entity position while keeping the
        orientation only if the 0x81 orientation is still fresh.
        """
        now = self._number(now, "view time")
        view = self._local_view
        if view is not None and self._fresh(view.at, now, self.window):
            return view
        if (view is not None
                and self._fresh(view.orientation_time, now, self.orientation_window)
                and self._local_entity is not None
                and self._fresh(self._local_entity.at, now, self.window)):
            return replace(
                view,
                at=self._local_entity.at,
                pos=self._local_entity.pos,
                orientation_at=view.orientation_time,
            )
        return None

    def view_at(self, at, *, max_gap=0.25):
        """Interpolate a capture pose or hold the nearest recent sample."""
        at = self._number(at, "view time")
        max_gap = self._number(max_gap, "view gap")
        if max_gap < 0:
            raise ValueError("Invalid view gap")
        generation = self.generation_at(at)
        if generation is not None and generation != self.generation:
            return None
        views = self._local_views
        index = bisect_left(views, at, key=lambda view: view.orientation_time)
        before = views[index - 1] if index else None
        after = views[index] if index < len(views) else None
        if before is not None and at - before.orientation_time > max_gap:
            before = None
        if after is not None and after.orientation_time - at > max_gap:
            after = None
        if before is None and after is None:
            return None
        if before is None or after is None or at == after.orientation_time:
            return replace(after or before, at=at, orientation_at=at)

        weight = ((at - before.orientation_time)
                  / (after.orientation_time - before.orientation_time))
        return replace(
            before if weight < .5 else after,
            at=at,
            orientation_at=at,
            yaw=wrap(before.yaw + weight * wrap(after.yaw - before.yaw)),
            pitch=before.pitch + weight * (after.pitch - before.pitch),
            roll=before.roll + weight * (after.roll - before.roll),
            pos=tuple(a + weight * (b - a)
                      for a, b in zip(before.pos, after.pos, strict=True)),
        )

    def camera(self, now, *, focal, eye=(0., 0., 0.), cx=638., cy=360.):
        """Build a Camera from the local view with an explicit eye offset."""
        view = self.view(now)
        if view is None:
            return None
        eye = point(eye)
        pos = tuple(a + b for a, b in zip(view.pos, eye))
        return Camera(pos, view.yaw, -view.pitch, view.at, focal, cx, cy)

    def local_status(self, now, window=None):
        """Return local 0x0a status within the requested age limit."""
        now = self._number(now, "status time")
        limit = self.actor_window if window is None else self._number(window, "window")
        if limit <= 0:
            raise ValueError("Invalid status window")
        return self._fresh_player(self._local_uid, now, limit)

    def local_player_state(self, now, window=None):
        if self._local_uid is None:
            return None
        entry = self._player_states.get(self._local_uid)
        limit = self.actor_window if window is None else self._number(window, "window")
        if limit <= 0:
            raise ValueError("Invalid player state window")
        if entry is None or not self._fresh(entry[0], now, limit):
            return None
        return {**entry[1], "at": entry[0]}

    def _forget_remote_life(self, uid, t):
        self._down_at[uid] = t
        self._all_slot_pos.pop(uid, None)
        self._ps_recent.pop(uid, None)
        self._last_pos_by_uid.pop(uid, None)
        self._tracks.forget(uid)
        self._entities.pop(uid, None)
        self._players.pop(uid, None)
        self._player_states.pop(uid, None)

    def remote_down(self, uid, now):
        """A position echo alone cannot prove that a killed slot respawned."""
        death = self._down_at.get(uid)
        if death is None or death > now:
            return False
        state = self._players.get(uid)
        pos = self._tracks.items.get(uid)
        # Both observations may follow the event within the same message.
        return not (state and death <= state.at <= now and state.hp > 0
                    and pos and death <= pos.at <= now)

    def shooter_positions(self, now, window=6.0):
        now = self._number(now, "shooter time")
        window = self._number(window, "shooter window")
        last_t = {}
        for et, code, source, _pos in self._effects[-256:]:
            if (source is not None and source != self._local_uid
                    and code in _FIRE_EFFECT_CODES and 0 <= now - et <= window):
                if last_t.get(source) is None or et > last_t[source]:
                    last_t[source] = et
        out = []
        for uid, t_shot in last_t.items():
            if self.remote_down(uid, now) or t_shot <= self._down_at.get(uid, float("-inf")):
                continue
            side = self._team_side(uid, now)
            if side == "ally":
                continue
            lp = self._last_pos_by_uid.get(uid)
            if lp is None or not (0 <= now - lp[0] <= max(15.0, window + 4.0)):
                continue
            out.append((lp[1], t_shot, uid))
        out.sort(key=lambda item: -item[1])
        return tuple(out)

    def local_flags(self, now, window=None):
        limit = max(1.0, self.window) if window is None else self._number(window, "window")
        if limit <= 0 or self._local_flags is None:
            return None
        if not self._fresh(self._local_flags[0], now, limit):
            return None
        return dict(self._local_flags[1])

    def _fresh_player(self, uid, now, window=None):
        if uid is None:
            return None
        limit = self.actor_window if window is None else window
        status = self._players.get(uid)
        if status is None or not self._fresh(status.at, now, limit):
            return None
        return status

    def _map_at(self, now):
        if self._map is None:
            return None
        if self._map.at > now + 1e-9:
            return None
        if now - self._map.at > self.map_window:
            return None
        return self._map

    def _team_side(self, uid, now):
        if self._local_uid is not None and uid == self._local_uid:
            return "ally"
        map_info = self._map_at(now)
        if map_info is None or self._local_uid is None:
            return "unknown"
        if not map_info.use_teams:
            # FFA/BR: every other remote player is hostile even before a
            # 0x0a record for that slot has arrived.
            return "enemy"
        team = self._team_cache.get(uid)
        if (self._local_team in (1, 2) and team in (1, 2)
                and self._team_seen_at[self._local_uid] <= now
                and self._team_seen_at[uid] <= now):
            return "ally" if team == self._local_team else "enemy"
        return "unknown"

    def actor_infos(self, now):
        """Return ActorInfo for fresh structured facts about tracked remotes."""
        now = self._number(now, "actor time")
        infos = []
        last_shot = {}
        for et, code, source, _ in self._effects[-256:]:
            if (source is not None and code in _FIRE_EFFECT_CODES
                    and 0 <= now - et <= 6.0):
                last_shot[source] = max(last_shot.get(source, float("-inf")), et)
        for track in self.snapshot(now).remotes:
            uid = track.uid
            player = self._fresh_player(uid, now)
            meta = self._entities.get(uid)
            if meta is not None and not self._fresh(meta[0], now, self.actor_window):
                meta = None
            side = self._team_side(uid, now)
            if player is None and meta is None and side == "unknown":
                continue
            ps_entry = self._player_states.get(uid)
            ps = (ps_entry[1] if ps_entry is not None
                  and self._fresh(ps_entry[0], now, self.actor_window) else None)
            ev_type = None if ps is None else ps.get("ev_type")
            facing = None
            if meta is not None:
                _, pitch, roll, yaw, turret, gun_pitch = meta
                yaw_aim = wrap(yaw + turret) if ev_type not in (None, 3) else wrap(yaw)
                facing = forward(yaw_aim, -gun_pitch)
            hp = None if player is None else _hp_units(player.hp)
            if self.remote_down(uid, now):
                hp = 0
            weapon = None if player is None else player.weapon
            infos.append(ActorInfo(
                uid=uid,
                team=side,
                hp=hp,
                facing=facing,
                reloading=None if ps is None else ps.get("reloading"),
                ammo=None if ps is None else ps.get("ammo"),
                protected=None if ps is None else ps.get("protected"),
                weapon_range=_threat_range_for_weapon(weapon),
                weapon=weapon if weapon is not None else (ps.get("weapon") if ps is not None else None),
                vehicle_type=ev_type,
                last_shot_at=last_shot.get(uid),
                reload_remaining=(None if ps is None else ps.get("reload_timer")),
                crouching=(ps.get("crouching") if ps is not None
                           and self._fresh(ps_entry[0], now, .35) else None),
            ))
        return tuple(infos)

    def _fresh_events(self, events, now, window, convert):
        now = self._number(now, "event time")
        limit = self.window if window is None else self._number(window, "window")
        if limit <= 0:
            raise ValueError("Invalid event window")
        return tuple(convert(event) for event in events
                     if self._fresh(event[0], now, limit))

    def bullets(self, now, window=None):
        """Return fresh bullet events from structured records."""
        now = self._number(now, "event time")
        limit = self.window if window is None else self._number(window, "window")
        if limit <= 0:
            raise ValueError("Invalid event window")
        return tuple(bullet for bullet in self._bullets
                     if self._fresh(bullet.at, now, limit))

    def hits(self, now, window=None):
        """Return fresh hit-effect observations ``(subtype, point)``."""
        return self._fresh_events(
            self._hits, now, window,
            lambda event: (event[1], event[2]))

    def effects(self, now, window=None):
        """Return fresh effect observations ``(code, source, point)``."""
        return self._fresh_events(
            self._effects, now, window,
            lambda event: (event[1], event[2], event[3]))

    def effects_timed(self, now, window=None):
        """Return fresh timed effect observations ``(t, code, source, point)``."""
        return self._fresh_events(
            self._effects, now, window,
            lambda event: (event[0], event[1], event[2], event[3]))

    def perception(self, now, *, camera, weapon, marks=(), projectiles=(), **options):
        """Build Perception with fresh actors, local HP and overrides."""
        now = self._number(now, "perception time")
        if "at" in options:
            raise ValueError("Perception time cannot be overridden")
        status = self.local_status(now)
        kwargs = dict(
            at=now,
            camera=camera,
            weapon=weapon,
            marks=tuple(marks),
            actors=self.actor_infos(now),
            projectiles=tuple(projectiles),
        )
        if status is not None:
            kwargs["local_hp"] = _hp_units(status.hp)
        kwargs.update(options)
        return Perception(**kwargs)


@dataclass(frozen=True)
class Plan:
    """Motor output for one tick. ``action`` is the tactical decision.

    * ``aim``/``fire``: apply ``dx/dy`` mouse counts, hold fire ``press_ms``.
    * ``evade``: hold ``keys`` (camera-relative strafe) for one tick.
    * ``navigate``/``cover``: follow ``status``/``keys``/``jump``;
      ``dx`` also carries the heading correction in mouse counts.
    * ``switch``/``reload``: tap the weapon-switch/reload binding.
    * ``wait``: no input.

    ``replan`` asks the caller to discard the previous route; the next tick
    plans again from the new position.  ``target`` is set while a lock exists.
    """

    at: float
    action: str
    reason: str
    dx: int = 0
    dy: int = 0
    press_ms: int = 0
    keys: tuple[str, ...] = ()
    jump: bool = False
    turn: float = 0.0
    waypoint: Point | None = None
    status: str | None = None
    target: int | None = None
    flight_s: float | None = None
    shot_eta_s: float | None = None
    replan: bool = False
    route_length: float | None = None
    route_exposure: float | None = None
    ads: bool = False
    crouch: bool = False
    sprint: bool = False
    slot: int | None = None
    taps: tuple[str, ...] = ()
    cooldown_ms: int = 0
    sustain: bool = False
    repeat_ms: float | None = None
    weapon_code: int | None = None
    breath: bool = False

    def __post_init__(self):
        if type(self.cooldown_ms) is not int or self.cooldown_ms < 0:
            raise ValueError("Invalid cooldown")
        if self.repeat_ms is not None and not (
                isfinite(self.repeat_ms) and 0 < self.repeat_ms and self.sustain
                and ceil(self.repeat_ms) == self.cooldown_ms):
            raise ValueError("Invalid automatic weapon period")
        if any(type(flag) is not bool for flag in (self.ads, self.crouch, self.sprint, self.sustain, self.breath)):
            raise ValueError("Invalid plan flag")
        if self.breath and (self.weapon_code != 6 or not self.ads or self.action not in ("aim", "fire")
                            or self.slot or self.keys or self.sprint or self.jump or self.sustain):
            raise ValueError("Invalid scoped breath hold")
        if self.slot is not None and (type(self.slot) is not int or not 1 <= self.slot <= 7):
            raise ValueError("Invalid plan slot")
        if not isinstance(self.taps, tuple) or any(not isinstance(key, str) for key in self.taps):
            raise ValueError("Invalid plan taps")


def _actors(infos: Iterable[ActorInfo]) -> dict[int, ActorInfo]:
    result = {}
    for info in infos:
        if not isinstance(info, ActorInfo):
            raise ValueError("Expected ActorInfo")
        if info.uid in result:
            raise ValueError("Duplicate actor info")
        result[info.uid] = info
    return result


def _enrich(track: Track, info: ActorInfo | None) -> Track:
    if info is None:
        return track
    return replace(
        track,
        team=info.team,
        hp=info.hp,
        facing=info.facing,
        reloading=info.reloading,
        ammo=info.ammo,
        protected=info.protected,
        weapon_range=info.weapon_range,
        weapon=info.weapon,
        vehicle_type=info.vehicle_type,
        last_shot_at=info.last_shot_at,
        reload_remaining=info.reload_remaining,
        crouching=info.crouching,
    )


class Runtime:
    """Deterministic bridge from tracked positions and perception to a Plan."""

    def __init__(
        self,
        feed: WorldFeed,
        scene: Scene | None = None,
        *,
        navigator: Navigator | None = None,
        policy: Policy | None = None,
        objective: Point | None = None,
        auto_navigate: bool = True,
        cover_radius: float = 12.0,
        exposure_weight: float = 3.0,
        track_window: float = .20,
        mark_window: float = .20,
        camera_window: float = .20,
        fire: bool = False,
        seed: int = 0,
        retreat_hp: int = 90,
        controller: Controller | None = None,
        arrival_tolerance: float = .12,
        fast_navigation: bool = False,
        policy_options: dict | None = None,
        strafe_walk: bool = False,
        smooth_paths: bool = False,
        eye_height: float | None = None,
    ):
        if not isinstance(feed, WorldFeed):
            raise ValueError("Runtime needs a WorldFeed")
        if navigator is not None and scene is None:
            scene = navigator.scene
        if policy is not None and scene is None:
            scene = policy.scene
        if scene is None and policy is None:
            raise ValueError("Runtime needs a scene or a policy")
        if not isfinite(cover_radius) or cover_radius < 0:
            raise ValueError("Invalid cover radius")
        if not isfinite(exposure_weight) or exposure_weight < 0:
            raise ValueError("Invalid exposure weight")
        if type(auto_navigate) is not bool or type(fire) is not bool:
            raise ValueError("Flags must be booleans")
        if type(fast_navigation) is not bool:
            raise ValueError("fast_navigation must be boolean")
        if type(strafe_walk) is not bool or type(smooth_paths) is not bool:
            raise ValueError("Navigation flags must be booleans")
        if not isfinite(arrival_tolerance) or not 0 < arrival_tolerance <= 1:
            raise ValueError("Invalid arrival tolerance")
        self.feed = feed
        self.scene = scene
        self.auto_navigate = auto_navigate
        self.fast_navigation = fast_navigation
        self.smooth_paths = smooth_paths
        self.cover_radius = float(cover_radius)
        self.exposure_weight = float(exposure_weight)
        self.nav = navigator
        if self.nav is None and scene is not None and auto_navigate:
            if eye_height is None:
                self.nav = Navigator(scene)
            else:
                headroom = Agent.height - Agent.eye_height
                self.nav = Navigator(scene, agent=Agent(
                    height=max(Agent.height, eye_height + headroom),
                    eye_height=eye_height,
                ))
        self._nav_accepts_smooth = False
        if self.smooth_paths and self.nav is not None:
            try:
                parameters = signature(self.nav.plan).parameters.values()
            except (AttributeError, TypeError, ValueError):
                parameters = ()
            self._nav_accepts_smooth = any(
                p.kind == Parameter.VAR_KEYWORD
                or (p.name == "smooth" and p.kind in
                    (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY))
                for p in parameters
            )
        if policy is None:
            options = policy_options or {}
            policy = Policy(
                scene,
                fire=fire,
                seed=seed,
                retreat_hp=retreat_hp,
                track_window=track_window,
                mark_window=mark_window,
                camera_window=camera_window,
                **{name: options[name] for name in _POLICY_OPTIONS if name in options},
            )
        self.policy = policy
        self.controller = (
            controller if controller is not None
            else Controller(tolerance=arrival_tolerance, strafe_walk=strafe_walk)
        )
        self._objective: Point | None = None
        self._route: Route | None = None
        self._route_kind: str | None = None
        self._goal: Point | None = None
        self._avoid: list[Point] = []
        self._last_local: Point | None = None
        self._feed_generation: int | None = None
        self.set_objective(objective)

    @property
    def objective(self):
        return self._objective

    @property
    def route(self):
        return self._route

    def _drop_route(self):
        self._route = None
        self.controller.reset()

    def _reset_navigation(self):
        self._drop_route()
        self._route_kind = None
        self._goal = None
        self._avoid = []
        self._route_fail_at = None

    def set_objective(self, objective: Point | None):
        goal = None if objective is None else point(objective)
        if goal != self._objective:
            self._reset_navigation()
        self._objective = goal

    def step(self, perception: Perception, *, objective: Point | None = None) -> Plan:
        """Run one decision tick without blocking and without side effects on I/O."""
        if not isinstance(perception, Perception):
            raise TypeError("Expected Perception")
        if objective is not None:
            self.set_objective(objective)
        now = perception.at
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not isfinite(now):
            raise ValueError("Invalid perception time")
        now = float(now)
        infos = _actors(perception.actors)

        if self._feed_generation != self.feed.generation:
            # New connection, respawn, identity or map boundary: old route,
            # teleport reference and policy cooldowns belong to a past epoch.
            self._reset_navigation()
            self._last_local = None
            self.policy.reset()
            self._feed_generation = self.feed.generation

        state_snapshot = self.feed.snapshot(now)
        local = state_snapshot.local
        if local is None:
            return Plan(now, "wait", "no_local", status="stale_local")
        if self._last_local is not None and dist(local.pos, self._last_local) > 2.5:
            self._reset_navigation()
        self._last_local = local.pos
        if perception.local_hp == 0:
            self._reset_navigation()

        actors = tuple(_enrich(t, infos.get(t.uid)) for t in state_snapshot.remotes)
        player = replace(
            local,
            team="ally",
            hp=perception.local_hp,
            ammo=perception.local_ammo,
            reloading=perception.reloading,
            protected=perception.protected,
        )
        state = State(
            now=now,
            camera=perception.camera,
            player=player,
            weapon=perception.weapon,
            actors=actors,
            marks=perception.marks,
            projectiles=perception.projectiles,
            latency=perception.latency,
            gain=perception.gain,
            kick=perception.kick,
            ready=perception.ready,
            manual=perception.manual,
            focused=perception.focused,
            spare=perception.spare,
            incoming_damage=perception.incoming_damage,
            automatic=perception.automatic,
            raising_weapon=perception.raising_weapon,
        )
        from time import perf_counter as _pc
        _t0 = _pc()
        decision = self.policy.decide(state)
        _t1 = _pc()
        plan = self._plan(decision, state_snapshot.local, state, perception, now)
        _t2 = _pc()
        self.last_stage_ms = {
            "policy_ms": round((_t1 - _t0) * 1000.0, 2),
            "rplan_ms": round((_t2 - _t1) * 1000.0, 2),
        }
        return plan

    def _plan(
        self, decision: Decision, local: Track, state: State, perception: Perception,
        now: float,
    ) -> Plan:
        action = decision.action
        if action in ("aim", "fire"):
            target = self.policy.lock[0] if self.policy.lock else None
            return Plan(
                at=now, action=action, reason=decision.reason,
                dx=decision.dx, dy=decision.dy, press_ms=decision.press_ms,
                target=target, flight_s=decision.flight_s, shot_eta_s=decision.eta_s,
                cooldown_ms=(ceil(1000 * (1.02 if decision.reason == "knife"
                                          else perception.weapon.interval))
                             if action == "fire" or decision.sustain else 0),
                keys=tuple(k.upper() for k in decision.keys),
                sustain=decision.sustain, jump=decision.jump,
                repeat_ms=1000 * perception.weapon.interval if decision.sustain else None,
                ads=decision.ads, crouch=decision.crouch,
                slot=getattr(decision, "slot", None),
            )
        if action in ("a", "d", "s", "evade") and decision.reason in ("evade", "pre_aim_juke"):
            keys = (tuple(k.upper() for k in decision.keys)
                    or (action.upper() if action in ("a", "d", "s") else ()))
            return Plan(
                at=now, action="evade", reason=decision.reason, dx=decision.dx, dy=decision.dy,
                keys=keys, shot_eta_s=decision.eta_s,
            )
        if action in ("switch", "reload", "wait"):
            return Plan(at=now, action=action, reason=decision.reason,
                        keys=tuple(k.upper() for k in decision.keys) if action == "reload" else (),
                        jump=action == "reload" and decision.jump,
                        shot_eta_s=decision.eta_s, ads=getattr(decision, "ads", False),
                        slot=getattr(decision, "slot", None) if action == "switch" else None)
        if action in ("navigate", "cover"):
            if not self.auto_navigate:
                return Plan(at=now, action=action, reason=decision.reason,
                            status="manual_control", shot_eta_s=decision.eta_s)
            return self._navigate(decision, local, state, perception, now)
        raise ValueError(f"Unsupported policy action: {action!r}")

    def _navigate(
        self, decision: Decision, local: Track, state: State,
        perception: Perception, now: float,
    ) -> Plan:
        kind = decision.action
        yaw = perception.camera.yaw
        eta = decision.eta_s
        threats = tuple(
            a.head(now) for a in state.actors
            if a.team == "enemy" and a.hp != 0
        )
        goal = self._objective if kind == "navigate" else None

        if self._route_kind != kind or (kind == "navigate" and self._goal != goal):
            self._reset_navigation()
            self._route_kind, self._goal = kind, goal

        if kind == "navigate" and goal is None:
            return Plan(now, "navigate", decision.reason, status="no_objective",
                        shot_eta_s=eta)
        if kind == "cover" and not threats:
            return Plan(now, "cover", decision.reason, status="no_threats",
                        shot_eta_s=eta)
        if self.nav is None:
            return Plan(now, kind, decision.reason, status="no_map",
                        shot_eta_s=eta)
        if (self._route is None and getattr(self, "_route_fail_at", None) is not None
                and 0.0 <= now - self._route_fail_at < 0.6):
            return Plan(now, kind, "no_route_cooldown", status="no_route",
                        shot_eta_s=eta)

        if self._route is None:
            if kind == "cover":
                route = self.nav.cover(
                    local.pos, threats, radius=self.cover_radius,
                    exposure_weight=self.exposure_weight, avoid=tuple(self._avoid),
                    fast=self.fast_navigation,
                )
            else:
                # With zero exposure weight threats cannot change the route;
                # passing them would still trigger per-node visibility rays for
                # the whole path, which can stall live ticks for many seconds.
                plan_threats = threats if self.exposure_weight > 0 else ()
                options = {"smooth": True} if self._nav_accepts_smooth else {}
                route = self.nav.plan(
                    local.pos, goal, plan_threats,
                    exposure_weight=self.exposure_weight,
                    avoid=tuple(self._avoid),
                    fast=self.fast_navigation,
                    **options,
                )
            if route is None:
                self._route_fail_at = now
                return Plan(now, kind, decision.reason, status="no_route",
                            shot_eta_s=eta)
            self._route = route

        route = self._route
        cmd = self.controller.follow(route, local.pos, yaw, now)
        common = dict(
            at=now, action=kind, reason=decision.reason, status=cmd.status,
            waypoint=cmd.waypoint, shot_eta_s=eta,
            route_length=route.length, route_exposure=route.exposure,
        )
        if cmd.status == "stuck":
            if cmd.waypoint is not None:
                self._avoid = (self._avoid + [cmd.waypoint])[-16:]
            self._drop_route()
            return Plan(replan=True, **common)
        if cmd.status == "replan":
            self._drop_route()
            return Plan(replan=True, **common)
        if cmd.status == "arrived":
            return Plan(**common)
        if cmd.status == "dead":
            self._reset_navigation()
            return Plan(now, "wait", "dead", status="dead")
        # Live navigation damping: the browser receives plans over a ~50 ms
        # poll loop while orientation arrives with server delay, so commanding
        # a raw heading error at 10 Hz oscillated around the waypoint.  Half
        # gain, a 7.5 deg cap (<=175 px at 0.043 deg/px, one client step) and
        # a 1.5 deg deadband keep the loop stable.
        turn = cmd.turn
        if abs(turn) <= perception.turn_deadband_deg:
            turn = 0.0
        else:
            limit = perception.max_turn_deg
            turn = max(-limit, min(limit, turn * perception.turn_gain))
        dx = round(turn / perception.gain[0]) if turn else 0
        cmd_keys = getattr(cmd, "keys", ()) or ((cmd.key,) if cmd.key else ())
        keys = tuple(key.upper() for key in cmd_keys)
        sprint = bool(keys == ("W",) and cmd.status == "walk" and abs(cmd.turn) <= 8.0)
        return Plan(
            dx=dx, keys=keys, jump=cmd.jump, turn=turn, sprint=sprint, **common,
        )
