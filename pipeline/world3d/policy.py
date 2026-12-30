"""Finite-horizon game decisions. Only fresh observations can authorize a press."""

from dataclasses import dataclass, field, replace
from math import acos, atan2, degrees, dist, hypot, isfinite
from random import Random

from .ballistics import Body, Weapon, clear_path, contact, eta, segments, solve
from .geometry import Point
from .model import BODY_HEIGHT, MOVE_RADIUS, Camera, Mark, Track, add, angles, bind_marks, dot, forward, sub, wrap


@dataclass(frozen=True)
class State:
    now: float
    camera: Camera
    player: Track
    weapon: Weapon
    actors: tuple[Track, ...] = ()
    marks: tuple[Mark, ...] = ()
    projectiles: tuple[Body, ...] = ()
    latency: float = .12
    gain: tuple[float,float] = (.047,.047)
    kick: tuple[float,float] = (0.,0.)
    ready: bool = False
    manual: bool = False
    focused: bool = False
    spare: Weapon | None = None
    incoming_damage: bool = False
    automatic: bool = False
    raising_weapon: bool = False

    def __post_init__(self):
        if not (all(map(isfinite,(self.now,self.latency,*self.gain,*self.kick)))
                and 0 <= self.latency <= .5 and len(self.gain)==len(self.kick)==2
                and all(.001 <= g <= .5 for g in self.gain)):
            raise ValueError("Invalid input time or calibration")
        ids = [t.uid for t in (self.player,*self.actors)]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate entity")


SNIPER_WEAPONS = frozenset((
    "sniper_rifle", "50_cal_sniper", "auto_sniper",
    "hunting_rifle", "marksmans_rifle",
))


def unmatched_turn(pending, relative, velocity, camera_age):
    """Angular displacement still queued beyond the target's expected motion."""
    yaw, pitch = angles(relative)
    yaw1, pitch1 = angles(add(relative, velocity, min(.15, camera_age + .06)))
    dx, dy = wrap(yaw1-yaw), pitch1-pitch
    px, py = pending
    # Actual delivery can be anywhere along the predicted tracking segment.
    # A reversal or an orthogonal turn cannot be explained by that tracking.
    length2 = dx*dx + dy*dy
    t = min(1., max(0., (px*dx + py*dy)/length2)) if length2 > 1e-10 else 0.
    return hypot(px-t*dx, py-t*dy)


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    dx: int = 0
    dy: int = 0
    press_ms: int = 0
    eta_s: float | None = None
    flight_s: float | None = None
    keys: tuple[str, ...] = ()
    ads: bool = False
    crouch: bool = False
    slot: int | None = None
    sustain: bool = False
    jump: bool = False


def incoming(scene, enemy, eye, radius=.32, shoulder_drop=.34, *,
             base_angle=4.5, max_angle=15., default_range=250., now=None):
    """True when an enemy can plausibly see and aim at the head or a shoulder.

    A single ray to the eye misses an enemy who can still see and shoot the
    exposed shoulder around a corner, so the two shoulder points are checked
    with the same aim-cone rule as the eye.
    """
    if (enemy.team != "enemy" or not (enemy.hp and enemy.hp > 0) or not enemy.facing
            or enemy.reloading or enemy.ammo == 0):
        return False
    origin = enemy.head(enemy.at if now is None else now)
    facing_norm = hypot(*enemy.facing)
    if not facing_norm:
        return False
    dx, _, dz = sub(eye, origin)
    horizontal = hypot(dx, dz)
    side = (dz / horizontal * radius, 0., -dx / horizontal * radius) if horizontal else (0., 0., 0.)
    limit = default_range if enemy.weapon_range is None else enemy.weapon_range
    for point in (
        eye,
        (eye[0] + side[0], eye[1] - shoulder_drop, eye[2] + side[2]),
        (eye[0] - side[0], eye[1] - shoulder_drop, eye[2] - side[2]),
    ):
        delta = sub(point, origin)
        length = hypot(*delta)
        if not length or length > limit:
            continue
        alignment = degrees(acos(max(-1., min(1., dot(delta, enemy.facing) / (length * facing_norm)))))
        if (alignment <= min(max_angle, base_angle + degrees(atan2(radius, length)))
                and scene.visible(origin, point)):
            return True
    return False


def danger(scene, s, velocity):
    when = [eta(scene, b, s.player.pos, velocity) for b in s.projectiles if b.owner != s.player.uid]
    return min((v for v in when if v is not None),default=None)


def evade(scene,s,speed=4.5):
    """Reaction + acceleration budget. Never report a dodge after impact.

    The first reaction leg keeps the current velocity and the second leg uses
    the chosen key; both are swept against walls separately so a corner at
    the reaction point cannot be skipped by one diagonal chord. Projectiles
    are evaluated from the position reached after the reaction delay.
    Continuing a strafe that already leaves a projectile path stays valid even
    though stopping would put the player back into it.
    """
    enemies = [b for b in s.projectiles if b.owner != s.player.uid]
    if not enemies:
        return None
    pos, velocity = s.player.pos, s.player.velocity
    t_keep = danger(scene,s,velocity)
    t_stop = danger(scene,s,(0.,0.,0.))
    if t_keep is None and t_stop is None:
        return None
    delay = s.latency+.08
    options = (("d",90),("a",-90),("s",180))
    velocities = {a:add((0.,0.,0.),forward(s.camera.yaw+deg),speed) for a,deg in options}
    start = add(pos,velocity,delay)
    radius, height = MOVE_RADIUS, BODY_HEIGHT

    current = None
    length = hypot(*velocity)
    if .5*speed <= length <= 1.5*speed:
        current = next((a for a,vec in velocities.items()
                        if dot(velocity,vec) >= .8*length*speed), None)

    def legs_free(v, until):
        end = add(start,v,until)
        if not scene.free(pos,start,radius,height):
            return None
        if not scene.free(start,end,radius,height):
            return None
        if not any(abs(y-end[1]) <= .25 for y in scene.floors(end[0],end[2])):
            return None
        return end

    def first_leg_safe():
        return not any(eta(scene,b,pos,velocity,horizon=delay) is not None
                       for b in enemies)

    def later_clear(v, until):
        moved = [Body(b.at(delay),add(b.velocity,(0.,-b.gravity*delay,0.)),
                      b.gravity,b.radius,b.owner)
                 for b in enemies if scene.visible(b.origin,b.at(delay))]
        return all(eta(scene,b,start,v,horizon=max(until,0.)+.20) is None
                   for b in moved)

    t = t_stop if t_keep is None else t_keep
    if t_keep is None and current:
        until = t-delay
        v = velocities[current]
        if (first_leg_safe() and legs_free(v,max(until,0.)) is not None
                and later_clear(v,until)):
            return Decision(current,"evade",eta_s=t)
    if t is None or t < delay+.55/speed:
        return Decision("cover","too_late",eta_s=t)
    if not first_leg_safe():
        return Decision("cover","too_late",eta_s=t)
    order = sorted(options,key=lambda pair:pair[0] != current)
    for action,_ in order:
        v = velocities[action]
        until = t-delay
        if legs_free(v,until) is None or not later_clear(v,until):
            continue
        return Decision(action,"evade",eta_s=t)
    return Decision("cover","no_clear_side",eta_s=t)


@dataclass
class _TargetHistory:
    first_seen_at: float
    track: Track
    life_started_at: float = float("-inf")
    captures: dict[float, Point] = field(default_factory=dict)


def _mark_key(mark):
    return mark.at, tuple(mark.head), mark.team, mark.alive, mark.protected


class Policy:
    def __init__(self, scene, *, fire=False, seed=0, retreat_hp=90,
                 track_window=.20, mark_window=.20, camera_window=.20,
                 allow_track_preaim=True, aim_max_px=120, aim_settle_s=.14,
                 fire_tolerance_px=3., assume_ready_when_clear=False,
                 allow_unprotected_by_time=False, spawn_protection_s=10.5,
                 combat_strafe=True, pre_aim_juke=False, threat_base_angle=4.5,
                 threat_max_angle=15., allow_network_fire=False, body_target_height=1.75,
                 aim_loop_gain=1.0, net_engage_max_dist=0.0, knife_enabled=False,
                 knife_slot=None, knife_reach=3.0, knife_approach_reach=7.0,
                 knife_head_height=2.2, ads_enabled=False, sniper_slot=None,
                 sniper_engage_max_dist=250.0, sniper_min_dist=115.0,
                 fine_aim_gain=None, aim_radius_floor=.32, prefer_network_targets=False,
                 prefer_head=False, adaptive_combat=False, auto_fire=False, manual_assist=False,
                 classic_autoplay=False):
        self.scene, self.fire = scene, fire
        self.random = Random(seed)
        self.retreat_hp = retreat_hp
        if not all(isfinite(v) and 0 < v <= 5.
                   for v in (track_window, mark_window, camera_window)):
            raise ValueError("Invalid freshness window")
        if type(aim_max_px) is not int or not 1 <= aim_max_px <= 600:
            raise ValueError("Aim step must be between 1 and 600 pixels")
        if not all(isfinite(v) and v >= 0
                   for v in (aim_settle_s, fire_tolerance_px, spawn_protection_s)):
            raise ValueError("Invalid combat tolerance or timing")
        self.track_window = track_window
        self.mark_window = mark_window
        self.camera_window = camera_window
        self.allow_track_preaim = allow_track_preaim
        self.aim_max_px = aim_max_px
        self.aim_settle_s = aim_settle_s
        self.fire_tolerance_px = fire_tolerance_px
        self.assume_ready_when_clear = assume_ready_when_clear
        self.allow_unprotected_by_time = allow_unprotected_by_time
        self.spawn_protection_s = spawn_protection_s
        self.combat_strafe = combat_strafe
        self.pre_aim_juke = bool(pre_aim_juke)
        self.threat_base_angle = float(threat_base_angle)
        self.threat_max_angle = float(threat_max_angle)
        if not (0.1 <= self.threat_base_angle <= 15 and
                self.threat_base_angle <= self.threat_max_angle <= 30):
            raise ValueError("Invalid threat angle bounds")
        self._interval_cache = {}
        self.allow_network_fire = bool(allow_network_fire)
        if not isfinite(body_target_height) or not 0.5 <= body_target_height <= 2.4:
            raise ValueError("Invalid body target height")
        self.body_target_height = float(body_target_height)
        self.prefer_head = prefer_head
        self.adaptive_combat = bool(adaptive_combat)
        self.auto_fire = bool(auto_fire)
        self.manual_assist = bool(manual_assist)
        self.classic_autoplay = bool(classic_autoplay)
        if not isfinite(aim_loop_gain) or not 0.1 <= aim_loop_gain <= 1.5:
            raise ValueError("Invalid aim loop gain")
        self.aim_loop_gain = float(aim_loop_gain)
        if not isfinite(net_engage_max_dist) or net_engage_max_dist < 0:
            raise ValueError("Invalid net engage distance")
        self.net_engage_max_dist = float(net_engage_max_dist)
        self.knife_enabled = bool(knife_enabled)
        if knife_slot is not None and (type(knife_slot) is not int or not 1 <= knife_slot <= 7):
            raise ValueError("Invalid knife slot")
        self.knife_slot = knife_slot
        if not (0.5 <= knife_reach <= knife_approach_reach <= 25.):
            raise ValueError("Invalid knife reach bounds")
        self.knife_reach = float(knife_reach)
        self.knife_approach_reach = float(knife_approach_reach)
        if not isfinite(knife_head_height) or not 0.5 <= knife_head_height <= 2.5:
            raise ValueError("Invalid knife head height")
        self.knife_head_height = float(knife_head_height)
        self.ads_enabled = bool(ads_enabled)
        if sniper_slot is not None and (type(sniper_slot) is not int or not 1 <= sniper_slot <= 7):
            raise ValueError("Invalid sniper slot")
        self.sniper_slot = sniper_slot
        self.sniper_engage_max_dist = float(sniper_engage_max_dist)
        self.sniper_min_dist = float(sniper_min_dist)
        if not (0 <= self.sniper_min_dist <= self.sniper_engage_max_dist < float("inf")):
            raise ValueError("Invalid sniper distance bounds")
        if fine_aim_gain is not None and not (0.1 <= fine_aim_gain <= 1.0):
            raise ValueError("Invalid fine aim gain")
        self.fine_aim_gain = fine_aim_gain
        if not isfinite(aim_radius_floor) or not 0.05 <= aim_radius_floor <= 1.5:
            raise ValueError("Invalid aim radius floor")
        self.aim_radius_floor = float(aim_radius_floor)
        self.prefer_network_targets = bool(prefer_network_targets)
        self._vel_smooth = {}
        self._vel_prior = {}
        self._vertical_until = {}
        self._ads_on = False
        self._mark_history_window = max(mark_window * 2, .8)
        self._target_memory = max(1., track_window * 2, self._mark_history_window)
        self.reset()

    def _release_lock(self):
        self.lock = None
        self._lead_turn = None
        self._last_steady_block = None
        self._ads_on = False
        self.aim_settled_since = None
        self._strafe_since = None

    def reset(self):
        self.last = self.trigger = float("-inf")
        self._last_debug = None
        self.focus = {}
        self._targets = {}
        self._cameras = {}
        self._legacy_bindings = {}
        self._weapon = None
        self._sniper_ban_until = float("-inf")
        self._sniper_draw_since = None
        self._sniper_skip_uid = None
        self._sniper_skip_seen = float("-inf")
        self._release_lock()
        self.peek_until = 0.
        self.peek = None
        self._juke_until = float("-inf")
        self._juke_next_at = float("-inf")
        self._juke_keys = ()
        self._juke_side = int(self.random.randint(0, 1))
        self._reload_at = float("-inf")
        self._next_jump = float("-inf")
        self._last_fired_uid = None
        self._last_fired_at = float("-inf")
        self._net_los_cache = {}
        self.inflight_deg = (0., 0.)
        self._vel_smooth = {}
        self._vel_prior = {}
        self._vertical_until = {}

    def forget_target(self, uid):
        if self._sniper_skip_uid == uid:
            self._sniper_skip_uid = None
        self._targets.pop(uid, None)
        self._vel_prior.pop(uid, None)
        self._vertical_until.pop(uid, None)
        self._vel_smooth.pop(uid, None)
        self.focus.pop(uid, None)
        if self.lock and self.lock[0] == uid:
            self._release_lock()
        if self.peek == uid:
            self.peek = None
        if getattr(self, "_last_fired_uid", None) == uid:
            self._last_fired_uid = None
        for key in list(getattr(self, "_net_los_cache", {})):
            if key[0] == uid:
                self._net_los_cache.pop(key)

    def _smooth_vel(self, uid, vel, now):
        vx, vy, vz = vel
        sp = hypot(vx, vz)
        if sp > 13.0:
            vx *= 13.0 / sp
            vz *= 13.0 / sp
        vy = max(-12.0, min(12.0, vy))
        cur = (vx, vy, vz)
        prev = self._vel_smooth.get(uid)
        # Selection and lead calculation can query the same actor in one tick.
        if prev is not None and now == prev[0]:
            return prev[1]
        from .target_motion import filtered_velocity
        dt = now - prev[0] if prev else 0.
        prior = prev[1] if prev else None
        self._vel_prior[uid] = prior, dt
        out = filtered_velocity(cur, prior, dt)
        self._vel_smooth[uid] = (now, out)
        return out

    def _aim_heights(self, actor, heights):
        if self.prefer_head:
            # Keep one vertical reference through strafes, takeoff and landing.
            # The crouched head height is approximate. Never aim at an empty
            # standing eye line when a fresh crouch flag is available.
            if actor.crouching:
                return (1.55, 1.25)
            return (2.25, 1.95, 1.55)
        # Keep the torso through the apex. Switching back to the head for
        # a single near-zero velocity sample causes a second pitch reversal.
        if abs(actor.velocity[1]) > 1.2:
            self._vertical_until[actor.uid] = actor.at + .23
        fast_strafe = (heights[0] > 1.9 and hypot(actor.velocity[0], actor.velocity[2]) > 1.5)
        if fast_strafe or actor.at <= self._vertical_until.get(actor.uid, float("-inf")):
            return tuple(dict.fromkeys((1.55, *heights)))
        return heights

    def _lead_velocity(self, s, actor):
        from .target_motion import intercept_velocity
        velocity = self._smooth_vel(actor.uid, actor.velocity, actor.at)
        prior, dt = self._vel_prior.get(actor.uid, (None, 0.))
        horizon = s.now - actor.at + s.latency + dist(actor.pos, s.camera.pos) / s.weapon.speed
        return intercept_velocity(self.scene, actor.pos, velocity, prior, dt, horizon)

    def _steady_ads(self, actor, player):
        # A reversal or the apex of a jump can look still for one update.
        # _smooth_vel keeps the previous sample until the target timestamp changes.
        previous, dt = self._vel_prior.get(actor.uid, (None, 0.))
        return (previous is not None and .025 <= dt <= .18
                and max(hypot(*previous), hypot(*actor.velocity), hypot(*player.velocity)) <= .35)

    def _can_recenter(self, s, actor, net_confirmed, previous_tick, yaw, pitch, dx, dy):
        if (not net_confirmed or not self.adaptive_combat or not self.auto_fire
                or s.weapon.name != "ar_rifle" or self.manual_assist or self.classic_autoplay
                or max(hypot(*actor.velocity), hypot(*s.player.velocity)) > .35):
            return False
        # A single obstruction during a crossing is not an aim stall.
        previous = self._last_steady_block
        self._last_steady_block = (s.now, actor.uid, actor.at)
        # A stale pending turn can recommend moving away from a stationary
        # target. Only accept steps that reduce the measured angular error.
        return (previous is not None and previous[:2] == (previous_tick, actor.uid)
                and 0 < s.now - previous_tick <= .18 and .025 <= actor.at - previous[2] <= .18
                and hypot(yaw - dx*s.gain[0], pitch + dy*s.gain[1]) < hypot(yaw, pitch))

    def set_inflight(self, iyaw, ipitch):
        if not (isfinite(iyaw) and isfinite(ipitch)):
            self.inflight_deg = (0., 0.)
            return
        self.inflight_deg = (max(-45., min(45., float(iyaw))),
                             max(-45., min(45., float(ipitch))))

    def _knife_choice(self, s, current):
        if not self.fire or not self.knife_enabled or self.knife_slot is None or s.raising_weapon:
            return None
        origin = add(s.camera.pos, s.player.velocity, s.now - s.camera.at + s.latency)
        protected = {m.uid for m in s.marks if m.protected or not m.alive}
        best = None
        for actor in current:
            if actor.team != "enemy" or not (actor.hp and actor.hp > 0):
                continue
            if getattr(actor, "vehicle_type", None) not in (None, 3):
                continue
            if (actor.protected is not False or actor.uid in protected
                    or not actor.fresh(s.now, .2)):
                continue
            base = add(actor.pos, actor.velocity, s.now - actor.at)
            feet = add(base, actor.velocity, s.latency)
            aim_pt = add(feet, (0., 1.55 if actor.crouching else self.knife_head_height, 0.))
            hd = dist(aim_pt, origin)
            rel = getattr(actor, "reload_remaining", None)
            reach_now = (self.knife_approach_reach
                         if rel is not None and rel >= 0.6 else self.knife_reach)
            if self.adaptive_combat:
                # Don't put a loaded rifle away at the outer edge of reach.
                if s.weapon.name == "knife" and self.lock and self.lock[0] == actor.uid:
                    reach_now = max(reach_now, min(self.knife_approach_reach, self.knife_reach + .35))
                elif s.weapon.name != "knife" and s.player.ammo and not s.player.reloading:
                    reach_now = min(1.9, self.knife_reach)
            if hd > reach_now:
                continue
            if self.adaptive_combat and s.weapon.name != "knife":
                # The first swing can only be sent *after* observing the
                # slot echo (~250 ms). Include the swing's own input delay.
                relative = sub(aim_pt, origin)
                velocity = sub(actor.velocity, s.player.velocity)
                after_draw = add(relative, velocity, .25)
                if hypot(*after_draw) > max(self.knife_reach, reach_now):
                    continue
                if s.player.ammo and not s.player.reloading:
                    # Preserve a loaded gun on a fly-by. A short intercept
                    # distance alone can mean we are about to cross paths.
                    present = add(relative, velocity, -s.latency)
                    # Drawing at <=1.9 m releases movement. Verify that we
                    # can still reach a runner if our forward momentum stops.
                    stopped = add(relative, actor.velocity, .25)
                    if (hypot(*present) > reach_now
                            or hypot(*stopped) > self.knife_reach
                            or present[0]*after_draw[0] + present[2]*after_draw[2] <= 0):
                        continue
            if (not self.scene.visible(s.camera.pos, aim_pt) or not self.scene.visible(origin, aim_pt)
                    or any(b.uid != actor.uid and contact(origin, aim_pt, add(
                        b.pos, b.velocity, s.now - b.at + s.latency)) is not None
                           for b in current)):
                continue
            score = hd
            facing = actor.facing
            if facing is not None and hd > 0.2:
                lx, lz = (s.camera.pos[0] - aim_pt[0]) / hd, (s.camera.pos[2] - aim_pt[2]) / hd
                fl = hypot(facing[0], facing[2]) or 1.0
                cosang = (facing[0] * lx + facing[2] * lz) / (fl * 1.0)
                if cosang < -0.35:
                    score *= 0.75
            if best is None or score < best[3]:
                best = (actor, aim_pt, hd, score)
        if best is None:
            return None
        return (best[0], best[1], best[2])

    def _knife_decision(self, s, knife):
        actor, aim_pt, hd = knife
        self._ads_on = False
        self.lock = (actor.uid, s.now, s.weapon.name)
        origin = add(s.camera.pos, s.player.velocity, s.now - s.camera.at + s.latency)
        aim_yaw, aim_pitch = angles(sub(aim_pt, origin))
        yaw = wrap(aim_yaw - s.camera.yaw - self.inflight_deg[0])
        pitch = aim_pitch - s.camera.pitch - self.inflight_deg[1]
        if self.adaptive_combat:
            self._last_debug = {"target": actor.uid, "dist": round(hd, 1),
                                "weapon": s.weapon.name, "close": True, "ads": False}
            # Keep full turns for large offsets. Soften the last correction
            # while the draw and earlier mouse movements are still in flight.
            if max(abs(yaw), abs(pitch)) < 25.:
                yaw *= self.aim_loop_gain
                pitch *= self.aim_loop_gain
        dx, dy = self._counts(yaw, pitch, s.gain)
        from .threat_geo import keys_are_free
        keys = (("w",) if hd > 2.05 and abs(wrap(aim_yaw - s.camera.yaw)) < 22
                and keys_are_free(self.scene, s.player.pos, s.camera.yaw, ("w",)) else ())
        if s.weapon.name != "knife":
            return Decision("aim", "knife_draw", dx, dy, keys=keys,
                            ads=False, slot=self.knife_slot)
        if hd > self.knife_reach:
            return Decision("aim", "knife_approach", dx, dy, keys=keys,
                            ads=False, slot=self.knife_slot)
        tol = max(3.0, min(7.0, degrees(atan2(.40, max(1., dist(aim_pt, origin))))))
        yaw_real = wrap(aim_yaw - s.camera.yaw)
        pitch_real = aim_pitch - s.camera.pitch
        aligned = hypot(yaw_real, pitch_real) <= tol
        if not aligned:
            return Decision("aim", "knife_aim", dx, dy, keys=keys,
                            ads=False, slot=self.knife_slot)
        if s.now < self.trigger or s.player.reloading or not (s.ready or self.assume_ready_when_clear):
            return Decision("aim", "knife_recover", 0, 0, keys=keys,
                            ads=False, slot=self.knife_slot)
        self.trigger = s.now + 1.02
        return Decision("fire", "knife", 0, 0, press_ms=170, keys=(),
                        ads=False, slot=self.knife_slot)

    def _weapon_interval(self, code):
        if code is None:
            return None
        if code not in self._interval_cache:
            val = None
            try:
                from .weapon_profiles import GUN_NAMES, WEAPON_PROFILES
                nm = GUN_NAMES.get(code)
                prof = WEAPON_PROFILES.get(nm) if nm else None
                if prof is not None:
                    val = float(prof.interval)
            except (ImportError, KeyError, TypeError, ValueError):
                val = None
            self._interval_cache[code] = val
        return self._interval_cache[code]

    def _enemy_cooldown(self, a):
        interval = self._weapon_interval(getattr(a, "weapon", None))
        return 0.0 if interval is None else min(2.3, interval * 0.75)

    def _cover_or_juke(self, s, current, threats, reason="watched"):
        if not self.pre_aim_juke or not threats:
            return Decision("cover", reason)
        if s.now < self._juke_until and self._juke_keys:
            from .threat_geo import keys_are_free
            if keys_are_free(self.scene, s.player.pos, s.camera.yaw, self._juke_keys):
                return Decision("evade", "pre_aim_juke", keys=self._juke_keys)
            self._juke_keys = ()
        if s.now < self._juke_next_at:
            return Decision("cover", reason)
        enemies = {a.uid: a for a in current if a.team == "enemy" and (a.hp or 0) > 0}
        shared = set(threats) & set(enemies)
        if shared:
            uid = max(shared, key=lambda u: (
                1 if enemies[u].weapon in (6, 21) else 0,
                threats[u][1], -dist(enemies[u].pos, s.camera.pos)))
            e = enemies[uid]
            from .threat_geo import choose_juke
            keys, _ = choose_juke(s.camera.yaw, s.player.pos, e.head(s.now), e.facing,
                                  self.scene, prefer=self._juke_side)
            if keys:
                self._juke_side ^= 1
                self._juke_keys = tuple(keys)
                self._juke_until = s.now + self.random.uniform(.22, .32)
                self._juke_next_at = s.now + self.random.uniform(.36, .55)
                return Decision("evade", "pre_aim_juke", keys=self._juke_keys)
        return Decision("cover", reason)

    def _observe(self, s, fresh):
        self._cameras[s.camera.at] = s.camera
        self._cameras = {at: camera for at, camera in self._cameras.items()
                         if s.now - at <= self._mark_history_window}
        self._legacy_bindings = {key: uid for key, uid in self._legacy_bindings.items()
                                 if s.now - key[0] <= self.mark_window}
        for uid, history in list(self._targets.items()):
            if s.now - history.track.at > self._target_memory:
                del self._targets[uid]
                self._vel_smooth.pop(uid, None)
        for actor in fresh:
            uid = actor.uid
            history = self._targets.get(uid)
            if actor.hp == 0 or actor.team != "enemy":
                self._vertical_until.pop(uid, None)
                self._vel_smooth.pop(uid, None)
            if actor.team in ("ally", "conflict"):
                self._targets.pop(uid, None)
                continue
            if history is None:
                if actor.team == "enemy" and actor.hp is not None:
                    self._targets[uid] = _TargetHistory(s.now, actor)
                continue
            if actor.hp is None or (actor.team != "enemy" and actor.hp > 0):
                history.captures.clear()
                continue
            previous = history.track
            elapsed = actor.at - previous.at
            jumped = elapsed > 0 and dist(actor.pos, previous.pos) > max(3., 16. * elapsed)
            if actor.hp > 0 and (previous.hp <= 0 or jumped):
                self._vertical_until.pop(uid, None)
                self._vel_smooth.pop(uid, None)
                self._targets[uid] = _TargetHistory(s.now, actor, life_started_at=s.now)
                if self.lock and self.lock[0] == uid:
                    self._release_lock()
            else:
                history.track = actor
                history.captures = {at: offset for at, offset in history.captures.items()
                                    if actor.hp > 0 and s.now - at <= self._mark_history_window}
            if self.peek == uid and (actor.hp <= 0 or jumped):
                self.peek = None

    def _mark_offset(self, actor, mark):
        # A cached box is expressed in its capture camera, not the current view.
        camera = min(self._cameras.values(), key=lambda c: abs(c.at - mark.at))
        if abs(camera.at - mark.at) > .05:
            return (0., 0., 0.)
        head = actor.head(mark.at)
        pixel = camera.project(head)
        if pixel is None:
            return (0., 0., 0.)
        x, y, right, bottom = mark.head
        dx, dy = (x + right) / 2 - pixel[0], pixel[1] - (y + bottom) / 2
        depth = dot(sub(head, camera.pos), forward(camera.yaw, camera.pitch))
        scale = .5 * depth / camera.focal
        offset = add(add((0., 0., 0.), forward(camera.yaw + 90), dx * scale),
                     forward(camera.yaw, camera.pitch + 90), dy * scale)
        length = hypot(*offset)
        return tuple(v * .24 / length for v in offset) if length > .24 else offset

    def _choices(self, s, current, threats):
        pairs = bind_marks(s.camera, current, s.marks)
        explicit = {mark.uid for mark in s.marks if mark.uid is not None}
        # Reuse an earlier unambiguous projection only after the capture
        # camera has aged out of the legacy association interval.
        cached = {}
        for mark in s.marks:
            uid = self._legacy_bindings.get(_mark_key(mark)) if mark.uid is None else None
            if uid is not None and uid not in explicit and s.camera.at - mark.at > .045:
                cached.setdefault(uid, []).append(mark)
        purple = {mark.uid for mark in s.marks if mark.protected is True}
        choices = []
        for actor in current:
            if actor.team != "enemy" or not (actor.hp and actor.hp > 0):
                continue
            if getattr(actor, "vehicle_type", None) not in (None, 3):
                continue
            uid = actor.uid
            history = self._targets[uid]
            mark = pairs.get(uid)
            if mark and mark.uid not in (None, uid):
                mark = None
            if mark is None and len(cached.get(uid, ())) == 1:
                mark = cached[uid][0]
            if actor.protected is True or uid in purple or (mark and mark.protected is True):
                history.captures.clear()
                continue
            target = actor.head(s.now)
            confirmed = False
            if (mark and 0 <= s.now - mark.at <= self.mark_window
                    and mark.at >= history.life_started_at):
                if mark.team != "enemy" or not mark.alive:
                    history.captures.clear()
                    continue
                if mark.at not in history.captures:
                    history.captures[mark.at] = self._mark_offset(actor, mark)
                if mark.uid is None:
                    self._legacy_bindings[_mark_key(mark)] = uid
                refined = add(target, history.captures[mark.at])
                if self.scene.visible(s.camera.pos, refined):
                    target = refined
                confirmed = (actor.protected is False or mark.protected is False
                             or (self.allow_unprotected_by_time
                                 and s.now - history.first_seen_at >= self.spawn_protection_s))
            if not (confirmed or self.allow_track_preaim) or not self.scene.visible(s.camera.pos, target):
                continue
            score = dist(target, s.camera.pos)
            if uid in threats:
                score *= .65
            if actor.reloading:
                score *= .8
            if self.lock and uid == self.lock[0]:
                score *= .85
            choices.append((not confirmed, score, uid, actor, target, mark if confirmed else None))
        return choices

    def _stale_ally_near_line(self, s, target):
        """A teammate with an expired track may still be near the firing line."""
        origin = s.camera.pos
        dx, dz = target[0] - origin[0], target[2] - origin[2]
        length2 = dx*dx + dz*dz
        for a in s.actors:
            if a.team != "ally" or a.hp == 0 or a.fresh(s.now, self.track_window):
                continue
            ax, az = a.pos[0] - origin[0], a.pos[2] - origin[2]
            u = (ax*dx + az*dz) / length2 if length2 > 1e-6 else 0.
            if -.05 <= u <= 1.1 and (ax-u*dx)**2 + (az-u*dz)**2 < 36.:
                return True
        return False

    def _network_choice(self, s, current, threats):
        if not self.allow_network_fire:
            return None
        from time import monotonic
        pairs = bind_marks(s.camera, current, s.marks)
        purple = {mark.uid for mark in s.marks if mark.protected is True}
        if s.weapon.name in SNIPER_WEAPONS:
            base_limit = self.sniper_engage_max_dist
        elif self.sniper_slot is not None:
            base_limit = self.sniper_engage_max_dist
        else:
            base_limit = self.net_engage_max_dist
        heights = ((self.body_target_height, 1.95, 1.55) if self.body_target_height > 1.9
                   else (self.body_target_height, 1.95))
        pre = []
        for actor in current:
            uid = actor.uid
            if actor.team != "enemy" or actor.hp == 0:
                continue
            if getattr(actor, "vehicle_type", None) not in (None, 3):
                continue
            if actor.protected is not False or uid in purple:
                continue
            bound_mark = pairs.get(uid)
            if bound_mark is not None and bound_mark.protected is True:
                continue
            vel = self._lead_velocity(s, actor)
            feet_now = add(actor.pos, vel, s.now - actor.at)
            height = self._aim_heights(actor, heights)[0] if self.manual_assist or self.classic_autoplay else heights[0]
            c0 = add(feet_now, (0., height, 0.))
            d0 = dist(c0, s.camera.pos)
            if self.manual_assist:
                # The autonomous engagement limits govern approaching/switching
                # weapons. A player already looking down a long lane can use
                # the selected weapon's modeled range. solve() checks the
                # projected horizontal reach again with motion and latency.
                if (not actor.hp or not actor.fresh(s.now, .25) or s.camera.project(c0) is None
                        or hypot(c0[0]-s.camera.pos[0], c0[2]-s.camera.pos[2]) > s.weapon.reach):
                    continue
            elif self.classic_autoplay:
                # Large maps expose actors hundreds of metres away. Don't
                # refresh a stale lock by pre-aiming at an unreachable actor.
                if (not actor.hp or not actor.fresh(s.now, .25)
                        or (base_limit > 0 and d0 > base_limit)
                        or hypot(c0[0]-s.camera.pos[0], c0[2]-s.camera.pos[2]) > s.weapon.reach):
                    continue
            else:
                limit = base_limit * (1.25 if (self.lock and uid == self.lock[0]) else 1.0)
                if limit > 0 and d0 > limit:
                    continue
            score = d0
            if uid in threats:
                score *= 0.65
            rel = getattr(actor, "reload_remaining", None)
            if rel is not None and rel > 0.35:
                score *= 0.55
            elif actor.reloading:
                score *= 0.8
            rel_yaw = abs(wrap(angles(sub(c0, s.camera.pos))[0] - s.camera.yaw))
            score *= 1.0 + rel_yaw / (150. if self.adaptive_combat and d0 < 5 else 45.)
            if self.lock and uid == self.lock[0]:
                score *= 0.85
            if actor.hp is not None and actor.hp > 0:
                score *= 0.55 + 0.45 * min(1.0, actor.hp / 375.0)
            if (uid == getattr(self, "_last_fired_uid", None)
                    and s.now - getattr(self, "_last_fired_at", -1e9) <= 1.2):
                score *= 0.7
            pre.append((score, uid, actor, feet_now, vel))
        if self.classic_autoplay:
            # Try shootable bearings before spending the ray budget tracking
            # a lane we must hold fire on. Keep the final guard in decide().
            pre.sort(key=lambda item: (self._stale_ally_near_line(s, item[3]), item[0]))
        else:
            pre.sort(key=lambda item: item[0])
        cache = getattr(self, "_net_los_cache", None)
        if cache is None:
            cache = self._net_los_cache = {}
        options = []
        t0 = monotonic()
        rays = 0
        for score, uid, actor, feet_now, velocity in pre[:8 if self.classic_autoplay else 6]:
            if options and (rays >= 12 or monotonic() - t0 > 0.018):
                break
            aim_pos = None
            # Try the preferred point first and fall back only on occlusion.
            for h in self._aim_heights(actor, heights):
                key = (uid, h)
                hit = cache.get(key)
                cand_pos = add(feet_now, (0., h, 0.))
                if self.manual_assist and s.camera.project(cand_pos) is None:
                    continue
                reuse = .25 if self.prefer_head else 1.5
                if (hit is not None and s.now - hit[0] <= 0.12
                        and dist(hit[1], cand_pos) < reuse
                        and dist(hit[2], s.camera.pos) < reuse):
                    vis = hit[3]
                else:
                    if rays >= 4 and monotonic() - t0 > 0.016:
                        break
                    rays += 1
                    vis = bool(self.scene.visible(s.camera.pos, cand_pos))
                    cache[key] = (s.now, cand_pos, s.camera.pos, vis)
                if vis:
                    aim_pos = cand_pos
                    break
            if aim_pos is None:
                continue
            if self.classic_autoplay:
                # Check the highest-ranked visible candidate immediately.
                # A teammate in the predicted path must not count as a
                # successful choice and exhaust the budget for alternatives.
                origin = add(s.camera.pos, s.player.velocity, s.now - s.camera.at + s.latency)
                shot = solve(origin, aim_pos, velocity, s.weapon, s.latency)
                if shot and clear_path(self.scene, shot, [b for b in current if b.uid != uid],
                                       s.latency, sample=s.now):
                    return False, score, uid, actor, aim_pos, None
                continue
            # This candidate may differ from the last one in the pre-pass.
            d0 = score = dist(aim_pos, s.camera.pos)
            if uid in threats:
                score *= 0.65
            rel = getattr(actor, "reload_remaining", None)
            if rel is not None and rel > 0.35:
                score *= 0.55
            elif actor.reloading:
                score *= 0.8
            rel_yaw = abs(wrap(angles(sub(aim_pos, s.camera.pos))[0] - s.camera.yaw))
            score *= 1.0 + rel_yaw / (150. if self.adaptive_combat and d0 < 5 else 45.)
            if self.lock and uid == self.lock[0]:
                score *= 0.85
            if actor.hp is not None and actor.hp > 0:
                score *= 0.55 + 0.45 * min(1.0, actor.hp / 375.0)
            if (uid == getattr(self, "_last_fired_uid", None)
                    and s.now - getattr(self, "_last_fired_at", -1e9) <= 1.2):
                score *= 0.7
            options.append((False, score, uid, actor, aim_pos, None))
        return min(options, default=None)

    def _block_cause(self, shot, blockers, delay, now):
        try:
            for start, end, a, b in segments(shot.path, shot.flight):
                if not self.scene.visible(a, b, include_start=True):
                    return "wall", None
                for other in blockers:
                    lead = delay + start
                    lead += now - other.at
                    pos = add(other.pos, other.velocity, lead)
                    if contact(a, add(b, other.velocity, start - end), pos) is not None:
                        return ("ally" if other.team == "ally" else "enemy_block"), other.uid
        except Exception:
            return "error", None
        return "unknown", None

    def _counts(self, yaw, pitch, gain):
        return tuple(max(-self.aim_max_px, min(self.aim_max_px, round(value)))
                     for value in (yaw / gain[0], -pitch / gain[1]))

    def _tracking_counts(self, yaw, pitch, gain, close, use_ads, rate):
        dx, dy = self._counts(yaw, pitch, gain)
        loop_gain = self.aim_loop_gain
        if close and max(abs(yaw), abs(pitch)) > 25.:
            loop_gain = max(.9, loop_gain)
        if self.fine_aim_gain is not None and max(abs(yaw), abs(pitch)) < 1.5:
            loop_gain = self.fine_aim_gain
        if loop_gain != 1.0 and (dx or dy):
            dx = int(round(dx * loop_gain))
            dy = int(round(dy * loop_gain))
            if self.adaptive_combat and not use_ads and abs(yaw) > 35.:
                # Apply damping before saturation. Multiplying an already
                # capped 600-count command by .56 wasted half a large turn.
                fast = self._counts(yaw * loop_gain, 0., gain)[0]
                dx += round(min(1., (abs(yaw) - 35.) / 75.) * (fast - dx))
        if rate is not None:
            dx = max(-self.aim_max_px, min(self.aim_max_px, dx + rate[0]))
            dy = max(-self.aim_max_px, min(self.aim_max_px, dy + rate[1]))
        return dx, dy

    def _strafe(self, s, turn_yaw, *, match_velocity=None, engaging=False):
        if match_velocity is not None:
            lateral = dot(forward(turn_yaw + 90), match_velocity)
            if abs(lateral) > 1.:
                # Move with a crossing target to reduce apparent motion.
                # A wall can still veto either side below.
                self._strafe_since = s.now
                self._strafe_first = "d" if lateral > 0 else "a"
            elif not engaging:
                self._strafe_since = None
                return (), None
        if self._strafe_since is None:
            self._strafe_since = s.now
            self._strafe_first = self.random.choice(("a", "d"))
        other = "a" if self._strafe_first == "d" else "d"
        options = (self._strafe_first, other)
        if int((s.now - self._strafe_since) / .60) % 2:
            options = options[::-1]
        p, c = s.player, s.camera
        reaction = min(.08, s.latency)
        feet = add(p.pos, p.velocity, s.now - p.at)
        start = add(feet, p.velocity, reaction)
        if not self.scene.free(feet, start, MOVE_RADIUS, BODY_HEIGHT):
            return (), None
        for key in options:
            side = forward(turn_yaw + (90 if key == "d" else -90))
            velocity = add((0., p.velocity[1], 0.), side, 4.5)
            end = add(start, velocity, max(.24, s.latency - reaction))
            if (self.scene.free(start, end, MOVE_RADIUS, BODY_HEIGHT) and
                    any(abs(y - end[1]) <= .25 for y in self.scene.floors(end[0], end[2]))):
                origin = add(c.pos, p.velocity, s.now - c.at + reaction)
                # Probe the entire faster step for safety. For the muzzle
                # prediction use the observed speed of a scoped AR sidestep.
                if self._ads_on and s.weapon.name == "ar_rifle":
                    velocity = add((0., p.velocity[1], 0.), side, 2.4)
                return (key,), add(origin, velocity, s.latency - reaction)
        return (), None

    def decide(self, s):
        from time import perf_counter as _pc_dec
        self._decide_t0 = _pc_dec()
        self._last_debug = None
        p, c = s.player, s.camera
        if not s.focused or s.manual or not (p.hp and p.hp > 0):
            self.reset()
            return Decision("wait", "dead" if p.hp == 0 else "no_control")
        if (not p.fresh(s.now, self.track_window) or s.now <= self.last
                or not 0 <= s.now - c.at <= self.camera_window):
            self.focus.clear()
            self._release_lock()
            for history in self._targets.values():
                history.captures.clear()
            return Decision("wait", "stale")
        if s.now - self.last > .35:
            self.focus.clear()
            self._release_lock()
            self.peek = None
        if self._weapon != s.weapon.name:
            self._weapon = s.weapon.name
            self._release_lock()
            for history in self._targets.values():
                history.captures.clear()
        previous_tick = self.last
        control_dt = s.now - previous_tick
        self.last = s.now
        fresh = [a for a in s.actors if a.fresh(s.now, self.track_window)]
        self._observe(s, fresh)
        current = [a for a in fresh if a.hp != 0]
        threats = {}
        for a in current:
            if getattr(a, "vehicle_type", None) not in (None, 3):
                continue
            rel = getattr(a, "reload_remaining", None)
            if rel is not None and rel > 0.5:
                continue
            last_shot = getattr(a, "last_shot_at", None)
            if last_shot is not None and 0 <= s.now - last_shot < self._enemy_cooldown(a):
                continue
            if incoming(self.scene, a, c.pos, now=s.now,
                        base_angle=self.threat_base_angle, max_angle=self.threat_max_angle):
                stamp, n = self.focus.get(a.uid, (float("-inf"), 0))
                threats[a.uid] = (a.at, n + 1) if a.at > stamp else (stamp, n)
        from time import perf_counter as _pc
        _t_th = _pc()
        self._sub_ms = {"threats_ms": round((_t_th - getattr(self, "_decide_t0", _t_th)) * 1000.0, 2)}
        self.focus = threats
        watching = s.incoming_damage or any(n >= 3 for _, n in threats.values())
        sniper_threat = bool(self.pre_aim_juke and threats and any(
            a.uid in threats and a.weapon in (6, 21)
            and not (getattr(a, "reload_remaining", None) is not None
                     and a.reload_remaining > 0.3)
            for a in current if a.team == "enemy"))
        if s.projectiles and (action := evade(self.scene, s)):
            self._release_lock()
            return action
        knife = self._knife_choice(s, current)
        if knife is not None:
            return self._knife_decision(s, knife)
        if s.weapon.name == "knife":
            return Decision("navigate", "no_confirmed_target")
        from .combat_motion import HIP_RANGE, LeadTurn, allow_strafe, open_distance, room_to_jump, use_scope
        _t_nc0 = _pc()
        net_pick = None
        if self.adaptive_combat or s.raising_weapon or (p.hp > self.retreat_hp and not p.reloading and p.ammo != 0):
            net_pick = self._network_choice(s, current, threats)
        _t_nc1 = _pc()
        self._sub_ms["netchoice_ms"] = round((_t_nc1 - _t_nc0) * 1000.0, 2)
        close = bool(self.adaptive_combat and net_pick and (net_pick[3].hp or 0) > 0
                     and net_pick[3].fresh(s.now, .20) and dist(net_pick[4], c.pos) < 6.)
        if not s.raising_weapon and close and (p.reloading or p.ammo == 0) and self.combat_strafe:
            self._release_lock()
            keys, _ = open_distance(self.scene, s, net_pick[4])
            delta_yaw, delta_pitch = angles(sub(net_pick[4], c.pos))
            jump = bool((net_pick[2] in threats or s.incoming_damage) and s.now >= self._next_jump
                        and abs(wrap(delta_yaw - c.yaw)) < 15. and abs(self.inflight_deg[0]) < 6.
                        and room_to_jump(self.scene, s, keys))
            if jump:
                self._next_jump = s.now + 1.8
            if not p.reloading and s.now >= self._reload_at:
                self._reload_at = s.now + .9
                return Decision("reload", "empty", keys=keys, jump=jump)
            dx, dy = self._counts(wrap(delta_yaw - c.yaw - self.inflight_deg[0]),
                                  delta_pitch - c.pitch - self.inflight_deg[1], s.gain)
            return Decision("aim", "reload_evade", dx, dy, keys=keys, jump=jump)
        if p.reloading and not s.raising_weapon:
            self._release_lock()
            if current or threats or watching:
                return Decision("cover", "reloading")
            return Decision("wait", "reloading")
        if p.ammo == 0 and not s.raising_weapon:
            self._release_lock()
            if threats or watching:
                return Decision("cover", "empty")
            if s.now >= self._reload_at:
                self._reload_at = s.now + .9
                return Decision("reload", "empty")
            return Decision("wait", "reload_wait")
        if p.hp <= self.retreat_hp and not close:
            self._release_lock()
            return Decision("cover", "low_hp")
        # No visual mark can outrank a confirmed network pick without marks.
        # Manual assist must never pull the player's crosshair towards an
        # unconfirmed track. Marks may veto a pick but cannot create one.
        if self.manual_assist or self.classic_autoplay or (net_pick is not None and (self.prefer_network_targets or not s.marks)):
            choice = net_pick
        else:
            choice = min(self._choices(s, current, threats), default=None)
        self._sub_ms["choices_ms"] = round((_pc() - _t_nc1) * 1000.0, 2)
        net_confirmed = False
        if net_pick is not None and (self.prefer_network_targets or choice is None or choice[5] is None):
            choice = net_pick
            net_confirmed = True
        cooling_peek = self.peek is not None and s.now < self.peek_until
        if choice is None or (cooling_peek and choice[0]):
            # Classic updates can straddle the .25 s fire window. Let the
            # previous turn finish instead of steering back to the route for
            # one tick. Never refresh the lock, settle time or trigger here.
            if (self.classic_autoplay and not watching and not cooling_peek
                    and self.lock and self.lock[1] is not None
                    and self.lock[2] == s.weapon.name and s.now - self.lock[1] <= .19):
                uid = self.lock[0]
                contact = next((a for a in current if a.uid == uid), None)
                if (contact and contact.team == "enemy" and (contact.hp or 0) > 0
                        and contact.protected is False and contact.fresh(s.now, .4)
                        and getattr(contact, "vehicle_type", None) in (None, 3)
                        and not any(m.uid == uid and (m.protected or not m.alive) for m in s.marks)):
                    self.aim_settled_since = None
                    return Decision("aim", "contact_gap", ads=self._ads_on)
            self._release_lock()
            if watching:
                return self._cover_or_juke(s, current, threats)
            if cooling_peek:
                return Decision("wait", "peek_cooldown")
            return Decision("navigate", "no_confirmed_target")
        _, _, uid, actor, target, mark = choice
        close = close and net_confirmed
        if self.lock is None or self.lock[0] != uid:
            self._release_lock()
        elif self.lock[1] is None or s.now - self.lock[1] > self.mark_window:
            self.aim_settled_since = None
        self.lock = (uid, mark.at if mark else (s.now if net_confirmed else None), s.weapon.name)

        origin = add(c.pos, p.velocity, s.now - c.at + s.latency)
        vel_target = (self._lead_velocity(s, actor) if net_confirmed
                      else self._smooth_vel(uid, actor.velocity, actor.at))
        aim_zone = None
        if self.prefer_head and net_confirmed:
            height = target[1] - (actor.pos[1] + vel_target[1]*(s.now-actor.at))
            aim_zone = ("head" if not actor.crouching and height > 2.1 else
                        "crouched" if actor.crouching and height > 1.4 else "fallback")
        use_ballistics = mark is not None or net_confirmed or s.weapon.calibrated
        shot = solve(origin, target, vel_target, s.weapon, s.latency) if use_ballistics else None
        if shot is None and net_confirmed and mark is None:
            self.aim_settled_since = None
            self._last_debug = {"track_sub": "no_intercept", "weapon": s.weapon.name,
                                "ammo": p.ammo, "reloading": p.reloading,
                                "dist": round(dist(origin, target), 1)}
            if self.manual_assist:
                return Decision("wait", "no_intercept")
            if close:
                keys, _ = open_distance(self.scene, s, target) if self.combat_strafe else ((), None)
                yaw, pitch = angles(sub(target, c.pos))
                dx, dy = self._counts(wrap(yaw - c.yaw - self.inflight_deg[0]),
                                      pitch - c.pitch - self.inflight_deg[1], s.gain)
                return Decision("aim", "close_turn", dx, dy, keys=keys)
            if watching:
                return self._cover_or_juke(s, current, threats)
            return Decision("aim", "track_aim", 0, 0, keys=())
        if mark and shot is None:
            self.aim_settled_since = None
            if watching:
                return self._cover_or_juke(s, current, threats)
            if s.spare and s.spare.calibrated and solve(origin, target, actor.velocity, s.spare, s.latency):
                return Decision("switch", "range")
            return Decision("wait", "no_intercept")

        launch_target = add(target, vel_target, s.latency)
        aim_yaw, aim_pitch = (shot.yaw, shot.pitch) if shot else angles(sub(launch_target, origin))
        yaw_real = wrap(aim_yaw - c.yaw - s.kick[0])
        pitch_real = aim_pitch - c.pitch - s.kick[1]
        yaw = wrap(yaw_real - self.inflight_deg[0])
        pitch = pitch_real - self.inflight_deg[1]
        if self._sniper_skip_uid is not None and s.now-self._sniper_skip_seen > 1.5:
            self._sniper_skip_uid = None
        if uid == self._sniper_skip_uid:
            self._sniper_skip_seen = s.now
        want_sniper = bool(
            not s.raising_weapon and self.sniper_slot is not None and s.weapon.name not in SNIPER_WEAPONS
            and s.weapon.name not in (None, "unknown", "knife")
            and shot is not None and (net_confirmed or mark)
            and uid != self._sniper_skip_uid
            and not (self._last_fired_uid == uid and s.now-self._last_fired_at < 1.2)
            and not any(a.uid != uid and a.team == "enemy" and a.protected is not True
                        and dist(p.pos, a.pos) < 30 and self.scene.visible(c.pos, a.head(s.now))
                        for a in current)
            and self.sniper_min_dist <= shot.distance
            <= self.sniper_engage_max_dist
            and s.now >= getattr(self, "_sniper_ban_until", 0.0))
        err_ang = hypot(wrap(aim_yaw - c.yaw - s.kick[0]), aim_pitch - c.pitch - s.kick[1])
        scope_limit = s.weapon.reach if self.manual_assist else 150.
        if self.classic_autoplay:
            scope_limit = self.sniper_engage_max_dist if self.sniper_slot else self.net_engage_max_dist
        ads_want_base = bool(self.ads_enabled and shot is not None and s.weapon.name != "knife"
                             and ((s.weapon.name in SNIPER_WEAPONS and shot.distance > 4.0)
                                  or (5.5 < shot.distance <= scope_limit)))
        if self.adaptive_combat and ads_want_base:
            # React to the measured crossing speed before the lead filter
            # settles. It takes only one fast sample to lose a scoped target.
            observed = min(dist(c.pos, target), dist(actor.pos, p.pos))
            self._ads_on = (shot.distance > HIP_RANGE
                            and (self._ads_on or hypot(*self.inflight_deg) < 6.)
                            and use_scope(sub(launch_target, origin), sub(actor.velocity, p.velocity),
                                          err_ang, scoped=self._ads_on, sniper=s.weapon.name in SNIPER_WEAPONS,
                                          observed_distance=observed, max_distance=scope_limit))
            if self._ads_on:
                # The current lock may still be on a distant player when a
                # second opponent runs into view from the side.
                self._ads_on = not any(
                    a.uid != uid and a.team == "enemy" and a.protected is not True
                    and a.fresh(s.now, .2) and dist(p.pos, a.pos) <= HIP_RANGE
                    and self.scene.visible(c.pos, a.head(s.now)) for a in current)
        elif not ads_want_base or err_ang > 24.0:
            self._ads_on = False
        elif err_ang < 12.0:
            self._ads_on = True
        if s.raising_weapon:
            self._ads_on = False
        use_ads = bool(self._ads_on)
        keys = ()
        blockers = [b for b in current if b.uid != uid]
        moving_clear = False
        engaging = uid in threats or s.incoming_damage or any(
            a.uid in threats and dist(c.pos, a.head(s.now)) <= 24. for a in current)
        matched_step = False
        if self.combat_strafe and (close or allow_strafe(
                engaging=engaging, distance=shot.distance if shot else None,
                ads_enabled=self.ads_enabled, ads=use_ads, weapon=s.weapon.name,
                angle=err_ang, network=net_confirmed)):
            # The keys are applied at the current yaw. The controller can
            # send only a fraction of the requested turn before the next tick.
            matching = self.adaptive_combat and net_confirmed and s.weapon.name == "ar_rifle"
            keys, moving_origin = (open_distance(self.scene, s, launch_target) if close
                                   else self._strafe(s, c.yaw, engaging=engaging,
                                                    match_velocity=actor.velocity if matching else None))
            if keys:
                moving_shot = (solve(moving_origin, target, vel_target, s.weapon, s.latency)
                               if use_ballistics else None)
                moving_clear = bool((mark or net_confirmed) and moving_shot and clear_path(
                    self.scene, moving_shot, blockers, s.latency, sample=s.now))
                if moving_clear or (not mark and not net_confirmed):
                    matched_step = (matching and not close and abs(dot(
                        forward(c.yaw + 90), actor.velocity)) > 1.)
                    origin, shot = moving_origin, moving_shot
                    aim_yaw, aim_pitch = (shot.yaw, shot.pitch) if shot else angles(sub(launch_target, origin))
                    yaw_real = wrap(aim_yaw - c.yaw - s.kick[0])
                    pitch_real = aim_pitch - c.pitch - s.kick[1]
                    yaw = wrap(yaw_real - self.inflight_deg[0])
                    pitch = pitch_real - self.inflight_deg[1]
                else:
                    keys = ()
        else:
            self._strafe_since = None
        if self.adaptive_combat and shot and shot.distance <= HIP_RANGE:
            # A sidestep above can bring the new firing origin closer.
            use_ads = self._ads_on = False
        # Match the target's angular rate during tracking. Keep ballistics,
        # trigger alignment and the final quantized firing ray independent.
        rate = None
        if net_confirmed and 0 < control_dt < .15 and err_ang < 12:
            relative = sub(launch_target, origin)
            y0, p0 = angles(relative)
            tracking = vel_target
            # The intercept uses the mean velocity over the flight. The
            # reticle follows the velocity at impact during a jump. Only
            # extrapolate downward acceleration, never a clamped landing.
            vy = actor.velocity[1]
            if abs(vy) <= 12 and vy > vel_target[1]:
                tracking = (vel_target[0], 2*vel_target[1] - vy, vel_target[2])
            y1, p1 = angles(add(relative, sub(tracking, p.velocity), control_dt))
            cap = 5. if close else 2.
            rate = self._counts(max(-cap, min(cap, wrap(y1 - y0))),
                                max(-cap, min(cap, p1 - p0)), s.gain)
        dx, dy = self._tracking_counts(yaw, pitch, s.gain, close, use_ads, rate)
        flight = shot.flight if shot else None
        if s.raising_weapon:
            # A zero during a weapon animation does not mean a reload. Keep
            # turning towards the visible target, with both buttons released.
            self.aim_settled_since = None
            self._last_debug = dict(target=uid, dist=round(shot.distance, 1) if shot else None)
            return Decision("aim", "slot_raise", dx, dy, keys=keys, flight_s=flight)
        if not mark and not net_confirmed:
            self.aim_settled_since = None
            self._last_debug = {
                "track_sub": "unconfirmed", "yaw_real": round(yaw_real, 4),
                "pitch_real": round(pitch_real, 4), "dist": round(shot.distance, 1) if shot else None,
                "weapon": s.weapon.name, "ammo": p.ammo, "reloading": p.reloading,
            }
            if watching or sniper_threat:
                return self._cover_or_juke(s, current, threats)
            return Decision("aim", "track_aim", dx, dy, flight_s=flight, keys=keys, ads=use_ads)

        if not moving_clear and not clear_path(self.scene, shot, blockers, s.latency, sample=s.now):
            self.aim_settled_since = None
            if watching:
                return self._cover_or_juke(s, current, threats)
            if net_confirmed and self.allow_track_preaim:
                bkind, buid = self._block_cause(shot, blockers, s.latency, s.now)
                self._last_debug = {
                    "track_sub": "blocked", "block_kind": bkind, "block_uid": buid,
                    "yaw_err": round(yaw, 4), "pitch_err": round(pitch, 4),
                    "yaw_real": round(yaw_real, 4), "pitch_real": round(pitch_real, 4),
                    "dx": int(dx), "dy": int(dy), "dist": round(shot.distance, 1) if shot else None,
                    "weapon": s.weapon.name, "ammo": p.ammo, "reloading": p.reloading,
                    "watching": bool(watching), "net_conf": bool(net_confirmed),
            "motion": ("vertical" if abs(actor.velocity[1]) > 1.2 else
                       "moving" if hypot(actor.velocity[0], actor.velocity[2]) > 1. else "still"),
                    "clear_fail": True,
                }
                return Decision("aim", "track_aim", dx, dy, flight_s=flight, keys=keys, ads=use_ads)
            return Decision("wait", "obstructed")
        if want_sniper:
            draw_since = getattr(self, "_sniper_draw_since", None)
            if draw_since is None:
                self._sniper_draw_since = s.now
            elif s.now - draw_since > 1.2:
                self._sniper_ban_until = s.now + 4.0
                self._sniper_skip_uid, self._sniper_skip_seen = uid, s.now
                self._sniper_draw_since = None
                want_sniper = False
        else:
            self._sniper_draw_since = None
        if want_sniper:
            self.aim_settled_since = None
            self._last_debug = {
                "yaw_real": round(yaw_real, 4), "pitch_real": round(pitch_real, 4),
                "dx": int(dx), "dy": int(dy), "dist": round(shot.distance, 1) if shot else None,
                "weapon": s.weapon.name, "ammo": p.ammo, "reloading": p.reloading,
            }
            return Decision("aim", "sniper_draw",
                            max(-150, min(150, int(dx))), max(-150, min(150, int(dy))),
                            flight_s=flight, ads=False, slot=self.sniper_slot)

        # Compare angular error against the apparent target radius, with an
        # input-resolution floor in each axis and a cap at close range.
        sniper = s.weapon.name in SNIPER_WEAPONS
        if sniper:
            tol_x = tol_y = min(0.6, max(0.11, degrees(atan2(0.15, shot.distance))))
        else:
            radius_angle = degrees(atan2(max(s.weapon.radius, self.aim_radius_floor), shot.distance))
            tol_x, tol_y = (min(1.5, max(radius_angle, self.fire_tolerance_px * gain)) for gain in s.gain)
            if self.adaptive_combat and net_confirmed and shot.distance < 10:
                # The same angular cap used at range allowed only 26 mm
                # lateral error at 1 m. Check a bounded physical radius here.
                tol_x = tol_y = max(tol_x, min(12., degrees(atan2(.24, shot.distance))))
        aligned = hypot(yaw_real / tol_x, pitch_real / tol_y) <= 1.
        self._last_debug = None
        if not aligned:
            self.aim_settled_since = None
        elif self.aim_settled_since is None:
            self.aim_settled_since = s.now
        if net_confirmed:
            verified = bool(aligned and self.aim_settled_since is not None
                            and s.now - self.aim_settled_since >= self.aim_settle_s)
        else:
            captures = self._targets[uid].captures
            verified = (sum(s.now - at <= self.mark_window for at in captures) >= 2
                        or (aligned and s.now - self.aim_settled_since >= self.aim_settle_s))

        motion = ("vertical" if abs(actor.velocity[1]) > 1.2 else
                  "moving" if hypot(actor.velocity[0], actor.velocity[2]) > 1. else "still")
        self._last_debug = {
            "yaw_err": round(yaw, 4), "pitch_err": round(pitch, 4),
            "yaw_real": round(yaw_real, 4), "pitch_real": round(pitch_real, 4),
            "inflight": [round(self.inflight_deg[0], 3), round(self.inflight_deg[1], 3)],
            "tol_x": round(tol_x, 4), "tol_y": round(tol_y, 4),
            "dx": int(dx), "dy": int(dy), "aligned": bool(aligned),
            "settled_s": round(s.now - self.aim_settled_since, 3) if self.aim_settled_since is not None else None,
            "cam_age": round(s.now - c.at, 4), "cam_yaw": round(c.yaw, 3), "cam_pitch": round(c.pitch, 3),
            "watching": bool(watching), "net_conf": bool(net_confirmed),
            "motion": motion,
            "weapon": s.weapon.name,
            "ammo": p.ammo, "reloading": p.reloading, "ready_in": bool(s.ready),
            "dist": round(shot.distance, 1) if shot else None,
            "aim_zone": aim_zone,
            "close": close, "ads": use_ads,
            "crossing_step": matched_step,
        }
        weapon_known = ((s.weapon.calibrated
                         or (net_confirmed and self.allow_network_fire
                             and s.weapon.name != "unknown"))
                        and p.ammo is not None and p.ammo > 0 and p.reloading is False)
        ready = s.ready or (self.assume_ready_when_clear and weapon_known)
        corridor_stale = self._stale_ally_near_line(s, target)
        cleared = (weapon_known and self.fire and ready and actor.fresh(s.now, self.track_window)
                   and not corridor_stale)
        may_fire = cleared and s.now >= self.trigger
        # A guard can maintain a physical hold but can never start one.
        # Both routes must pass the same alignment and actual-ray checks.
        sustain = bool(self.auto_fire and s.automatic and net_confirmed and cleared
                       and s.weapon.name == "ar_rifle" and p.ammo >= 2
                       and (actor.hp or 0) > 0 and actor.protected is False
                       and actor.fresh(s.now, .18) and p.fresh(s.now, .18)
                       and s.now - c.at <= .15 and shot.distance <= 50.
                       and (may_fire or self._last_fired_uid == uid))
        if self._last_debug is not None:
            self._last_debug["verified"] = bool(verified)
            self._last_debug["may_fire"] = bool(may_fire)
            self._last_debug["cooling"] = s.now < self.trigger
            self._last_debug["stale_ally"] = corridor_stale
            self._last_debug["target"] = uid
        if not aligned:
            # Use observed turns only while correcting consecutive aim steps.
            # Moving scoped targets and actual firing rays keep the original estimate.
            track_turn = (self.adaptive_combat and self.auto_fire and net_confirmed
                          and s.weapon.name == "ar_rifle"
                          and not self.manual_assist and not self.classic_autoplay
                          and (not use_ads or self._steady_ads(actor, p)))
            if not track_turn:
                self._lead_turn = None
            if track_turn:
                pending, recent = self.inflight_deg, ()
                if self._lead_turn is not None and self._lead_turn.at == previous_tick:
                    pending, recent = self._lead_turn.remaining(s.now, c, s.gain, pending)
                    yaw, pitch = wrap(yaw_real - pending[0]), pitch_real - pending[1]
                    dx, dy = self._tracking_counts(yaw, pitch, s.gain, close, use_ads, rate)
            if self.aim_loop_gain != 1.0:
                if dx == 0 and yaw != 0:
                    dx = 1 if yaw > 0 else -1
                if dy == 0 and pitch != 0:
                    dy = 1 if pitch < 0 else -1
            if track_turn:
                command = (s.now, dx * s.gain[0], -dy * s.gain[1])
                self._lead_turn = LeadTurn(s.now, c, s.gain, pending, (*recent, command))
                self._last_debug.update(lead_inflight=[round(x, 3) for x in pending],
                                        yaw_err=round(yaw, 4), pitch_err=round(pitch, 4),
                                        dx=dx, dy=dy)
            evade_keys = keys
            if not keys and not use_ads and (watching or sniper_threat) and self.pre_aim_juke and threats:
                jd = self._cover_or_juke(s, current, threats)
                if jd.keys and not use_ads:
                    evade_keys = tuple(k.lower() for k in jd.keys)
            return Decision("aim", "lead", dx, dy, flight_s=flight, keys=evade_keys, ads=use_ads)
        if (watching or sniper_threat) and not net_confirmed and (not verified or not may_fire):
            return self._cover_or_juke(s, current, threats)
        if not weapon_known:
            return Decision("wait", "unverified")
        if not verified:
            return Decision("wait", "verify", ads=use_ads)
        if not may_fire and not sustain:
            if (net_confirmed and s.now < self.trigger and (use_ads or keys)
                    and (not keys or moving_clear) and not corridor_stale and ready and self.fire):
                # Keep the verified sidestep through the cooldown. A wait
                # would release WASD and invalidate the next origin estimate.
                return Decision("aim", "guard", dx, dy, keys=keys, ads=use_ads)
            return Decision("wait", "guard", ads=use_ads)

        if self.adaptive_combat and s.weapon.name == "sniper_rifle" and use_ads:
            excess = unmatched_turn(self.inflight_deg, sub(launch_target, origin),
                                    sub(vel_target, p.velocity), s.now-c.at)
            self._last_debug["unmatched_turn_deg"] = round(excess, 4)
            if excess > 1.2*tol_x:
                # The reticle can cross a stationary head mid-turn. Do not
                # reverse the mouse or start a cooldown on this sample.
                return Decision("aim", "sniper_brake", flight_s=flight, ads=True)
        # A moving head can travel more than six counts between samples.
        # Keep the smaller adjustment at rest to avoid amplifying recoil.
        # The alignment gate above and the final path test remain mandatory.
        limit = 16 if aim_zone == "head" and motion != "still" else 6
        fire_yaw, fire_pitch = yaw_real, pitch_real
        if self.adaptive_combat and net_confirmed and not sniper and shot.distance < 10:
            limit = min(96, self.aim_max_px)
            # A large turn can still be queued when the crosshair first
            # reaches the target. Avoid sending the same correction twice.
            # Reserve 30% of the tolerance for uncertainty in this estimate.
            pending = hypot(*self.inflight_deg)
            if pending:
                weight = min(.75, .7 * tol_x / pending)
                fire_yaw -= weight * self.inflight_deg[0]
                fire_pitch -= weight * self.inflight_deg[1]
        fire_dx = max(-limit, min(limit, round(fire_yaw / s.gain[0])))
        fire_dy = max(-limit, min(limit, round(-fire_pitch / s.gain[1])))
        # Check the ray after quantizing to mouse counts as well as the ideal shot.
        residual = hypot(yaw_real - fire_dx * s.gain[0], pitch_real + fire_dy * s.gain[1])
        if residual > 1e-9 or sustain or self.manual_assist or self.classic_autoplay:
            speed = hypot(*shot.path.velocity)
            direction = forward(c.yaw + s.kick[0] + fire_dx * s.gain[0],
                                c.pitch + s.kick[1] - fire_dy * s.gain[1])
            actual = replace(shot, path=replace(shot.path, velocity=tuple(v * speed for v in direction)))
            if not clear_path(self.scene, actual, blockers, s.latency, sample=s.now):
                self.aim_settled_since = None
                if watching:
                    return self._cover_or_juke(s, current, threats)
                # The ideal ray passed, but the smaller correction allowed
                # while firing hit cover. Waiting here can freeze the aim at
                # the same edge forever. Release fire and recheck both rays
                # on the next observation after an ordinary tracking step.
                if self._can_recenter(s, actor, net_confirmed, previous_tick, yaw_real, pitch_real, dx, dy):
                    return Decision("aim", "ray_recenter", dx, dy, flight_s=flight, ads=use_ads)
                return Decision("wait", "obstructed")
            if net_confirmed:
                # The network pick has a modeled capsule. Keep the visual
                # mark path independent of this standing-body approximation.
                feet_at_launch = add(actor.pos, vel_target, s.now - actor.at + s.latency)
                intersects_target = eta(self.scene, actual.path, feet_at_launch, vel_target,
                                        horizon=actual.flight) is not None
                if not intersects_target:
                    self._last_debug["quantized_target_miss"] = True
                    self.aim_settled_since = None
                    return Decision("aim", "lead", dx, dy, flight_s=flight, keys=keys, ads=use_ads)
        if not may_fire:
            return Decision("aim", "guard", fire_dx, fire_dy, keys=keys, ads=use_ads,
                            sustain=sustain)
        self.trigger = s.now + s.weapon.interval
        self.peek = uid
        self.peek_until = self.trigger + self.random.uniform(.07, .22)
        self._last_fired_uid = uid
        self._last_fired_at = s.now
        # Tap duration is the fallback when the hold is not authorized.
        tap_ms = 42 if s.weapon.name == "ar_rifle" else 74
        return Decision("fire", "marked", fire_dx, fire_dy,
                        press_ms=max(1, min(tap_ms, int(800 * s.weapon.interval))),
                        flight_s=flight, keys=keys, ads=use_ads, sustain=sustain)
