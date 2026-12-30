"""Synchronize requested keyboard slots with the active weapon in 0x0a."""
from dataclasses import replace
from math import hypot

from .runtime import Plan
from .weapon_profiles import GUN_NAMES

# These are the scoped rifles supported as a secondary opening weapon.
OPENING_RIFLES = {code: GUN_NAMES[code] for code in (6, 21, 35)}
# The new slot is reported roughly 0.7–0.85 s before its magazine in SPEED.
RAISE_WINDOW = 1.1
# The AR slot was visible 0.31–0.57 s before its magazine after a knife.
AR_RAISE_WINDOW = .7


class SniperOpening:
    """Time one scoped attempt, with server-confirmed weapon transitions."""

    def __init__(self):
        self.weapon = None
        self.cooldowns = {}
        self.target = self.shot_at = self.returning = None
        self.equipped_at = self.seen_at = float("-inf")
        self.ready_at = None
        self.hold = None

    def steady(self, plan, uid, local, view, flags, state, scoped, *, preserve_hold=False):
        """Stop before holding Shift. Only a new camera sample can release a shot."""
        now = plan.at
        plan = replace(plan, keys=(), sprint=False, jump=False)
        stationary = (
            scoped and uid is not None and flags and local
            and not any(flags.get(k) for k in ("accel", "brake", "steer_right", "steer_left",
                                                "jump", "sprint"))
            and not state.get("free_fall") and not state.get("parachute")
            and hypot(local.velocity[0], local.velocity[2]) <= .35
            and abs(local.velocity[1]) <= .55 and abs(view.vertical_speed) <= .55)
        still = stationary and local.fresh(now, .20) and 0 <= now-view.orientation_time <= .18
        if (preserve_hold and stationary and not still and self.hold and self.hold[0] == uid
                and 0 <= now-self.hold[2] <= .12 and local.fresh(now, .25)
                and 0 <= now-view.orientation_time <= .25):
            # At 16 Hz the third tick may still see the previous ~190 ms
            # camera sample. Preserve an existing Shift press without
            # renewing its timestamp, repeating a correction or firing.
            return Plan(now, "aim", "sniper_frame", target=uid, ads=True, breath=True,
                        weapon_code=6)
        if plan.reason == "sniper_verify":
            # Keep the press through the frame where Unity samples the trigger.
            if not self.hold or self.shot_at is None or now-self.shot_at > .13:
                still = False
        if not still:
            self.hold = None
        else:
            if not self.hold or uid != self.hold[0] or not 0 <= now-self.hold[2] <= .20:
                self.hold = (uid, now, now)
            self.hold = (uid, self.hold[1], now)
            plan = replace(plan, target=uid, breath=True, weapon_code=6)
        if plan.action == "fire" and (not self.hold or now-self.hold[1] < .12
                                      or view.orientation_time <= self.hold[1]):
            if preserve_hold and self.hold:
                # The final correction belongs to the single firing frame.
                # Repeating it while waiting can walk the reticle off the head.
                plan = replace(plan, dx=0, dy=0)
            return replace(plan, action="aim", reason="sniper_settle" if scoped else "ads_open",
                           press_ms=0, cooldown_ms=0)
        return plan

    def sync(self, pol, code, now):
        if code is None or self.weapon == code:
            return
        if self.weapon is not None:
            self.cooldowns[self.weapon] = pol.trigger
            pol.trigger = self.cooldowns.get(code, float("-inf"))
        self.weapon = code
        self.hold = None
        self.equipped_at = self.seen_at = now
        self.ready_at = None
        self.shot_at = self.returning = None
        if code not in OPENING_RIFLES:
            self.target = None

    def decide(self, pol, plan, primary, state, *, close_threat=False,
               distance=None, target_down=False):
        now = plan.at
        if plan.reason == "sniper_draw":
            self.target = plan.target
            return plan
        if (self.weapon not in OPENING_RIFLES or not primary or not state
                or not 0 <= now-state["at"] <= .25 or state["weapon"] != self.weapon
                or plan.reason in ("dead", "no_control", "stale", "results", "no_local")
                or plan.action == "evade" or plan.reason.startswith("knife")):
            return plan
        age = now-self.equipped_at
        if self.ready_at is None and state["ammo"] and not state["reloading"]:
            # A late sample after a control gap must not renew an expired attempt.
            self.ready_at = now if age <= RAISE_WINDOW else self.equipped_at
            # Magazine readiness alone is not a new sighting of the selected target.
            if self.target is None:
                self.seen_at = now
        uid = plan.target if plan.target is not None else (pol.lock[0] if pol.lock else None)
        if uid is not None and distance is not None and self.shot_at is None:
            self.seen_at = now
            self.target = uid
        reason = self.returning
        if not reason:
            if target_down and (self.shot_at is not None or uid is None):
                reason = "sniper_cleared"
            elif close_threat or (distance is not None and distance < pol.sniper_min_dist - 8.):
                reason = "sniper_close"
            elif self.shot_at is not None:
                if now-self.shot_at >= .26:
                    reason = "sniper_followup"
                else:
                    return Plan(now, "aim", "sniper_verify", target=self.target, ads=True)
            elif age >= RAISE_WINDOW and not state["ammo"]:
                reason = "sniper_empty"
            elif age > 2.45 or (self.ready_at is not None and now-self.ready_at > 1.65):
                reason = "sniper_timeout"
            elif now-self.seen_at > .55 and (self.target is not None or (
                    self.ready_at is not None and not state["reloading"])):
                reason = "sniper_lost"
        if not reason:
            return plan
        if self.returning is None:
            self.returning = reason
            # A confirmed death ends this contact. Ready the AR during the
            # bolt cycle, without banning the victim's next life.
            if self.shot_at is not None:
                until = max(pol.trigger, self.shot_at + .4)
            else:
                until = now + 3.
            pol._sniper_ban_until = max(pol._sniper_ban_until, until)
            if not target_down:
                pol._sniper_skip_uid, pol._sniper_skip_seen = self.target, now
        return Plan(now, "switch", reason, slot=primary, keys=plan.keys, target=self.target)


class SlotController:
    def __init__(self):
        self.slots = ()
        self.pending = None
        self.sent_at = float("-inf")
        self.changed_at = float("-inf")
        self.raising_until = float("-inf")
        self.weapon = None

    def observe(self, state):
        if not state:
            return
        slots = tuple(state.get("weapon_slots", ()))
        if len(slots) != 7 or not any(slots):
            return  # legacy recordings without a populated loadout
        if slots != self.slots:
            self.slots = slots
            self.pending = None
            self.sent_at = float("-inf")
            self.raising_until = float("-inf")
        if self.weapon != state["weapon"]:
            if self.weapon is not None:
                self.changed_at = state["at"]
                scoped_change = self.weapon in OPENING_RIFLES or state["weapon"] in OPENING_RIFLES
                if scoped_change:
                    self.raising_until = self.changed_at + RAISE_WINDOW
                elif self.weapon == 13 and state["weapon"] == 0:
                    self.raising_until = self.changed_at + AR_RAISE_WINDOW
                else:
                    self.raising_until = float("-inf")
            self.weapon = state["weapon"]
        # A timer longer than the entire raise animation is a real reload.
        # Allow for quantization of the server timer to tenths of a second.
        long_reload = (state["at"] < self.raising_until
                       and state.get("reload_timer", 0.) > self.raising_until - self.changed_at + .05)
        if state.get("ammo") or self.weapon == 13 or long_reload:
            self.raising_until = float("-inf")
        if (self.pending and state["at"] > self.sent_at
                and self.weapon == slots[self.pending - 1]):
            self.pending = None

    def resolve(self, plan, state):
        """Emit one explicit switch, then wait for fresh state before firing."""
        if plan.action == "wait":
            return plan
        now = plan.at
        slot = plan.slot
        valid = (state is not None and self.slots and
                 tuple(state.get("weapon_slots", ())) == self.slots)
        if slot and valid and self.slots[slot-1] == self.weapon:
            slot = None
            plan = replace(plan, slot=None)
        if slot and valid:
            elapsed = now - self.sent_at
            if elapsed >= (1.2 if slot == self.pending else .4):
                self.pending, self.sent_at = slot, now
                elapsed = 0.
            # Polls read the latest plan only. Keep the same request visible
            # briefly. The browser coalesces it into one physical key press.
            if slot == self.pending and elapsed < .25:
                return replace(plan, action="switch", press_ms=0, ads=False, taps=(),
                               sustain=False, cooldown_ms=0, repeat_ms=None)
        if self.pending and now - self.sent_at > 1.2:
            self.pending = None
        if slot or plan.action == "switch" or (self.pending and plan.action in ("fire", "reload")):
            return replace(plan, action="aim", reason="slot_wait", slot=None,
                           press_ms=0, ads=False, taps=(), sustain=False, cooldown_ms=0, repeat_ms=None)
        return plan

    def permits(self, action, state, code, ammo, reloading):
        """Guard against transient empty magazines and stale loadouts."""
        if not self.slots:
            return True  # legacy HUD-only path, gated by policy
        if (self.pending or not state or state["weapon"] != code or code not in self.slots
                or tuple(state.get("weapon_slots", ())) != self.slots
                or state.get("active") is False or state.get("ev_type", 3) != 3):
            return False
        if code == 13:
            return action == "fire" and not state["reloading"]
        if reloading is not False or not 0 <= state["ammo"] <= state.get("capacity", 255):
            return False
        if action == "reload":
            return state["ammo"] < state.get("capacity", 255)
        return bool(ammo and state["ammo"])
