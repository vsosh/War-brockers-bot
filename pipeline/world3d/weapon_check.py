"""One bounded guest input check. Never delegates to combat targeting."""
from .agent import LiveAgent
from .runtime import Plan


class WeaponCheckAgent(LiveAgent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.check = dict(status="incomplete", phase="start", steps=[], samples=[])
        self.started = self.issued = self.generation = None
        self.last_turn = -100.
        self.last_sample = None

    def _stop(self, now, reason):
        self.check.update(status="passed" if reason == "done" else "failed", reason=reason)
        return Plan(now, "wait", "check_" + reason)

    def _advance(self, now, phase, observed):
        self.check["steps"].append(dict(phase=self.check["phase"], at=round(now, 3),
                                        elapsed_ms=round((now - self.issued)*1000),
                                        observed=observed))
        self.issued = None
        self.check["phase"] = phase

    def tick(self, now, *, focused=True, manual=False, **kwargs):
        self.ticks += 1
        plan = self._check_tick(now, focused and not manual)
        if plan is not self._last_plan:
            self._last_plan = plan
            self._record(plan)
        return plan

    def _check_tick(self, now, enabled):
        phase = self.check["phase"]
        if not self.fire:
            return self._stop(now, "disabled")
        if self.check["status"] != "incomplete":
            return Plan(now, "wait", "check_end")
        f = self.feed
        status = f.local_status(now, window=.5)
        state = f.local_player_state(now, window=.5)
        view = f.view(now)
        if self.generation is not None and f.generation != self.generation:
            return self._stop(now, "generation")
        if f.local_dead or (status and status.hp <= 0):
            return self._stop(now, "dead")
        if self.issued is not None and now - self.issued > 6:
            return self._stop(now, "timeout_" + phase)
        if not (enabled and status and state and view and f.map_info and f.map_info.state == 2
                and 0 <= now - view.orientation_time <= .35):
            return Plan(now, "wait", "check_no_data")
        iron = bool(view.flags2 & 0x80)
        code, weapon, estimate, busy = self._weapon_state(now, status, state, None, None, None)
        gun, ammo, cap = state["weapon"], state["ammo"], state["capacity"]
        sample = dict(weapon=gun, ammo=ammo, capacity=cap, timer=state["reload_timer"],
                      active=state["active"], vehicle=state["ev_type"], iron=iron,
                      pitch=round(view.pitch, 1), zoom=view.zoom)
        if sample != self.last_sample and len(self.check["samples"]) < 150:
            self.check["samples"].append(dict(t=round(now, 3), phase=phase, **sample))
            self.last_sample = sample
        slots = tuple(state.get("weapon_slots", ()))
        if status.weapon != gun:
            return Plan(now, "wait", "check_state_mismatch")
        if phase == "start":
            if self.started is None:
                self.started = now
            self.check["slots"] = slots
            if len(slots) != 7 or slots[0] != 0 or slots[2] != 2:
                return self._stop(now, "loadout")
            if now - self.started < .7 or gun not in (0, 5, 13):
                return Plan(now, "aim", "check_ready")
            self.generation = f.generation
            phase = self.check["phase"] = "pistol"
        if slots != self.check["slots"] or state["ev_type"] != 3 or not state["active"]:
            return self._stop(now, "player_state")
        idle = Plan(now, "aim", "check_" + phase)
        if phase in ("pistol", "rifle"):
            desired, slot, following = (2, 3, "rifle") if phase == "pistol" else (0, 1, "ads_on")
            if self.issued is not None and state["at"] > self.issued and gun == desired:
                if not busy and 0 < ammo <= cap:
                    self._advance(now, following, gun)
                return idle
            plan = self.slot_control.resolve(Plan(now, "switch", idle.reason, slot=slot), state)
            if plan.action == "switch" and self.issued is None:
                self.issued = now
            return plan
        if gun != 0 or status.weapon != 0:
            return self._stop(now, "weapon_changed")
        if phase in ("ads_on", "ads_off"):
            desired = phase == "ads_on"
            if self.issued is None:
                if desired and iron:
                    return idle
                self.issued = now
            if (view.orientation_time > self.issued and iron is desired
                    and (view.zoom > 20) == desired and now - self.issued >= .2):
                self._advance(now, "ads_off" if desired else "down", iron)
            return Plan(now, "aim", idle.reason, ads=desired)
        if phase == "down":
            if self.issued is None:
                self.issued = now
            if now - self.last_turn < .15:
                return idle
            if view.pitch < 55:
                self.last_turn = now
                return Plan(now, "aim", idle.reason, dy=180)
            self._advance(now, "shot", round(view.pitch, 1))
            return idle
        if phase == "shot":
            if self.issued is None:
                if not (55 <= view.pitch <= 90 and not iron and view.zoom <= 20
                        and ammo == cap and self.slot_control.permits(
                            "fire", state, code, estimate, busy)):
                    return self._stop(now, "shot_guard")
                self.issued = now
                self.check["initial_ammo"] = ammo
                self._record_burst(now, weapon, 70)
                return Plan(now, "fire", idle.reason, press_ms=70)
            if (state["at"] > self.issued and not busy and
                    0 < ammo < self.check["initial_ammo"] == cap):
                self._advance(now, "reload", ammo)
            elif (self._last_plan.action == "fire" and now - self.issued < .22
                  and 55 <= view.pitch <= 90 and not iron and view.zoom <= 20
                  and ammo == cap and self.slot_control.permits(
                      "fire", state, code, ammo, busy)):
                return self._last_plan
            return idle
        if phase == "reload":
            if self.issued is None:
                if not self.slot_control.permits("reload", state, code, estimate, busy):
                    return self._stop(now, "reload_guard")
                self.issued = now
                return Plan(now, "reload", idle.reason)
            if state["at"] > self.issued and state["reloading"]:
                self._advance(now, "refill", state["reload_timer"])
                self.issued = now
            elif (self._last_plan.action == "reload" and now - self.issued < .22
                  and self.slot_control.permits("reload", state, code, ammo, busy)):
                return self._last_plan
            return idle
        if (phase == "refill" and state["at"] > self.issued and not busy
                and ammo == cap == self.check["initial_ammo"]):
            self._advance(now, "done", ammo)
            return self._stop(now, "done")
        return idle

    def result(self, client):
        actions = [e["action"] for e in (client or {}).get("weaponEvents", ())]
        result = dict(self.check, inputs=actions)
        expected = ["Digit3", "Digit1", "ads_on", "ads_off", "fire", "KeyR"]
        result["exact_inputs"] = actions == expected
        if result["status"] == "passed" and (actions != expected or client.get("fireEvents") != 1):
            result.update(status="failed", reason="unexpected_inputs")
        return result
