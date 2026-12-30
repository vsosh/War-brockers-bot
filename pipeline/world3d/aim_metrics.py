"""Measure aiming, input delivery, and independent observations in live matches."""
from collections import Counter, deque
from math import dist, hypot
from statistics import median

from .combat_motion import HIP_RANGE
from .weapon_control import OPENING_RIFLES


def _stats(values):
    if not values:
        return {"n": 0}
    return dict(n=len(values), min=round(min(values), 3),
                median=round(median(values), 3), max=round(max(values), 3))


class AimLog:
    """Keep clock domains separate. Only page timestamps can be joined to JS inputs."""
    def __init__(self):
        self.counts = Counter()
        self.shots = deque(maxlen=1024)
        self.ammo = deque(maxlen=1024)
        self.reloads = deque(maxlen=256)
        self.pending_reload = None
        self.markers = deque(maxlen=1024)
        self.gauges = deque(maxlen=1024)
        self.distances = deque(maxlen=4096)
        self.errors = deque(maxlen=4096)
        self.first_align = deque(maxlen=1024)
        self.last_mag = self.last_marker = self.lock = None
        self.last_seq = None
        self.observed_rounds = 0

    def observe(self, agent, result, page_ms, connection):
        seq, plan = result["sequence"], result["plan"]
        if result["stale"] or self.last_seq == seq:
            return
        self.last_seq = seq
        now = plan["at"]
        epoch = (connection, agent.feed.generation)
        if plan["reason"] in ("results", "dead") or agent.feed.local_dead:
            self.lock = self.last_mag = self.pending_reload = None
            return
        state = agent.feed.local_player_state(now, window=.5)
        self._magazine(state, epoch, page_ms)
        self._reload(state, epoch, page_ms, plan, seq)
        p = agent._last_perception
        if p is None or abs(p.at - now) > .00001:
            self.lock = None
            return
        enemies = {a.uid: a for a in p.actors if a.team == "enemy" and a.hp != 0}
        snapshot = agent.feed.snapshot(p.at)
        remotes = [t for t in snapshot.remotes
                   if t.uid in enemies and t.fresh(p.at, agent.config.track_window)]
        self.counts["observed"] += 1
        if remotes:
            self.counts["with_enemy"] += 1
            self.distances.append(min(dist(t.pos, p.camera.pos) for t in remotes))
            if any(enemies[t.uid].protected is False and enemies[t.uid].vehicle_type in (None, 3)
                   for t in remotes):
                self.counts["with_unprotected_infantry"] += 1
        debug = agent.runtime.policy._last_debug or {}
        if plan["reason"].startswith("sniper_") and plan["action"] == "switch":
            self.counts[plan["reason"]] += 1
        if p.weapon.name in OPENING_RIFLES.values():
            self.counts["sniper_equipped_ticks"] += 1
            if plan.get("breath"):
                self.counts["sniper_breath_ticks"] += 1
            if plan["reason"] == "sniper_settle":
                self.counts["sniper_settle_ticks"] += 1
            if plan["reason"] == "sniper_brake":
                self.counts["sniper_brake_ticks"] += 1
            if plan["action"] == "fire":
                self.counts["sniper_fire_plans"] += 1
        if plan["reason"] == "knife_draw" and plan["action"] == "switch":
            self.counts["knife_draw"] += 1
        if plan["reason"] == "knife" and plan["action"] == "fire":
            self.counts["knife_strikes"] += 1
        if debug.get("dist") is not None and debug["dist"] <= HIP_RANGE:
            self.counts["near_samples"] += 1
            if plan.get("ads"):
                self.counts["near_scoped"] += 1
            view = agent.feed.view(now)
            if view and 0 <= now - view.orientation_time <= .20:
                self.counts["near_view_samples"] += 1
                self.counts["near_zoomed"] += int((view.zoom or 0) > 20)
                self.counts["near_iron"] += int(bool(view.flags2 & 0x80))
        if plan.get("sustain"):
            self.counts["auto_" + plan["action"]] += 1
        if debug.get("crossing_step") and plan.get("keys"):
            self.counts["crossing_step"] += 1
        if plan.get("jump") and plan["action"] in ("aim", "reload"):
            self.counts["reload_jumps"] += 1
        if debug.get("close"):
            self.counts["close_samples"] += 1
            self.counts["close_" + plan["action"]] += 1
            if plan.get("ads"):
                self.counts["close_scoped"] += 1
        target = debug.get("target", plan["target"])
        error = None
        if target is not None and "aligned" in debug:
            key = epoch, target, p.weapon.name
            if not self.lock or self.lock[0] != key or now - self.lock[2] > .35:
                self.lock = [key, now, now, False]
                self.counts["engagements"] += 1
            self.lock[2] = now
            self.counts["aim_samples"] += 1
            if debug.get("motion"):
                motion = debug["motion"]
                self.counts["samples_" + motion] += 1
                if debug["aligned"]:
                    self.counts["aligned_" + motion] += 1
                if plan["action"] == "fire":
                    self.counts["fire_" + motion + "_target"] += 1
            if plan.get("keys"):
                self.counts["aim_moving"] += 1
            error = round(hypot(debug["yaw_real"], debug["pitch_real"]), 4)
            self.errors.append(error)
            if debug["aligned"]:
                self.counts["aligned_samples"] += 1
                if not self.lock[3]:
                    self.lock[3] = True
                    self.first_align.append((now - self.lock[1]) * 1000)
                    self.counts["aligned_engagements"] += 1
                if debug.get("cooling"):
                    self.counts["aligned_cooling"] += 1
                elif plan["action"] != "fire":
                    self.counts["held_" + plan["reason"]] += 1
            if debug.get("quantized_target_miss"):
                self.counts["quantized_miss"] += 1
        else:
            self.lock = None
        if plan["action"] == "fire":
            self.counts["fire_plans"] += 1
            if debug.get("aim_zone"):
                self.counts["aimed_" + debug["aim_zone"]] += 1
            if plan.get("keys"):
                self.counts["fire_moving"] += 1
            v = snapshot.local.velocity if snapshot.local is not None else None
            self.shots.append(dict(seq=seq, epoch=epoch, target=target, at=now, at_ms=round(page_ms, 2),
                                   distance=debug.get("dist"), error_deg=error, motion=debug.get("motion"),
                                   unmatched_turn_deg=debug.get("unmatched_turn_deg"),
                                   aim_zone=debug.get("aim_zone"),
                                   sustain=plan.get("sustain", False), close=debug.get("close"),
                                   requested_ads=plan.get("ads"),
                                   requested_breath=plan.get("breath", False),
                                   keys=plan.get("keys", []),
                                   speed_xz=None if v is None else round(hypot(v[0], v[2]), 2),
                                   weapon=p.weapon.name, cooldown_ms=plan.get("cooldown_ms", 0)))

    def _reload(self, state, epoch, page_ms, plan, seq):
        """Join a decision to a later timer and refill within the same life."""
        now = plan["at"]
        row = self.pending_reload
        if row and (row["epoch"] != epoch or now - row["at"] > 6.
                    or plan["action"] == "switch"):
            self.pending_reload = row = None
        if not state or not 0 <= now - state["at"] <= .20:
            if plan["action"] == "fire":
                self.pending_reload = None
            return
        if row and state["at"] > row["at"]:
            if (state["weapon"] != row["weapon"] or state["capacity"] != row["capacity"]
                    or state.get("active") is False):
                self.pending_reload = None
            elif state["reloading"] and "started_ms" not in row:
                row["started_ms"] = round(page_ms, 2)
                self.counts["reload_started"] += 1
            elif not state["reloading"] and state["ammo"] > row["before"]:
                if "started_ms" in row:
                    row.update(refill_ms=round(page_ms, 2), after=state["ammo"])
                    self.counts["reload_refills"] += 1
                    if row["before"] > 0:
                        self.counts["reload_partial_refills"] += 1
                self.pending_reload = None
        # A shot can be authorized on exactly the first full-magazine
        # tick, so process the server sample before invalidating the request.
        if plan["action"] == "fire":
            self.pending_reload = None
        if plan["action"] == "reload":
            self.pending_reload = dict(seq=seq, epoch=epoch, at=now, at_ms=round(page_ms, 2),
                                       reason=plan["reason"], weapon=state["weapon"],
                                       before=state["ammo"], capacity=state["capacity"])
            self.reloads.append(self.pending_reload)
            self.counts["reload_plans"] += 1

    def _magazine(self, state, epoch, page_ms):
        if not state or state["reloading"] or not 0 < state["ammo"] <= state["capacity"]:
            self.last_mag = None
            return
        key = epoch, state["weapon"], state["capacity"]
        if self.last_mag:
            prev, at, count = self.last_mag
            if key == prev and 0 < state["at"] - at <= .6 and state["ammo"] < count:
                self.observed_rounds += count - state["ammo"]
                if state["weapon"] in OPENING_RIFLES:
                    self.counts["sniper_rounds"] += count - state["ammo"]
                self.ammo.append(dict(epoch=epoch, at_ms=round(page_ms, 2), weapon=state["weapon"],
                                      before=count, after=state["ammo"]))
        self.last_mag = key, state["at"], state["ammo"]

    def marker(self, epoch, at_ms, white, red):
        if epoch is None:
            return
        self.counts["hud_samples"] += 1
        active = white or red
        if self.last_marker and active:
            prev, t, already = self.last_marker
            if epoch == prev and not already and 0 < at_ms - t <= 180:
                self.markers.append(dict(epoch=epoch, at_ms=round(at_ms, 2),
                                         color="red" if red else "white"))
        self.last_marker = epoch, at_ms, active

    def input_breakdown(self, sequences, total):
        """Only attribute a browser snapshot when every press has a matching plan."""
        ids = set(sequences)
        if len(ids) != total:
            return None
        delivered = [shot for shot in self.shots if shot["seq"] in ids]
        if len(delivered) != total:
            return None
        return {key:dict(Counter(s[key] for s in delivered if s.get(key)))
                for key in ("motion","aim_zone","weapon")}

    def report(self, client):
        client = client or {}
        taps = {e["seq"]: e["at"] for e in client.get("weaponEvents", ()) if e["action"] == "KeyR"}
        reloads = [dict(row, input_ms=taps.get(row["seq"])) for row in self.reloads]
        for r in reloads:
            r["confirmed"] = (r["input_ms"] is not None and "refill_ms" in r
                              and r["input_ms"] <= r["started_ms"] + 1)
        completed = [r for r in reloads if r["confirmed"]]
        delivered = {e["seq"]: e for e in client.get("weaponEvents", ())
                     if e["action"] == "fire"}
        continued = {seq: press for press, ev in delivered.items() for seq in ev.get("continued", ())}
        shots = []
        for shot in self.shots:
            event = delivered.get(shot["seq"], {})
            shots.append(dict(shot, input_ms=event.get("at"), held_ms=event.get("held_ms"),
                              renewals=event.get("renewals"),
                              continued_from=continued.get(shot["seq"]), stop=event.get("stop"),
                              guard_ms=event.get("guard_ms"),
                              movement=event.get("movement"), move_age_ms=event.get("move_age_ms"),
                              breath_ms=event.get("breath_ms"),
                              ads=event.get("ads")))
        presses = [s for s in shots if s["input_ms"] is not None]
        intervals, early = [], 0
        previous = {}
        for b in presses:
            key = tuple(b["epoch"]), b["weapon"]
            a = previous.get(key)
            previous[key] = b
            if a is None:
                continue
            delta = b["input_ms"] - a["input_ms"]
            guard = a["cooldown_ms"]
            if a.get("guard_ms"):
                guard = a["guard_ms"]
            elif a.get("sustain") and guard and a.get("held_ms"):
                guard *= 1 + max(0, a["held_ms"] - 1) // guard
            early += delta + 1 < guard  # rounded browser times
            if delta <= max(1000, 2 * a["cooldown_ms"]) and a["target"] == b["target"]:
                intervals.append(delta)
        markers = [m for m in self.markers if any(
            s["epoch"] == m["epoch"] and 0 < m["at_ms"] - s["input_ms"] <= 500
            for s in presses)]
        return dict(ticks=dict(self.counts), nearest_enemy_m=_stats(self.distances),
                    aim_error_deg=_stats(self.errors), first_align_ms=_stats(self.first_align),
                    fire_plans=self.counts["fire_plans"], delivered=len(presses),
                    cooldown_skips=client.get("cooldownSkips"), early_inputs=early,
                    repeat_input_ms=_stats(intervals),
                    delivery_ms=_stats([s["input_ms"] - s["at_ms"] for s in presses]),
                    observed_rounds=self.observed_rounds,
                    reloads=reloads, reload_presses=len(taps) if "weaponEvents" in client else None,
                    reload_confirmed=len(completed) if "weaponEvents" in client else None,
                    partial_confirmed=sum(r["before"] > 0 for r in completed) if "weaponEvents" in client else None,
                    long_holds=client.get("longHolds"), auto_starts=client.get("autoStarts"),
                    stop_reasons=dict(Counter(s["stop"] for s in presses if s.get("stop"))),
                    renewals=client.get("autoRenewals"), continued=client.get("autoContinued"),
                    timeouts=client.get("autoTimeouts"),
                    marker_onsets_after_input=len(markers), markers=list(self.markers),
                    breath_gauge=list(self.gauges), shots=shots, magazine=list(self.ammo))
