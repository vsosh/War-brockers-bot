"""One stationary single/double comparison, only with spawn protection."""

from math import dist, hypot

from .jump_route import clear_takeoff, second_window
from .model import BODY_HEIGHT, MOVE_RADIUS, add
from .runtime import Plan


class JumpCheck:
    def __init__(self):
        self.started = self.launch = self.origin = self.generation = None
        self.last = self.last_server = -1.
        self.report = {"state": "waiting", "trials": [], "skipped": {}}

    def stop(self, reason):
        if self.started is not None and self.report["state"] == "running":
            self.report["state"] = reason
        elif self.started is None:
            skipped = self.report["skipped"]
            skipped[reason] = skipped.get(reason, 0) + 1

    def step(self, scene, snapshot, p, state, server, generation, *, eligible, ready_at):
        if self.report["state"] not in ("waiting", "running"):
            return None
        now, local = p.at, snapshot.local
        if not p.protected:
            return self.stop("spawn_protection")
        if not eligible or not p.focused or p.manual or p.incoming_damage:
            return self.stop("interrupted")
        if (not state or not 0 <= now-state["at"] <= .25 or not local or not local.fresh(now, .2)
                or not server or not server.fresh(now, .25)):
            return self.stop("stale")
        if (not state["active"] or state["ev_type"] != 3 or state["healing"] or state["reloading"]
                or state["crouching"] or state.get("jump_higher") or state.get("parachute")
                or p.reloading or not p.local_ammo):
            return self.stop("player_state")
        allies = {a.uid for a in p.actors if a.team == "ally" or a.hp == 0}
        if any(t.uid not in allies and dist(t.pos, local.pos) < 20 for t in snapshot.remotes):
            return self.stop("nearby")
        if self.started is not None and (now-self.started > 5. or now-self.last > .25
                                         or generation != self.generation):
            return self.stop("timeout")
        self.last = now
        if self.launch is None:
            if state.get("free_fall") or abs(local.velocity[1]) > .65:
                return self.stop("unstable")
            x, y, z = local.pos
            ground = min(scene.floors(x, z, .8), key=lambda h: abs(y-h), default=None)
            if ground is None or abs(y-ground) > .1 or not clear_takeoff(scene, (x,ground,z), 7.7):
                return self.stop("no_clearance")
            rolling = hypot(local.velocity[0],local.velocity[2]) > .65
            if rolling and self.started is None:
                # Releasing WASD can leave up to a couple metres of coast.
                # Check that strip, then check the actual launch point again.
                start = (x,ground,z)
                end = add(start, (local.velocity[0],0.,local.velocity[2]), .23)
                if (not scene.free(start, end, MOVE_RADIUS, BODY_HEIGHT + 7.7)
                        or not clear_takeoff(scene, end, 7.7)):
                    return self.stop("no_braking_room")
            if self.started is None:
                self.generation = generation
                self.report["state"] = "running"
                self.started = now
            if rolling or dist(local.pos, server.pos) > .25:
                if self.origin is None and now - self.started < .45:
                    return Plan(now, "navigate", "check_settle")
                return self.stop("unstable")
            if self.origin is None:
                self.origin = local.pos
                self.stopped = now
            if dist(self.origin, local.pos) > .25:
                return self.stop("drift")
            if now < max(ready_at, self.stopped+.2):
                return Plan(now, "navigate", "check_settle")
            self.launch = self.last_local = self.last_server = now
            self.peak = 0.
            # Some SPEED spawns lose protection within two seconds. Test
            # the optional impulse first while the player is still safe.
            self.trial = dict(kind="single" if self.report["trials"] else "double",
                              server_peak=0., samples=0, second_s=None)
            self.report["trials"].append(self.trial)
            return Plan(now, "navigate", "check_"+self.trial["kind"], jump=True, status="jump")

        trial = self.trial
        age = now - self.launch
        x, y, z = self.origin
        if (age > 2.7 or any(hypot(t.pos[0]-x, t.pos[2]-z) > .35 for t in (server, local))):
            return self.stop("unstable")
        if server.at > self.last_server:
            self.last_server = server.at
            trial["samples"] += 1
            trial["server_peak"] = max(trial["server_peak"], round(server.pos[1]-y, 3))
            if (trial["server_peak"] > .5 and abs(server.pos[1]-y) <= .08
                    and abs(local.pos[1]-y) <= .08 and abs(local.velocity[1]) <= .65):
                trial["landed_s"] = round(age, 3)
                self.launch = None
                if trial["kind"] == "single":
                    return self.stop("finished")
                return Plan(now, "navigate", "check_settle")
        if age > .7 and trial["server_peak"] < .35:
            return self.stop("no_takeoff")
        if local.at > self.last_local:
            self.last_local = local.at
            h = local.pos[1] - y
            self.peak = max(self.peak, h)
            if (trial["kind"] == "double" and trial["second_s"] is None
                    and second_window(age, h, self.peak) and trial["server_peak"] > .35):
                trial["second_s"] = round(age, 3)
                return Plan(now, "navigate", "check_second", jump=True, status="jump")
        return Plan(now, "navigate", "check_air", status="jump")
