"""Magazine management between contacts. All timestamps use the feed clock."""
from math import dist

from .model import add


class RoundClock:
    """Estimate time available for a voluntary SPEED reload, in wall seconds."""

    def __init__(self):
        self.sample = None
        self.rate = 1.

    def observe(self, info):
        if info is None or info.state != 2:
            self.sample, self.rate = None, 1.
            return
        prev, self.sample = self.sample, info
        if prev == info:
            return  # polling the same packet does not change the rate
        self.rate = 1.
        if prev is None or (prev.area, prev.mode) != (info.area, info.mode):
            return
        dt = info.at - prev.at
        # The SPEED timer can run down by four seconds per second. Ignore
        # bursty delivery, long gaps, resets and corrections outside that band.
        if .5 <= dt <= 2.25:
            observed = (prev.game_time - info.game_time) / dt
            if 2.5 <= observed <= 5.5:
                self.rate = 4.

    def remaining(self, now):
        if self.sample and 0 <= now - self.sample.at <= 1.5 and self.sample.game_time >= 0:
            return max(0., self.sample.game_time / self.rate - (now - self.sample.at))
        return None


def screened(scene, feet, enemy):
    """Both head and chest must be behind solid geometry."""
    origin = add(enemy, (0., 2.25, 0.))
    return (not scene.visible(origin, add(feet, (0., 2.25, 0.)))
            and not scene.visible(origin, add(feet, (0., 1.2, 0.))))


class ReloadControl:
    """Track a continuous quiet window and a single outstanding R request."""

    def __init__(self):
        self.quiet_since = None
        self.last_tick = self.sent = float("-inf")
        self.request = None
        self.attempts = 0

    @staticmethod
    def signature(state):
        return state["weapon"], state.get("capacity"), state["ammo"], state.get("weapon_slots")

    def pending(self, now, state):
        if self.request is None:
            return False
        if state and state["at"] > self.sent and (
                state["reloading"] or self.signature(state) != self.request):
            self.request = None
            self.attempts = 0
            return False
        # Cover the command -> server echo gap. A lost command must not
        # prevent returning fire indefinitely.
        return now - self.sent < .45

    def issued(self, now, state):
        self.sent = now
        self.quiet_since = None
        self.request = self.signature(state) if state and state.get("weapon_slots") else None
        self.attempts += 1

    def opportunity(self, scene, snapshot, p, state, *, eligible, reload_s):
        now = p.at
        previous, self.last_tick = self.last_tick, now
        since, self.quiet_since = self.quiet_since, None
        local = snapshot.local
        if (not eligible or not state or not 0 <= now - state["at"] <= .20
                or not state.get("active") or state.get("ev_type") != 3 or state.get("healing")
                or state["reloading"] or p.reloading is not False
                or not 0 < state["ammo"] <= state["capacity"] / 2 or state["ammo"] != p.local_ammo
                or not p.focused or p.manual or p.incoming_damage
                or not local or not local.fresh(now, .20) or abs(local.velocity[1]) > 1.
                or self.attempts >= 2 or state["at"] <= self.sent):
            return None

        # Leave room for an opponent sprinting around the obstacle before
        # the magazine is ready. Test our stopping position as well as now.
        # Include the command and return trip. In the first six live AR
        # reloads the median time from keydown to refill was 1.84 s.
        radius = max(8., 6.5 * (reload_s + 2 * p.latency))
        stop = add(local.pos, local.velocity, now - local.at + .18)
        actors = {a.uid: a for a in p.actors}
        covered = False
        for track in snapshot.remotes:
            actor = actors.get(track.uid)
            if actor and (actor.team == "ally" or actor.hp == 0):
                continue
            future = add(track.pos, track.velocity, min(.45, now - track.at + .25))
            if min(dist(track.pos, local.pos), dist(future, stop)) <= radius:
                return None
            if not actor or actor.team != "enemy":
                continue
            if (not screened(scene, local.pos, track.pos)
                    or not screened(scene, stop, future)):
                return None
            covered = True

        self.quiet_since = since if since is not None and 0 < now - previous <= .25 else now
        critical = state["ammo"] * 4 <= state["capacity"]
        delay = (.45 if critical else 1.1) if covered else (.7 if critical else 1.45)
        quiet = now - self.quiet_since
        if quiet >= delay and now - self.sent >= .95:
            return "reload_low" if critical else "reload_half"
        # Don't emerge from a wall with a nearly empty magazine while
        # confirming the last fraction of a second of a safe opportunity.
        if covered and critical and quiet >= .18 and quiet < delay:
            return "reload_check"
        return None
