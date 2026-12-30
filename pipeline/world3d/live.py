"""Loopback live bridge: browser WebSocket batches -> LiveAgent -> Plan.

The browser side (``world_client.js`` or the Playwright runner) only sends
timestamped binary game frames, vision/HUD facts and receives immutable plan
snapshots.  This module never reads raw sockets or files from ``tick``.

Safety defaults: observation only.  ``fire`` and ``auto_navigate`` stay
``False`` unless requested; execution is gated by an explicit mode whose
strongest levels require matching agent flags.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
import secrets
import threading
import time
from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import LiveAgent
from .model import Mark
from .runtime import Plan

def _summary(values):
    if not values:
        return {"n": 0}
    data = sorted(values)
    return {
        "n": len(data),
        "median": round(data[len(data) // 2], 2),
        "p95": round(data[math.ceil(0.95 * len(data)) - 1], 2),
        "p99": round(data[math.ceil(0.99 * len(data)) - 1], 2),
        "max": round(data[-1], 2),
    }


MODES = ("observe", "aim", "move", "fire")
MAX_FRAMES = 256
MAX_FRAME = 65536
MAX_BODY = 1_000_000
MAX_MARKS = 64
ALLOWED_ORIGINS = ("https://warbrokers.io", "https://www.warbrokers.io")


def _finite(value, *, name="value", low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid {name}")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Invalid {name}") from None
    if not math.isfinite(number):
        raise ValueError(f"Invalid {name}")
    if low is not None and number < low:
        raise ValueError(f"Invalid {name}")
    if high is not None and number > high:
        raise ValueError(f"Invalid {name}")
    return number


def _int(value, *, name="value", low=None, high=None):
    if type(value) is not int:
        raise ValueError(f"Invalid {name}")
    if low is not None and value < low:
        raise ValueError(f"Invalid {name}")
    if high is not None and value > high:
        raise ValueError(f"Invalid {name}")
    return value


def plan_dict(plan: Plan):
    """JSON-safe plan snapshot.  No objects or floats may become NaN."""
    slot = getattr(plan, "slot", None)
    if slot is not None:
        _int(slot, name="slot")
    taps = getattr(plan, "taps", ())
    if taps is None:
        taps = ()
    if not isinstance(taps, (list, tuple)) or any(not isinstance(tap, str) for tap in taps):
        raise ValueError("Invalid taps")
    return {
        "at": round(plan.at, 6),
        "action": plan.action,
        "reason": plan.reason,
        "dx": int(plan.dx),
        "dy": int(plan.dy),
        "press_ms": int(plan.press_ms),
        "weapon_code": getattr(plan, "weapon_code", None),
        "cooldown_ms": getattr(plan, "cooldown_ms", 0) if plan.action == "fire" or getattr(plan, "sustain", False) else 0,
        "sustain": bool(getattr(plan, "sustain", False)),
        "repeat_ms": getattr(plan, "repeat_ms", None),
        "keys": list(plan.keys),
        "jump": bool(plan.jump),
        "turn": float(plan.turn),
        "waypoint": None if plan.waypoint is None else list(plan.waypoint),
        "status": plan.status,
        "target": plan.target,
        "flight_s": plan.flight_s,
        "shot_eta_s": plan.shot_eta_s,
        "replan": bool(plan.replan),
        "route_length": plan.route_length,
        "route_exposure": plan.route_exposure,
        "ads": bool(getattr(plan, "ads", False)),
        "breath": bool(getattr(plan, "breath", False)),
        "crouch": bool(getattr(plan, "crouch", False)),
        "sprint": bool(getattr(plan, "sprint", False)),
        "slot": slot,
        "taps": list(taps),
    }


class WorldBridge:
    """Serialises batches and ticks for one ``LiveAgent`` across threads."""

    def __init__(self, agent, *, mode="observe"):
        if not isinstance(agent, LiveAgent):
            raise ValueError("Expected LiveAgent")
        if mode not in MODES:
            raise ValueError("Unknown execution mode")
        if mode == "fire" and not agent.fire:
            raise ValueError("fire mode needs agent.fire=True")
        self.agent = agent
        self.mode = mode
        self.lock = threading.RLock()
        self.plan_changed = threading.Condition(self.lock)
        self.connection = None
        self.connections = 0
        self._retired_connections = set()
        self._stream_epoch = 0
        self.offset = None
        self.batches = 0
        self.frames = 0
        self.accepted = 0
        self.errors = 0
        self.empty_frames = 0
        self.fenced_frames = 0
        self.ticks = 0
        self.dropped_marks = 0
        self.last_plan = None
        self.last_plan_ms = None
        self._control_pauses = 0
        self._pointer_missing = False
        self.require_live_stream = False
        self.manual_assist = getattr(agent.config, "manual_assist", False) is True
        self._assist_sample = None
        self.plan_seq = 0
        self._plan_generation = agent.feed.generation
        self.out_times = deque(maxlen=512)
        self.in_page_ms = deque(maxlen=512)
        self._last_now = None
        self.stale_ticks = 0
        self._page_generations = []
        self._page_generation = agent.feed.generation
        self._last_frame_ms = None
        self.timing = {name: deque(maxlen=256) for name in (
            "batch", "batch_lock_wait", "ingest", "tick", "tick_lock_wait")}
        self._timing_max = {}

    def _record_timing(self, name, started, *, ended=None):
        elapsed = ((time.perf_counter() if ended is None else ended) - started) * 1000.0
        self.timing[name].append(elapsed)
        self._timing_max[name] = max(elapsed, self._timing_max.get(name, 0.0))

    # -- clocks -----------------------------------------------------------
    def _publish_wait(self, sent_ms, reason):
        self._last_now = self._decision_time(sent_ms)
        self.plan_seq += 1
        self.plan_changed.notify_all()
        self.last_plan = Plan(self._last_now, "wait", reason)
        self.last_plan_ms = sent_ms
        self._plan_generation = self.agent.feed.generation

    def _switch(self, connection, sent_ms, recv, stream_epoch=None):
        if stream_epoch is not None:
            stream_epoch = _int(stream_epoch, name="stream epoch", low=1)
            if stream_epoch != connection:
                raise ValueError("Stream epoch must match connection")
        if (connection in self._retired_connections
                or (stream_epoch is not None and stream_epoch < self._stream_epoch)):
            raise ValueError("Retired connection")
        # A legacy batch can use the current connection, but only an ordered
        # stream can replace a tagged connection.
        if (self._stream_epoch and stream_epoch is None
                and connection != self.connection):
            raise ValueError("Untagged stream handover")
        sample = recv - sent_ms / 1000.0
        if stream_epoch is not None:
            self._stream_epoch = stream_epoch
        if connection != self.connection:
            previous = self.connection
            self.connection = connection
            self.connections += 1
            self.offset = sample
            self._last_now = recv
            self._page_generations = []
            self.in_page_ms.clear()
            self.out_times.clear()
            self._last_frame_ms = None
            self._assist_sample = None
            self.agent.open_connection(recv)
            self._page_generation = self.agent.feed.generation
            if previous is not None:
                self._retired_connections.add(previous)
                # Never carry a plan from the previous socket into the new
                # connection: publish an explicit wait with a new sequence.
                self._publish_wait(sent_ms, "connection")
            else:
                self.last_plan = None
                self.last_plan_ms = None
                self._plan_generation = self._page_generation
            return
        self._reconcile_page_generations()
        # Use the minimum observed latency sample: a delayed batch must not
        # permanently shift the page-to-server offset forwards.
        if sample < self.offset:
            self.offset = sample

    def _clock(self, page_ms):
        return self.offset + page_ms / 1000.0

    def _observation_time(self, page_ms):
        # A current page time can project before a direct observation after
        # an offset improvement. Keep delivered times on the feed clock.
        observed_ms = self.agent.feed.observation_ms
        mapped = self._clock(page_ms)
        return mapped if observed_ms is None else max(mapped, observed_ms / 1000.0)

    def _decision_time(self, page_ms):
        return max(self._observation_time(page_ms), self._last_now)

    def _record_page_generation(self, page_ms, generation):
        """Track feed generations on the browser page clock.

        Generation boundaries are caused by frames whose page timestamps are
        known here.  Keeping a page-clock log keeps capture epochs stable when
        the page-to-server offset improves later.
        """
        page_ms = float(page_ms)
        log = self._page_generations
        if log and log[-1][0] > page_ms:
            page_ms = log[-1][0]
        if not log or log[-1][1] != generation:
            log.append((page_ms, generation))
            self.in_page_ms.clear()
        self._page_generation = generation

    def _reconcile_page_generations(self):
        feed = self.agent.feed
        if self._page_generation == feed.generation:
            return
        # A direct feed transition has only its server time. Freeze its page
        # projection before applying any newer latency estimate.
        for at, generation in feed.generation_changes_since(self._page_generation):
            self._record_page_generation(max(0.0, (at - self.offset) * 1000.0),
                                         generation)
        if self._page_generation != feed.generation:
            # An untimed reset can only be anchored at our last known time.
            self._record_page_generation(
                max(self._last_frame_ms or 0.0, self.last_plan_ms or 0.0),
                feed.generation)

    def _before_generation(self, page_ms):
        return (bool(self._page_generations)
                and page_ms + 1e-9 < self._page_generations[-1][0])

    def epoch_at_page(self, page_ms, *, connection=None):
        """Return ``(connection, generation)`` observed at page time."""
        page_ms = _finite(page_ms, name="capture time", low=0)
        with self.lock:
            if self.offset is None or self.connection is None:
                return None
            if connection is not None and connection != self.connection:
                return None
            self._reconcile_page_generations()
            for at, generation in reversed(self._page_generations):
                if page_ms + 1e-9 >= at:
                    return self.connection, generation
            return None

    # -- input validation -------------------------------------------------
    @staticmethod
    def decode_frames(frames):
        if not isinstance(frames, list) or len(frames) > MAX_FRAMES:
            raise ValueError("Invalid frame batch")
        out = []
        for entry in frames:
            if not isinstance(entry, list) or len(entry) != 3:
                raise ValueError("Invalid frame entry")
            direction, payload, at_ms = entry
            if direction not in ("in", "out") or not isinstance(payload, str):
                raise ValueError("Invalid frame direction")
            try:
                raw = base64.b64decode(payload, validate=True)
            except (binascii.Error, ValueError):
                raise ValueError("Invalid frame payload") from None
            if len(raw) > MAX_FRAME:
                raise ValueError("Frame too large")
            at_ms = _finite(at_ms, name="frame time", low=0)
            out.append((direction, raw, at_ms))
        return out

    @staticmethod
    def _facts(facts):
        if not isinstance(facts, dict):
            raise ValueError("Invalid facts")
        allowed = {"marks", "local_ammo", "reloading", "focused", "manual",
                   "ready", "weapon", "sight", "local_hp",
                   "local_hp_generation"}
        if not set(facts) <= allowed:
            raise ValueError("Unknown facts field")
        marks = facts.get("marks", [])
        if not isinstance(marks, list) or len(marks) > MAX_MARKS:
            raise ValueError("Invalid marks")
        parsed = []
        for row in marks:
            if not isinstance(row, dict) or not {"head", "team", "alive", "at_ms"} <= set(row):
                raise ValueError("Invalid mark")
            head = row["head"]
            if not isinstance(head, list) or len(head) != 4:
                raise ValueError("Invalid mark head")
            x, y, X, Y = (_finite(v, name="mark") for v in head)
            if not (x < X and y < Y):
                raise ValueError("Invalid mark head")
            if row["team"] not in ("ally", "enemy", "unknown", "conflict"):
                raise ValueError("Invalid mark team")
            if type(row["alive"]) is not bool:
                raise ValueError("Invalid mark life")
            protected = row.get("protected")
            if protected is not None and type(protected) is not bool:
                raise ValueError("Invalid mark protection")
            at_ms = _finite(row["at_ms"], name="mark time", low=0)
            uid = row.get("uid")
            if uid is not None:
                uid = _int(uid, name="mark uid", low=0, high=1 << 31)
            parsed.append(((x, y, X, Y), row["team"], row["alive"], at_ms,
                           protected, uid))
        result = {"marks": parsed}
        for key in ("reloading",):
            value = facts.get(key)
            if value is not None and type(value) is not bool:
                raise ValueError(f"Invalid {key}")
            result[key] = value
        for key in ("focused", "manual", "ready"):
            value = facts.get(key)
            if value is not None and type(value) is not bool:
                raise ValueError(f"Invalid {key}")
            result[key] = value
        for key in ("local_ammo", "local_hp"):
            value = facts.get(key)
            if value is not None:
                value = _int(value, name=key, low=0, high=1_000_000)
            result[key] = value
        hp_generation = facts.get("local_hp_generation")
        if hp_generation is not None:
            hp_generation = _int(hp_generation, name="local_hp_generation",
                                 low=0, high=1 << 60)
        result["local_hp_generation"] = hp_generation
        weapon = facts.get("weapon")
        if weapon is not None and (not isinstance(weapon, str)
                                   or not re.fullmatch(r"[a-z0-9_]{1,32}", weapon)):
            raise ValueError("Invalid weapon name")
        result["weapon"] = weapon
        sight = facts.get("sight", "hip")
        if not isinstance(sight, str) or not re.fullmatch(r"[a-z0-9_]{1,16}", sight):
            raise ValueError("Invalid sight")
        result["sight"] = sight
        return result

    # -- operations -------------------------------------------------------
    def batch(self, *, connection, sent_ms, frames, recv, facts=None, tick=False,
              stream_epoch=None):
        """Apply one validated browser batch and optionally return a plan."""
        connection = _int(connection, name="connection", low=1)
        sent_ms = _finite(sent_ms, name="batch time", low=0)
        recv = _finite(recv, name="server time", low=0)
        decoded = self.decode_frames(frames)
        for _, _, at_ms in decoded:
            if at_ms > sent_ms + 1.0:
                raise ValueError("Frame time is in the future")
        parsed = None if facts is None else self._facts(facts)
        if tick and parsed is None:
            parsed = self._facts({})
        started = time.perf_counter()
        with self.lock:
            acquired = time.perf_counter()
            previous_connection = self.connection
            self._switch(connection, sent_ms, recv, stream_epoch)
            self._record_timing("batch_lock_wait", started, ended=acquired)
            switched = self.connection != previous_connection
            accepted = 0
            errors = 0
            empty_frames = 0
            fenced_frames = 0
            ingest_started = time.perf_counter()
            stale_batch = self._before_generation(sent_ms)
            if self.manual_assist and not stale_batch and (
                    self._assist_sample is None or sent_ms >= self._assist_sample[0]):
                # Only a recent explicit opt-in from this page can enable the
                # policy. Independent timer ticks cannot enable it themselves.
                self._assist_sample = (sent_ms, parsed is not None and parsed["manual"] is False)
            ingest_errors = getattr(self.agent, "ingest_errors", 0)
            for direction, raw, at_ms in decoded:
                if stale_batch or self._before_generation(at_ms):
                    fenced_frames += 1
                    continue
                when = self._observation_time(at_ms)
                ingested = self.agent.ingest(direction, raw, when)
                new_errors = getattr(self.agent, "ingest_errors", 0)
                if ingested:
                    accepted += 1
                    self._last_frame_ms = max(self._last_frame_ms or 0.0, at_ms)
                    if direction == "out":
                        self.out_times.append(when)
                    self._record_page_generation(
                        at_ms, self.agent.feed.generation)
                    if direction == "in":
                        self.in_page_ms.append(at_ms)
                elif new_errors > ingest_errors:
                    errors += 1
                else:
                    empty_frames += 1
                ingest_errors = new_errors
            self._record_timing("ingest", ingest_started)
            self.batches += 1
            self.frames += len(decoded)
            self.accepted += accepted
            self.errors += errors
            self.empty_frames += empty_frames
            self.fenced_frames += fenced_frames
            plan = None
            stale = False
            if switched:
                # The connection wait already fences any prior plan.
                self._plan_generation = self.agent.feed.generation
            reset = self._refresh_cached_plan(sent_ms)
            if tick:
                if self._stale_tick(sent_ms):
                    self.stale_ticks += 1
                    stale = True
                elif reset:
                    plan = self.last_plan
                else:
                    plan = self._tick(sent_ms, parsed)
            latest = self.last_plan
            self._record_timing("batch", started)
            return {
                "ok": True,
                "accepted": accepted,
                "errors": errors,
                "empty_frames": empty_frames,
                "fenced_frames": fenced_frames,
                "connection": self.connection,
                "connections": self.connections,
                "generation": self._plan_generation,
                "plan": None if plan is None else plan_dict(plan),
                "latest": None if latest is None else plan_dict(latest),
                "sequence": self.plan_seq,
                "sent_ms": self.last_plan_ms,
                "allow": self.allow(),
                "stale": stale,
            }

    def tick(self, *, connection, sent_ms, facts, recv, stream_epoch=None):
        connection = _int(connection, name="connection", low=1)
        sent_ms = _finite(sent_ms, name="batch time", low=0)
        recv = _finite(recv, name="server time", low=0)
        parsed = self._facts(facts)
        lock_started = time.perf_counter()
        with self.lock:
            acquired = time.perf_counter()
            if self.connection is not None and connection != self.connection:
                raise ValueError("Stale connection tick")
            self._switch(connection, sent_ms, recv, stream_epoch)
            self._record_timing("tick_lock_wait", lock_started, ended=acquired)
            reset = self._refresh_cached_plan(sent_ms)
            stale = self._stale_tick(sent_ms)
            if stale:
                self.stale_ticks += 1
                if self.last_plan is None:
                    # The first tick may predate the first observed frame.
                    self._publish_wait(self._page_generations[-1][0], "world_reset")
                plan = self.last_plan
            elif reset:
                plan = self.last_plan
            else:
                plan = self._tick(sent_ms, parsed)
            encoded = None if plan is None else plan_dict(plan)
            return {
                "ok": True,
                "plan": encoded,
                "latest": encoded,
                "generation": self._plan_generation,
                "sequence": self.plan_seq,
                "sent_ms": self.last_plan_ms,
                "allow": self.allow(),
                "stale": stale,
            }

    def _stale_tick(self, sent_ms):
        return self._before_generation(sent_ms) or (
            self.last_plan_ms is not None and sent_ms < self.last_plan_ms)

    def _refresh_cached_plan(self, sent_ms=0.0):
        if self.offset is None or self._plan_generation == self.agent.feed.generation:
            return False
        self._reconcile_page_generations()
        self.agent._reconcile_objective_generation()
        boundary_ms = self._page_generations[-1][0]
        self._publish_wait(max(sent_ms, self.last_plan_ms or 0.0, boundary_ms),
                           "world_reset")
        return True

    def plan_snapshot(self):
        with self.lock:
            self._refresh_cached_plan()
            latest = None if self.last_plan is None else plan_dict(self.last_plan)
            return {
                "ok": True,
                "connection": self.connection,
                "generation": self._plan_generation,
                "sequence": self.plan_seq,
                "sent_ms": self.last_plan_ms,
                "plan": latest,
                "latest": latest,
                "allow": self.allow(),
            }

    @contextmanager
    def recovering_control(self):
        """Keep receiving world updates without spending a trigger on a menu."""
        with self.lock:
            self._control_pauses += 1
            if self.last_plan_ms is not None and self._plan_generation == self.agent.feed.generation:
                self._publish_wait(self.last_plan_ms, "recovering_control")
        try:
            yield
        finally:
            with self.lock:
                self._control_pauses -= 1

    def stream_fresh(self, sent_ms):
        """Outgoing camera packets are not evidence of fresh server state."""
        return bool(self.in_page_ms and -250 <= sent_ms - max(self.in_page_ms) <= 650)

    def pointer_state(self, locked):
        """Pause autonomous plans between retries, keeping respawn and network ingestion live."""
        with self.lock:
            if self._pointer_missing == (not locked):
                return
            self._pointer_missing = not locked
            if (not locked and self.last_plan_ms is not None and not self.agent.feed.local_dead
                    and self._plan_generation == self.agent.feed.generation):
                self._publish_wait(self.last_plan_ms, "recovering_control")

    def _tick(self, sent_ms, parsed):
        if self.require_live_stream and not self.stream_fresh(sent_ms):
            self._publish_wait(sent_ms, "await_server")
            return self.last_plan
        if (self._control_pauses or self._pointer_missing) and not self.agent.feed.local_dead:
            self._publish_wait(sent_ms, "recovering_control")
            return self.last_plan
        self.ticks += 1
        now = self._decision_time(sent_ms)
        self._last_now = now
        marks = []
        for head, team, alive, at_ms, protected, uid in parsed["marks"]:
            at = self._clock(at_ms)
            if (self._before_generation(at_ms)
                    or not 0 <= now - at <= self.agent.config.mark_window):
                self.dropped_marks += 1
                continue
            marks.append(Mark(head, team, alive, at, protected, uid))
        tick_started = time.perf_counter()
        manual = bool(parsed["manual"])
        if self.manual_assist:
            sample = self._assist_sample
            manual = manual or not (sample and sample[1] and -25 <= sent_ms - sample[0] <= 250)
        plan = self.agent.tick(
            now,
            marks=tuple(marks),
            local_ammo=parsed["local_ammo"],
            reloading=parsed["reloading"],
            focused=True if parsed["focused"] is None else parsed["focused"],
            manual=manual,
            ready=True if parsed["ready"] is None else parsed["ready"],
            weapon_name=parsed["weapon"],
            sight=parsed["sight"],
            local_hp=parsed["local_hp"],
            local_hp_generation=parsed["local_hp_generation"],
        )
        self._record_timing("tick", tick_started)
        # Re-publishing the identical immutable plan retains its sequence
        # and expiry. Clients ignore a sequence they have already consumed.
        if plan is self.last_plan and self._plan_generation == self.agent.feed.generation:
            return plan
        self.plan_seq += 1
        self.plan_changed.notify_all()
        self.last_plan = plan
        self.last_plan_ms = sent_ms
        self._plan_generation = self.agent.feed.generation
        return plan

    def allow(self):
        mouse = self.mode in ("aim", "move", "fire")
        keys = self.mode in ("move", "fire")
        fire = self.mode == "fire" and self.agent.fire
        return {"mouse": mouse, "keys": keys, "fire": fire}

    def summary(self):
        with self.lock:
            data = {
                "mode": self.mode,
                "connection": self.connection,
                "connections": self.connections,
                "batches": self.batches,
                "frames": self.frames,
                "accepted": self.accepted,
                "errors": self.errors,
                "empty_frames": self.empty_frames,
                "fenced_frames": self.fenced_frames,
                "ticks": self.ticks,
                "dropped_marks": self.dropped_marks,
                "plan_seq": self.plan_seq,
                "plan_sent_ms": self.last_plan_ms,
                "stale_ticks": self.stale_ticks,
                "allow": self.allow(),
                "timing": {
                    key: _summary(values)
                    for key, values in self.timing.items()
                },
                "timing_run_max_ms": {key: round(value, 2)
                                      for key, value in self._timing_max.items()},
                "agent": self.agent.summary(),
            }
            return data


class WorldHandler(BaseHTTPRequestHandler):
    timeout = 3

    def log_message(self, *args):
        pass

    def _cors(self):
        origin = self.headers.get("Origin")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            return True
        return False

    def _json(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _error(self, status, error):
        self._json(status, {"ok": False, "error": error})

    def _authorized(self, endpoint):
        if self.path != endpoint:
            self._error(404, "not_found")
            return False
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self._error(404, "not_found")
            return False
        if not secrets.compare_digest(
            self.headers.get("Authorization", "").encode(),
            b"Bearer " + self.server.key.encode(),
        ):
            self._error(403, "denied")
            return False
        return True

    def do_OPTIONS(self):
        if self.path not in ("/world/batch", "/world/tick", "/world/status",
                             "/world/plan", "/world/plans"):
            return self._error(404, "not_found")
        if self.headers.get("Origin") not in ALLOWED_ORIGINS:
            return self._error(403, "origin")
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "authorization, content-type")
        if self.headers.get("Access-Control-Request-Private-Network") == "true":
            self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", "3600")
        self.end_headers()

    def _plans(self):
        """One short-lived loopback stream. No history or pending fire queue."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self._cors()
        self.end_headers()
        bridge = self.server.bridge
        seq = -1
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            with bridge.plan_changed:
                if not bridge.plan_changed.wait_for(lambda: bridge.plan_seq != seq, timeout=2):
                    return
                result = bridge.plan_snapshot()
                seq = result["sequence"]
            # Slow readers must never hold the game loop lock.
            try:
                self.wfile.write(json.dumps(result, allow_nan=False).encode() + b"\n")
            except (ConnectionError, TimeoutError):
                return

    def do_GET(self):
        if self.path == "/world/plans":
            if self._authorized("/world/plans"):
                self._plans()
            return
        if self.path == "/world/plan":
            if not self._authorized("/world/plan"):
                return
            self._json(200, self.server.bridge.plan_snapshot())
            return
        if self._authorized("/world/status"):
            self._json(200, {"ok": True, **self.server.bridge.summary()})

    def _body(self):
        ctype = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
        if ctype != "application/json":
            self._error(415, "content_type")
            return None
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._error(400, "length")
            return None
        if not 0 < length <= MAX_BODY:
            self._error(413 if length > MAX_BODY else 400, "size")
            return None
        data = self.rfile.read(length)
        if len(data) != length:
            self._error(400, "truncated")
            return None
        try:
            body = json.loads(data)
        except (ValueError, UnicodeError):
            self._error(400, "json")
            return None
        if not isinstance(body, dict):
            self._error(400, "json")
            return None
        return body

    def do_POST(self):
        if self.path not in ("/world/batch", "/world/tick"):
            return self._error(404, "not_found")
        if not self._authorized(self.path):
            return
        body = self._body()
        if body is None:
            return
        recv = time.monotonic()
        bridge = self.server.bridge
        try:
            if self.path == "/world/batch":
                if not {"connection", "sent_ms", "frames"} <= set(body):
                    raise ValueError("Missing batch field")
                if not set(body) <= {"connection", "sent_ms", "frames", "facts",
                                     "tick", "stream_epoch"}:
                    raise ValueError("Unknown batch field")
                tick = body.get("tick", False)
                if type(tick) is not bool:
                    raise ValueError("Invalid tick flag")
                result = bridge.batch(
                    connection=body["connection"], sent_ms=body["sent_ms"],
                    frames=body["frames"], recv=recv,
                    facts=body.get("facts"), tick=tick,
                    stream_epoch=body.get("stream_epoch"),
                )
            else:
                required = {"connection", "sent_ms", "facts"}
                if not required <= set(body) <= required | {"stream_epoch"}:
                    raise ValueError("Invalid tick body")
                result = bridge.tick(
                    connection=body["connection"], sent_ms=body["sent_ms"],
                    facts=body["facts"], recv=recv,
                    stream_epoch=body.get("stream_epoch"),
                )
        except (ValueError, TypeError):
            self._error(400, "invalid")
            return
        self._json(200, result)


class WorldServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, bridge, *, port=0, key=None):
        if not isinstance(bridge, WorldBridge):
            raise ValueError("Expected WorldBridge")
        self.bridge = bridge
        self.key = key or secrets.token_urlsafe(32)
        if not self.key.isascii() or len(self.key) < 24:
            raise ValueError("Weak local key")
        super().__init__(("127.0.0.1", port), WorldHandler)


def write_config(path, port, key):
    """Write the loopback connection config atomically with mode 0600."""
    import os
    import tempfile

    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    config = {"url": f"http://127.0.0.1:{port}/world", "key": key}
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(config, out)
        os.chmod(out.name, 0o600)
    os.replace(out.name, path)
    return config
