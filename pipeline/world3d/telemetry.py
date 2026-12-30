"""Read-only Playwright adapter. No raw bytes, URLs or player names go to disk."""

import json
import math
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import protocol, protocol_ext


def _local_fields(state):
    return {
        "yaw": state.yaw,
        "pitch": state.pitch,
        "roll": state.roll,
        "pos": list(state.pos),
        "button": state.button,
        "zoom": state.zoom,
        "flags": state.flags,
        "flags2": state.flags2,
        "heading": state.heading,
        "run_time_us": state.run_time_us,
        "vertical_speed": state.vertical_speed,
        "simulation_source": state.simulation_source,
    }


def _entity_fields(alias, state):
    return [alias, *state.pos, state.pitch, state.roll, state.yaw,
            state.turret_yaw, state.gun_pitch]


def _position_ok(pos):
    """Reject all-zero placeholders and implausible coordinates."""
    return bool(
        any(abs(v) > 1e-4 for v in pos)
        and all(math.isfinite(v) and abs(v) <= 1e4 for v in pos)
    )


def _bullet_fields(bullet):
    return {
        "kind": bullet.opcode,
        "type": bullet.type,
        "pos": list(bullet.pos),
        "rotation": list(bullet.rotation),
        "speed": bullet.speed,
        "instance": bullet.instance,
    }


class Decoder:
    """Connection-local v282 decoder producing JSON-safe Capture fields.

    The decoder keeps aliases and the delta baseline only in memory. Raw bytes,
    names and addresses never enter rows; slots become connection-local aliases
    shared with the legacy position shape.

    ``positions`` preserves the legacy heuristic: runs of consecutive valid
    ``0x02`` records (four or more, or the exact whole message) from confirmed
    record boundaries.  If framing is unavailable at all, the old raw scanner
    is kept as a fallback.  A reset boundary inside one message discards fields
    and positions from the previous map/identity epoch.
    """

    def __init__(self):
        self._aliases = {}
        self._tracker = protocol.EntityTracker()
        self.version = 282
        self.diagnostics = Counter()
        self._map_mode = None
        self._map_area = None

    def alias(self, slot):
        key = int(slot) & 0x7F
        if key not in self._aliases:
            self._aliases[key] = len(self._aliases) + 1
        return self._aliases[key]

    def reconcile_world(self, generation_changed, local_dead):
        """Fence reconstructed geometry after direct feed transitions."""
        if generation_changed:
            self._tracker.clear_geometry()
        self._tracker.reconcile_local_death(local_dead)

    def _legacy_positions(self, direction, payload):
        positions = []
        for key, xyz in protocol.decode(direction, payload):
            if all(math.isfinite(v) for v in xyz):
                uid = None if key is None else self.alias(key)
                positions.append([uid, *xyz])
        return positions

    @staticmethod
    def _boundaries(records, tracker):
        """Indices of records that start a new map/identity epoch."""
        boundaries = set()
        identity = tracker._identity
        map_key = tracker._map_key
        for index, record in enumerate(records):
            if record.opcode == 0x01:
                value = protocol.decode_local_id(record.raw)
                if value is not None:
                    key = value.slot, value.version, value.area
                    if identity != key:
                        if identity is not None:
                            boundaries.add(index)
                        map_key = None
                    identity = key
            elif record.opcode == 0x12:
                value = protocol.decode_map_state(record.raw)
                if value is not None:
                    key = value.state, value.area
                    if map_key is not None and map_key != key:
                        boundaries.add(index)
                    map_key = key
        return boundaries

    def decode(self, direction, payload):
        """Return ``(positions, fields)`` for one binary game packet."""
        if direction not in ("in", "out"):
            raise ValueError("Unknown packet direction")
        payload = bytes(payload)
        if direction == "out":
            positions = self._legacy_positions(direction, payload)
            fields = {}
            if len(payload) == 60 and payload[0] == 0x81:
                state = protocol.decode_local_state(payload)
                # A zero block is a client placeholder, not a world position.
                if state is not None and _position_ok(state.pos):
                    fields["local"] = _local_fields(state)
                    fields["local_flags"] = protocol_ext.decode_local_flags(payload)
            return positions, fields

        if len(payload) > 65536:
            self.diagnostics["oversized"] += 1
            self._tracker.invalidate_baseline()
            return [], {}
        if self.version != 282:
            self.diagnostics["unsupported_version"] += 1
            self._tracker.invalidate_baseline()
            return [], {}
        try:
            records = protocol.split_records(payload, version=self.version)
        except ValueError:
            self.diagnostics["invalid_framing"] += 1
            self._tracker.invalidate_baseline()
            return [], {}
        if not records:
            self.diagnostics["legacy_fallback"] += 1
            # Unknown legacy framing: keep the old scanner for compatibility
            # with older captures, but never let it seed the structured path.
            self._tracker.invalidate_baseline()
            return self._legacy_positions(direction, payload), {}

        partial = records[-1].offset + len(records[-1].raw) < len(payload)
        if partial:
            self.diagnostics["partial_framing"] += 1
            if self._tracker.local_dead:
                self.diagnostics[f"partial_dead_after_op_{records[-1].opcode:02x}"] += 1
        # Identity need not be the first record (archive C has it at index 6).
        # Check every 0x01 before mutating the tracker or allocating aliases.
        local_slot = self._tracker.local_slot
        for index, record in enumerate(records):
            if record.opcode == 0x01:
                identity = protocol.decode_local_id(record.raw)
                if identity is not None and identity.version != self.version:
                    self.diagnostics["version_mismatch"] += 1
                    if partial:
                        self.diagnostics["mismatch_partial"] += 1
                    if index:
                        self.diagnostics["mismatch_embedded"] += 1
                        self.diagnostics[f"mismatch_after_op_{records[index-1].opcode:02x}"] += 1
                    if self._tracker.local_dead:
                        self.diagnostics["mismatch_after_death"] += 1
                    other_slot = local_slot is not None and local_slot != identity.slot
                    other_area = self._map_area is not None and self._map_area != identity.area
                    if other_slot:
                        self.diagnostics["mismatch_slot"] += 1
                    if other_area:
                        self.diagnostics["mismatch_area"] += 1
                    # A split that failed mid-message can mistake data for an
                    # embedded identity. Drop the whole ambiguous frame. A
                    # leading identity or a complete message stays authoritative.
                    if (partial and index and self._tracker.local_slot is not None
                            and other_slot and other_area):
                        self.diagnostics["ambiguous_frame_dropped"] += 1
                        self._tracker.clear_geometry()
                        return [], {}
                    self.version = identity.version
                    self._tracker.invalidate_baseline()
                    return [], {}
                if identity is not None and local_slot is None:
                    local_slot = identity.slot

        boundaries = self._boundaries(records, self._tracker)
        last_boundary = max(boundaries) if boundaries else 0
        positions = self._legacy_positions_from_records(
            records, last_boundary, len(payload))

        fields = {}
        identity_field = map_field = None
        entities, players, bullets, hits, deaths, effects = {}, {}, [], [], {}, []
        # A life ending and the slot's final state are independent. Retain
        # one event per victim in this frame, including after a recreation.
        kill_events = {}
        death_offsets = {}
        player_states = {}
        revived = set()
        local_revive_at = None

        def clear_row():
            nonlocal identity_field, map_field, local_revive_at
            identity_field = map_field = None
            local_revive_at = None
            entities.clear()
            players.clear()
            player_states.clear()
            deaths.clear()
            kill_events.clear()
            death_offsets.clear()
            bullets.clear()
            hits.clear()
            effects.clear()
            revived.clear()

        for index, record in enumerate(records):
            if index in boundaries:
                clear_row()
            was_local_dead = self._tracker.local_dead
            value = self._tracker.apply(record)
            opcode = record.opcode
            if opcode == 0x01 and value is not None:
                local_slot = value.slot
                identity_field = {
                    "local": self.alias(value.slot),
                    "version": value.version,
                    "area": value.area,
                }
            elif opcode == 0x12 and value is not None:
                map_field = {
                    "state": value.state,
                    "area": value.area,
                    "mode": value.mode,
                    "use_teams": value.use_teams,
                    "game_time": value.game_time,
                    "state_timer": value.state_timer,
                }
                self._map_mode = value.mode
                self._map_area = value.area
            elif opcode == 0x0A and value is not None:
                is_local = value.slot == local_slot
                previous = players.get(value.slot)
                was_dead = (value.slot in deaths
                            or (previous is not None and previous[2] <= 0))
                players[value.slot] = [
                    self.alias(value.slot), value.team, value.hp, value.max_hp,
                    value.weapon, value.weapon2, value.kills, value.hit_direction,
                ]
                ext = protocol_ext.decode_player_extended(
                    record.raw, game_mode=self._map_mode, area=self._map_area)
                player_states[value.slot] = {
                    "uid": self.alias(value.slot),
                    "ammo": ext["ammo_count"],
                    "capacity": ext["clip_size"],
                    "reload_timer": ext["reload_timer"],
                    "reloading": ext["reloading"],
                    "protected": ext["invulnerable"],
                    "ev_type": ext["vehicle_type"],
                    "active": ext["active"],
                    "crouching": ext["crouching"],
                    "free_fall": ext["free_fall"],
                    "parachute": ext["parachute"],
                    "jump_higher": ext["jump_higher"],
                    "weapon": ext["weapon"],
                    "kills": ext["kills"],
                    "fire_mode": ext["fire_mode"],
                    "weapon_slots": list(ext["weapon_slots"]),
                    "grenades": ext["grenade_count"],
                    "visible": ext["visible"],
                    "vel": ext["velocity"],
                    "healing": ext["healing"],
                }
                if value.hp > 0:
                    if was_dead:
                        # Death (0x07), a zero-HP status or a previous zero
                        # 0x0a in the same wire message was followed by a
                        # positive status: final state is alive, but the
                        # death->alive transit must remain visible to
                        # WorldFeed so a same-map respawn advances its epoch.
                        revived.add(value.slot)
                    if is_local and (was_dead or was_local_dead):
                        entities.pop(value.slot, None)
                        self._tracker._forget_entity(value.slot)
                        local_revive_at = record.offset
                    deaths.pop(value.slot, None)
                elif is_local:
                    entities.pop(value.slot, None)
            elif opcode == 0x02:
                if value is not None:
                    if value.slot in deaths:
                        # A death followed by a re-created entity in the same
                        # message is also a life transition.  The final state
                        # has an entity (no death), while revived preserves
                        # the transit for a later positive status.
                        revived.add(value.slot)
                        if value.slot == local_slot:
                            local_revive_at = record.offset
                    entities[value.slot] = value
                    deaths.pop(value.slot, None)
                elif len(record.raw) == 24:
                    slot = record.raw[1] & 0x7F
                    entities.pop(slot, None)
                    # Preserve local death evidence for a later positive status.
                    if slot != local_slot:
                        deaths.pop(slot, None)
            elif opcode in (0x38, 0x39, 0x0B, 0x0F) and isinstance(value, protocol.Delta):
                if value.slot in self._tracker.baseline:
                    state = self._tracker.entities.get(value.slot)
                    if state is not None:
                        entities[value.slot] = state
                        deaths.pop(value.slot, None)
            elif opcode in (0x03, 0x1B, 0x32) and value is not None:
                bullets.append(_bullet_fields(value))
            elif opcode == 0x06 and value is not None:
                hits.append([value.subtype, *value.point])
            elif opcode == 0x07 and value is not None:
                # The last record decides the final state. A further 0x02
                # cannot erase the event or revive a pre-death position.
                players.pop(value.victim, None)
                player_states.pop(value.victim, None)
                entities.pop(value.victim, None)
                deaths[value.victim] = [self.alias(value.victim), value.cause]
                death_offsets[self.alias(value.victim)] = record.offset
                kill_events[value.victim] = [
                    self.alias(value.victim),
                    None if value.source >= 0x80 else self.alias(value.source),
                    value.cause,
                ]
            elif opcode == 0x0E and value is not None:
                effects.append(value)

        if records[-1].offset + len(records[-1].raw) != len(payload):
            # The unparsed tail may have changed a delta baseline; skip
            # deltas until a fresh 0x09 snapshot confirms it again.
            self._tracker.invalidate_baseline()

        if identity_field is not None:
            fields["identity"] = identity_field
        if map_field is not None:
            fields["map"] = map_field
        if entities:
            fields["entities"] = [
                _entity_fields(self.alias(slot), state)
                for slot, state in entities.items()
            ]
        if players:
            fields["players"] = list(players.values())
        if player_states:
            fields["player_states"] = list(player_states.values())
        if bullets:
            fields["bullets"] = bullets
        if hits:
            fields["hits"] = hits
        if deaths:
            fields["deaths"] = list(deaths.values())
        local_alias = self._aliases.get(local_slot)
        if kill_events:
            fields["kill_events"] = list(kill_events.values())
            for slot, (victim, source, _) in kill_events.items():
                if slot not in deaths:
                    self.diagnostics["coalesced_kill_events"] += 1
                    if local_alias is not None and source == local_alias != victim:
                        self.diagnostics["coalesced_local_kills"] += 1
        if revived:
            fields["revived"] = [self.alias(slot) for slot in sorted(revived)]
            if local_slot in revived and local_slot not in deaths:
                # Only a reported recreation can clear event death. A lone
                # absolute in a later row leaves the positive status to
                # fence its local geometry and complete the feed transition.
                self._tracker.confirm_local_recreation()
        if effects:
            fields["effects"] = [
                [value.code,
                 None if value.source >= 0x80 else self.alias(value.source),
                 *value.point]
                for value in effects
            ]
        return [row for at, row in positions
                if at >= death_offsets.get(row[0], -1)
                and (local_revive_at is None or at >= local_revive_at
                     or row[0] != local_alias)], fields

    def _legacy_positions_from_records(self, records, first, total_length):
        positions = []
        run, start, last_slot, run_end = [], None, -1, 0

        def flush():
            nonlocal run, start, last_slot, run_end
            if run and (len(run) >= protocol._MIN_RUN
                        or (start == 0 and run_end == total_length)):
                for at, key, point_value in run:
                    positions.append((at, [self.alias(key), *point_value]))
            run, start, last_slot, run_end = [], None, -1, 0

        for record in records[first:]:
            state = None
            if record.opcode == 0x02:
                state = protocol.decode_entity_state(record.raw)
            if state is not None and record.raw[1] > last_slot:
                if not run:
                    start = record.offset
                run.append((record.offset, record.raw[1], state.pos))
                last_slot = record.raw[1]
                run_end = record.offset + len(record.raw)
            else:
                flush()
                if state is not None:
                    start = record.offset
                    run.append((record.offset, record.raw[1], state.pos))
                    last_slot = record.raw[1]
                    run_end = record.offset + len(record.raw)
            if record.opcode != 0x02 and run:
                flush()
        flush()
        return positions


def game_socket(url):
    try:
        u = urlsplit(url)
        return bool(
            u.scheme == "wss" and u.hostname and u.hostname.endswith(".warbrokers.io")
            and u.path == "/game.php" and parse_qs(u.query).get("version") == ["104"]
            and not u.username and not u.password
        )
    except ValueError:
        return False


def private(path, rows):
    """Atomically publish a private JSONL file without overwriting it."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            for row in rows:
                fp.write(json.dumps(
                    row, separators=(",", ":"), allow_nan=False) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.link(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    os.unlink(temporary)


def elapsed():
    return time.perf_counter()*1000


_STRUCTURED_FIELDS = ("local", "entities", "players", "map", "identity",
                      "bullets", "hits", "deaths", "kill_events", "revived", "effects")


class Capture:
    def __init__(self, path, *, clock=elapsed):
        self.path = Path(path)
        self.clock = clock
        self.start = clock()
        self.rows = []
        self.connections = self.skipped = self.errors = 0
        self.sync = None

    def attach(self, page):
        page.on("websocket", self.socket)

    def socket(self, ws):
        if not game_socket(ws.url):
            return
        self.connections += 1
        connection = self.connections
        decoder = Decoder()

        def packet(direction, payload):
            when = self.clock()
            if len(self.rows) >= 50000:
                self.skipped += 1
                return
            base = dict(t=when, connection=connection, direction=direction,
                        size=len(payload))
            record = dict(base)
            # Text, handshake, chat, session keys and unknown binary records
            # never reach a log, including during parse errors.
            if isinstance(payload, bytes) and len(payload) <= 65536:
                try:
                    positions, fields = decoder.decode(direction, payload)
                    if positions:
                        record["positions"] = positions
                    record.update(fields)
                except (ValueError, TypeError, IndexError, OverflowError):
                    self.errors += 1
                    record = dict(base)
            try:
                json.dumps(record, allow_nan=False)
            except (ValueError, TypeError, OverflowError):
                # Never let a malformed decoded field poison world.jsonl or
                # block a later atomic publish.
                self.errors += 1
                record = dict(base)
            self.rows.append(record)

        ws.on("framereceived", lambda msg: packet("in", msg))
        ws.on("framesent", lambda msg: packet("out", msg))

    def synchronize(self, page):
        # The extension writes the monotonic origin of the time strip. Measure
        # the clock offset with a small, bounded round trip instead of Date.now.
        for _ in range(3):
            start = self.clock()
            data = page.evaluate("""() => {
              const attr = document.querySelector('#wb-vision')?.dataset.videoOrigin;
              return attr ? [performance.now(), Number(attr)] : null;
            }""")
            stop = self.clock()
            if (not isinstance(data, (list, tuple)) or len(data) != 2
                    or not all(type(v) in (float, int) and math.isfinite(v) for v in data)):
                return
            now, origin = data
            if 0 <= now-origin <= 610000 and 0 <= stop-start <= 100:
                offset = (start+stop)/2 - (now-origin)
                trial = (stop-start, offset)
                if self.sync is None or trial[0] < self.sync[0]:
                    self.sync = trial

    def save(self):
        origin = self.sync[1] if self.sync else self.start
        header = dict(schema=1, protocol=104, clock="video_ms" if self.sync else "relative_ms",
                      sync_half_rtt_ms=round(self.sync[0]/2, 3) if self.sync else None,
                      connections=self.connections, packets=len(self.rows),
                      decoded=sum("positions" in r for r in self.rows),
                      structured=sum(any(k in r for k in _STRUCTURED_FIELDS)
                                     for r in self.rows),
                      dropped=self.skipped, errors=self.errors)
        rows = [header]
        for r in self.rows:
            rest = {k: v for k, v in r.items() if k != "t"}
            rows.append(dict(ms=round(r["t"]-origin, 3), **rest))
        private(self.path, rows)
        return header


def synchronized(folder, report):
    """Attach the latest preceding state, never infer a team from an ID."""
    with (folder/"world.jsonl").open(encoding="utf-8") as fp:
        try:
            meta = json.loads(next(fp))
            rows = [json.loads(line) for line in fp]
        except (StopIteration, ValueError, UnicodeError):
            return 0
    if (not isinstance(meta, dict) or meta.get("clock") != "video_ms"
            or meta.get("dropped") or meta.get("errors")):
        return 0
    if "packets" in meta and (
            type(meta["packets"]) is not int or meta["packets"] != len(rows)):
        return 0
    packets = iter(rows)
    packet = next(packets, None)
    last, samples = {}, []
    if len(report.get("reviews", [])) != 1 or not report["reviews"][0]["valid_log"]:
        return 0
    review = report["reviews"][0]
    pans = review.get("pans", [])
    traces = {}
    with (folder/"service.log").open() as source:
        for line in source:
            if line.startswith("HUD "):
                row = json.loads(line[4:])
                traces[row["ms"]] = {k: row[k] for k in ("hp", "yaw", "arc", "count", "weapon")}
    connection = None
    for ms, age, sight, decision in review["observations"]:
        while packet and packet["ms"] <= ms:
            if packet["connection"] != connection:
                last.clear()
                connection = packet["connection"]
            if packet.get("respawn"):
                last.clear()
            for key, x, y, z in packet.get("positions", ()):
                last[key] = (packet["ms"], x, y, z)
            packet = next(packets, None)
        state = [[k, round(ms-t, 3), x, y, z] for k, (t, x, y, z) in last.items() if ms-t <= 250]
        samples.append(dict(ms=ms, age_ms=age, sight=sight, decision=decision, connection=connection,
                            state=state, hud=traces.get(ms), pans=[p for p in pans if p[0] == ms]))
    private(folder/"timeline.jsonl", samples)
    return len(samples)
