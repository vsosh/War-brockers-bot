"""Offline v104 capture reader. Raw bytes may contain secrets. Never log them."""

from __future__ import annotations

import argparse
import base64
from bisect import bisect_left, bisect_right
import binascii
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import statistics
import struct
from typing import Literal

Direction = Literal["in", "out"]
Packet = tuple[int | None, Direction, bytes]
XYZ = tuple[float, float, float]
Observation = tuple[int | None, XYZ]
_XYZ = struct.Struct("<3f")
_SIZE = 24
_MARKER = b"\x02"
_MIN_RUN = 4
_RADIUS = 0.25
_LOCAL_WINDOW_MS = 250
ANGLE_SCALE = float.fromhex("0x1.6802dp-8")  # 180 / 32767
SHORT_POS_SCALE = float.fromhex("0x1.020408p-7")  # 1 / 127
SHORT_ROT_SCALE = float.fromhex("0x1.42850ap-5")  # 5 / 127
WIDE_POS_SCALE = float.fromhex("0x1.40028p-12")  # 10 / 32767
# Record sizes for the negotiated wire version 282. Variable-length forms
# are handled in _record_size; these constants are ordinary record lengths.
_RECORD_SIZES_282 = {
    0x01: 4, 0x02: 24, 0x03: 10, 0x04: 20, 0x05: 70, 0x06: 8, 0x07: 12,
    0x08: 12, 0x09: 9, 0x0A: 45, 0x0B: 10, 0x0C: 35, 0x0D: 4, 0x0E: 9,
    0x0F: 18, 0x11: 2, 0x12: 42, 0x13: 2, 0x14: 32, 0x16: 1,
    0x17: 21, 0x18: 7, 0x1A: 2, 0x1B: 22, 0x1C: 25, 0x1D: 200, 0x1E: 22,
    0x1F: 28, 0x20: 3, 0x21: 12, 0x22: 665, 0x23: 25, 0x24: 24, 0x25: 50,
    0x26: 1, 0x27: 1, 0x28: 47, 0x29: 47, 0x2A: 1, 0x2B: 182, 0x2C: 2,
    0x2D: 8, 0x2F: 5, 0x30: 2, 0x31: 17, 0x32: 16, 0x33: 25, 0x35: 4,
    0x37: 5, 0x38: 5, 0x39: 7, 0x3A: 13, 0x3B: 5, 0x3C: 3, 0x3D: 22,
    0x3E: 2, 0x3F: 26, 0x40: 14, 0x41: 14, 0x42: 22, 0x43: 2, 0x44: 3,
    0x46: 7, 0x47: 26, 0x48: 263, 0x49: 24, 0x4A: 18, 0x4B: 2, 0x4C: 80,
    0x4D: 17, 0x4E: 1, 0x4F: 2, 0x50: 18, 0x51: 8,
}


def _position(raw: bytes, offset: int) -> XYZ | None:
    p = _XYZ.unpack_from(raw, offset)
    # Reject placeholders, non-finite numbers, denormals and implausible magnitudes.
    # This is a conservative filter for these captures, not a map boundary.
    if any(p) and all(v == 0 or 1e-5 <= abs(v) <= 1e4 for v in p):
        return p
    return None


def decode(direction: Direction, raw_bytes: bytes) -> tuple[Observation, ...]:
    """Absolute observations only. None identifies the outgoing local position."""
    if direction == "out":
        if len(raw_bytes) == 60 and raw_bytes[0] == 0x81:
            point = _position(raw_bytes, 28)
            if point is not None:
                return ((None, point),)
        return ()
    if direction != "in":
        raise ValueError("Unknown packet direction")

    # There is no verified grammar for the outer message. An isolated 0x02
    # inside another record is common, including in non-coordinate payloads.
    result = []
    offset = 0
    while (start := raw_bytes.find(_MARKER, offset)) >= 0:
        end = start
        run = []
        last_id = -1
        while end + _SIZE <= len(raw_bytes) and raw_bytes[end] == 2:
            slot = raw_bytes[end + 1]
            point = _position(raw_bytes, end + 2)
            if slot <= last_id or point is None:
                break
            run.append((slot, point))
            last_id = slot
            end += _SIZE
        if len(run) >= _MIN_RUN or (start == 0 and end == len(raw_bytes)):
            result.extend(run)
            offset = end
        else:
            offset = start + 1
    return tuple(result)


def _finite(*values):
    return all(math.isfinite(float(value)) for value in values)


def _xyz(values):
    return tuple(float(value) for value in values)


def wrap_angle(angle):
    return (angle + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class EntityState:
    slot: int
    pos: XYZ
    pitch: float
    roll: float
    yaw: float
    turret_yaw: float
    gun_pitch: float


@dataclass(frozen=True)
class LocalState:
    button: int
    mx: int
    my: int
    sx: int
    sy: int
    ax: int
    ay: int
    sw: float
    pitch: float
    yaw: float
    roll: float
    zoom: int
    run_time_us: int
    flags: int
    pos: XYZ
    vertical_speed: float
    simulation_source: int
    mouse_msg_time: float
    speed_gain: float
    dpos_len: float
    flags2: int
    heading: float
    send_count: int
    correction: float


@dataclass(frozen=True)
class LocalIdentity:
    slot: int
    version: int
    area: int


@dataclass(frozen=True)
class MapState:
    state: int
    area: int
    mode: int
    use_teams: bool
    game_time: float
    state_timer: float


@dataclass(frozen=True)
class PlayerState:
    slot: int
    team: int
    hp: float
    max_hp: float
    hit_direction: float
    kills: int
    weapon: int
    weapon2: int
    modifiers: int
    protected: bool = False
    ev_type: int = 3
    crouching: bool = False


@dataclass(frozen=True)
class Effect:
    code: int
    source: int
    point: XYZ


@dataclass(frozen=True)
class HitEffect:
    subtype: int
    point: XYZ


@dataclass(frozen=True)
class Death:
    victim: int
    source: int
    cause: int


@dataclass(frozen=True)
class SnapshotMarker:
    time_us: int


@dataclass(frozen=True)
class Bullet:
    opcode: int
    pos: XYZ
    rotation: tuple[float, float, float]
    speed: float
    type: int | None = None
    instance: int | None = None


@dataclass(frozen=True)
class Delta:
    slot: int
    dx: float
    dy: float
    dz: float
    pitch: float | None = None
    roll: float | None = None
    yaw: float | None = None
    turret_yaw: float | None = None
    gun_pitch: float | None = None


@dataclass(frozen=True)
class Record:
    opcode: int
    offset: int
    raw: bytes


def decode_entity_state(raw: bytes, offset: int = 0):
    """Decode a 24-byte 0x02 entity record: XYZ and five signed angles."""
    if offset < 0 or offset + _SIZE > len(raw) or raw[offset] != _MARKER[0]:
        return None
    pos = _position(raw, offset + 2)
    if pos is None:
        return None
    pitch, roll, yaw, turret, gun = struct.unpack_from("<5h", raw, offset + 14)
    return EntityState(
        raw[offset + 1] & 0x7F,
        pos,
        pitch * ANGLE_SCALE,
        roll * ANGLE_SCALE,
        yaw * ANGLE_SCALE,
        turret * ANGLE_SCALE,
        gun * ANGLE_SCALE,
    )


def decode_local_state(raw: bytes):
    """Decode the 60-byte 0x81 outgoing local input/simulation record."""
    if len(raw) != 60 or raw[0] != 0x81:
        return None
    try:
        mx, my, sx, sy = struct.unpack_from("<4h", raw, 2)
        ax, ay = struct.unpack_from("<2h", raw, 10)
        sw = struct.unpack_from("<e", raw, 14)[0]
        pitch, yaw, roll = (q * ANGLE_SCALE for q in struct.unpack_from("<3h", raw, 16))
        pos = _XYZ.unpack_from(raw, 28)
        vertical_speed = struct.unpack_from("<h", raw, 40)[0] / 128.0
        mouse_msg_time = struct.unpack_from("<e", raw, 44)[0]
        speed_gain, dpos_len = struct.unpack_from("<2f", raw, 46)
        heading = (struct.unpack_from("<H", raw, 55)[0] * 360.0 / 65535.0) % 360.0
        correction = struct.unpack_from("<h", raw, 58)[0] * ANGLE_SCALE
    except (struct.error, OverflowError):
        return None
    if not _finite(*pos, sw, pitch, yaw, roll, vertical_speed, mouse_msg_time,
                   speed_gain, dpos_len, heading, correction):
        return None
    return LocalState(
        button=raw[1],
        mx=mx,
        my=my,
        sx=sx,
        sy=sy,
        ax=ax,
        ay=ay,
        sw=sw,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
        zoom=raw[22],
        run_time_us=struct.unpack_from("<I", raw, 23)[0],
        flags=raw[27],
        pos=_xyz(pos),
        vertical_speed=vertical_speed,
        simulation_source=raw[42],
        mouse_msg_time=mouse_msg_time,
        speed_gain=speed_gain,
        dpos_len=dpos_len,
        flags2=raw[54],
        heading=heading,
        send_count=raw[57],
        correction=correction,
    )


def decode_local_id(raw: bytes):
    if len(raw) != 4 or raw[0] != 0x01:
        return None
    version = raw[2] + 256 if raw[2] < 128 else raw[2]
    return LocalIdentity(raw[1] & 0x7F, version, raw[3])


def decode_map_state(raw: bytes):
    if len(raw) != 42 or raw[0] != 0x12:
        return None
    game_time, state_timer = struct.unpack_from("<2f", raw, 4)
    if not _finite(game_time, state_timer):
        return None
    return MapState(
        state=raw[1] & 63,
        area=raw[2],
        mode=raw[3] & 127,
        use_teams=bool(raw[3] >> 7),
        game_time=game_time,
        state_timer=state_timer,
    )


def decode_player_state(raw: bytes):
    if len(raw) != 45 or raw[0] != 0x0A:
        return None
    hp, max_hp = struct.unpack_from("<2e", raw, 3)
    if not _finite(hp, max_hp) or hp < 0 or max_hp < 0:
        return None
    team = 1 if raw[1] & 0x40 else 2 if raw[1] & 0x80 else 0
    return PlayerState(
        slot=raw[1] & 63,
        team=team,
        hp=hp,
        max_hp=max_hp,
        hit_direction=raw[9] * 360.0 / 255.0,
        kills=raw[16],
        weapon=raw[26],
        weapon2=raw[35] & 63,
        modifiers=raw[35] & 0xC0,
        protected=bool(raw[7] & 0x08),
        ev_type=raw[2] & 7,
        crouching=bool(raw[34] & 0x80),
    )


def decode_effect(raw: bytes):
    if len(raw) != 9 or raw[0] != 0x0E:
        return None
    point_value = struct.unpack_from("<3e", raw, 3)
    if not _finite(*point_value):
        return None
    return Effect(raw[1], raw[2], _xyz(point_value))


def decode_hit_effect(raw: bytes):
    if len(raw) != 8 or raw[0] != 0x06:
        return None
    point_value = struct.unpack_from("<3e", raw, 2)
    if not _finite(*point_value):
        return None
    return HitEffect(raw[1], _xyz(point_value))


def decode_death(raw: bytes):
    if len(raw) != 12 or raw[0] != 0x07:
        return None
    return Death(raw[1] & 0x7F, raw[2], raw[3])


def decode_snapshot_marker(raw: bytes):
    if len(raw) != 9 or raw[0] != 0x09:
        return None
    return SnapshotMarker(struct.unpack_from("<I", raw, 1)[0])


def decode_bullet(raw: bytes):
    if not raw:
        return None
    opcode = raw[0]
    try:
        if opcode == 0x03:
            if len(raw) != 10:
                return None
            x = struct.unpack_from("<h", raw, 2)[0] / 10.0
            y = struct.unpack_from("<e", raw, 4)[0]
            z = struct.unpack_from("<h", raw, 6)[0] / 10.0
            if not _finite(x, y, z):
                return None
            return Bullet(
                opcode=opcode,
                pos=(x, y, z),
                rotation=(raw[8] * 360.0 / 255.0, raw[9] * 360.0 / 255.0, 0.0),
                speed=0.0,
                type=raw[1],
                instance=0,
            )
        if opcode == 0x1B:
            if len(raw) != 22:
                return None
            pos = _xyz(struct.unpack_from("<3f", raw, 2))
            rotation = struct.unpack_from("<3e", raw, 14)
            if not _finite(*pos, *rotation):
                return None
            return Bullet(
                opcode=opcode,
                pos=pos,
                rotation=tuple(rotation),
                speed=0.0,
                type=raw[1],
                instance=struct.unpack_from("<H", raw, 20)[0],
            )
        if opcode == 0x32:
            if len(raw) != 16:
                return None
            pos = _xyz(struct.unpack_from("<3f", raw, 1))
            x = raw[13] * 360.0 / 255.0
            y = raw[14] * 360.0 / 255.0
            speed = raw[15] * 1000.0 / 255.0
            if not _finite(*pos, x, y, speed):
                return None
            return Bullet(opcode, pos, (x, y, 0.0), speed, type=2, instance=0)
    except (struct.error, OverflowError, ValueError):
        return None
    return None


def decode_delta(raw: bytes):
    """Decode snapshot-relative 0x38/0x39/0x0b/0x0f movement records."""
    if not raw:
        return None
    opcode = raw[0]
    try:
        if opcode == 0x38:
            if len(raw) != 5:
                return None
            slot = raw[1] & 0x7F
            dx, dy, dz = (v * SHORT_POS_SCALE for v in struct.unpack_from("<3b", raw, 2))
            return Delta(slot, dx, dy, dz)
        if opcode == 0x39:
            if len(raw) != 7:
                return None
            slot = raw[1] & 0x7F
            dx, dy, dz = (v * SHORT_POS_SCALE for v in struct.unpack_from("<3b", raw, 2))
            yaw, gun = struct.unpack_from("<2b", raw, 5)
            return Delta(slot, dx, dy, dz, yaw=yaw * SHORT_ROT_SCALE,
                         gun_pitch=gun * SHORT_ROT_SCALE)
        if opcode == 0x0B:
            if len(raw) != 10:
                return None
            slot = raw[1] & 0x7F
            dx, dy, dz = (v * SHORT_POS_SCALE for v in struct.unpack_from("<3b", raw, 2))
            pitch, roll, yaw, turret, gun = (
                v * SHORT_ROT_SCALE for v in struct.unpack_from("<5b", raw, 5)
            )
            return Delta(slot, dx, dy, dz, pitch, roll, yaw, turret, gun)
        if opcode == 0x0F:
            if len(raw) != 18:
                return None
            slot = raw[1] & 0x7F
            dx, dy, dz = (v * WIDE_POS_SCALE for v in struct.unpack_from("<3h", raw, 2))
            pitch, roll, yaw, turret, gun = (
                v * ANGLE_SCALE for v in struct.unpack_from("<5h", raw, 8)
            )
            return Delta(slot, dx, dy, dz, pitch, roll, yaw, turret, gun)
    except struct.error:
        return None
    return None


def apply_delta(state: EntityState, delta: Delta) -> EntityState:
    if state.slot != delta.slot:
        raise ValueError("Delta belongs to another slot")
    x, y, z = state.pos
    changes = {"pos": (x + delta.dx, y + delta.dy, z + delta.dz)}
    for field in ("pitch", "roll", "yaw", "turret_yaw", "gun_pitch"):
        value = getattr(delta, field)
        if value is not None:
            changes[field] = wrap_angle(getattr(state, field) + value)
    return replace(state, **changes)


def _record_size(raw: bytes, offset: int, version: int):
    if version != 282:
        raise ValueError("Only negotiated record version 282 is decoded")
    opcode = raw[offset]
    if opcode in (0x15, 0x19):
        if offset + 3 > len(raw):
            return None
        size = struct.unpack_from("<h", raw, offset + 1)[0]
        return size + (3 if opcode == 0x15 else 0)
    if opcode == 0x10:
        if offset + 3 > len(raw):
            return None
        end = raw.find(b"\0", offset + 3)
        return end - offset + 1 if end >= 0 else None
    if opcode == 0x2E:
        return 2 + raw[offset + 1] if offset + 2 <= len(raw) else None
    if opcode == 0x34:
        return 2 + raw[offset + 1] * 4 if offset + 2 <= len(raw) else None
    if opcode == 0x45:
        if offset + 3 > len(raw):
            return None
        end = raw.find(b"\0", offset + 2, offset + 34)
        return end - offset + 1 if end >= 0 else 34
    if opcode == 0x46 and offset + 2 <= len(raw) and raw[offset + 1] == 255:
        return 4
    if opcode == 0x36 and offset + 2 <= len(raw):
        return 22 if raw[offset + 1] == 0 else 45
    return _RECORD_SIZES_282.get(opcode)


def split_records(raw: bytes, version: int = 282) -> tuple[Record, ...]:
    """Split a framed incoming message; stop before an unknown/truncated record."""
    raw = bytes(raw)
    records = []
    offset = 0
    while offset < len(raw):
        size = _record_size(raw, offset, version)
        if not size or size < 1 or offset + size > len(raw):
            break
        records.append(Record(raw[offset], offset, raw[offset:offset + size]))
        offset += size
    return tuple(records)


def decode_record(raw: bytes):
    """Decode one confirmed record type, or return None for unknown data."""
    if not raw:
        return None
    opcode = raw[0]
    decoders = {
        0x01: decode_local_id,
        0x02: decode_entity_state,
        0x06: decode_hit_effect,
        0x07: decode_death,
        0x09: decode_snapshot_marker,
        0x0A: decode_player_state,
        0x0E: decode_effect,
        0x12: decode_map_state,
    }
    if opcode in (0x03, 0x1B, 0x32):
        return decode_bullet(raw)
    if opcode in (0x38, 0x39, 0x0B, 0x0F):
        return decode_delta(raw)
    decoder = decoders.get(opcode)
    return decoder(raw) if decoder else None


class EntityTracker:
    """Offline entity reconstruction from framed messages.

    Absolute 0x02 records update the current entities. A 0x09 snapshot copies
    them into the delta baseline. Deltas always start from that baseline and
    are skipped when no baseline exists; two deltas in one snapshot are not
    accumulated. Identity and map changes reset the state. Local death and
    recovery discard geometry that belongs to the previous life.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.entities = {}
        self.baseline = {}
        self.map_state = None
        self.snapshot_marker = None
        self._map_key = None
        self._identity = None
        self._local_death = None

    @property
    def local_slot(self):
        return None if self._identity is None else self._identity[0]

    @property
    def local_dead(self):
        return self._local_death is not None

    def _forget_entity(self, slot):
        self.entities.pop(slot, None)
        self.baseline.pop(slot, None)

    def invalidate_baseline(self):
        """Forget the delta baseline after a missed or unparsed packet."""
        self.baseline = {}
        self.snapshot_marker = None

    def clear_geometry(self):
        self.entities.clear()
        self.invalidate_baseline()

    def reconcile_local_death(self, dead):
        if dead != self.local_dead:
            self._forget_entity(self.local_slot)
            self._local_death = "status" if dead else None

    def confirm_local_recreation(self):
        """Accept a local recreation when the decoder reports its revival."""
        if self._local_death == "event":
            self._local_death = None

    def apply(self, record):
        raw = record.raw if isinstance(record, Record) else bytes(record)
        if not raw:
            return None
        opcode = raw[0]
        if opcode == 0x01:
            identity = decode_local_id(raw)
            if identity is not None:
                key = identity.slot, identity.version, identity.area
                if self._identity != key:
                    self.clear_geometry()
                    self.map_state = None
                    self._map_key = None
                    self._identity = key
                    self._local_death = None
            return identity
        if opcode == 0x12:
            state = decode_map_state(raw)
            if state is None:
                return None
            key = state.state, state.area
            if self._map_key is not None and self._map_key != key:
                self.clear_geometry()
                self._local_death = None
            self._map_key = key
            self.map_state = state
            return state
        if opcode == 0x09:
            marker = decode_snapshot_marker(raw)
            if marker is not None:
                self.baseline = dict(self.entities)
                self.snapshot_marker = marker
            return marker
        if opcode == 0x02:
            state = decode_entity_state(raw)
            if state is not None:
                self.entities[state.slot] = state
                return state
            if len(raw) == _SIZE:
                self._forget_entity(raw[1] & 0x7F)
            return None
        if opcode == 0x0A:
            player = decode_player_state(raw)
            if player is not None and player.slot == self.local_slot:
                if player.hp == 0 or self.local_dead:
                    # A snapshot taken while dead may still have copied a
                    # local entity, so fence both geometry stores on recovery.
                    self._forget_entity(player.slot)
                self._local_death = "status" if player.hp == 0 else None
            return player
        if opcode == 0x07:
            death = decode_death(raw)
            if death is not None:
                self._forget_entity(death.victim)
                if death.victim == self.local_slot:
                    self._local_death = "event"
            return death
        if opcode in (0x38, 0x39, 0x0B, 0x0F):
            delta = decode_delta(raw)
            if delta is None:
                return None
            base = self.baseline.get(delta.slot)
            if base is not None:
                self.entities[delta.slot] = apply_delta(base, delta)
            return delta
        return decode_record(raw)

    def feed_message(self, raw: bytes, version: int = 282):
        return tuple(self.apply(record) for record in split_records(raw, version))


def _records(stream: dict) -> Iterator[Packet]:
    for direction, key in (("in", "recv"), ("out", "sent")):
        entries = stream.get(key, [])
        if not isinstance(entries, list):
            raise ValueError("Expected a list of captured messages")
        for item in entries:
            if (
                not isinstance(item, dict)
                or item.get("k") != "b"
                or item.get("tampered")
            ):
                continue
            encoded, size = item.get("v"), item.get("n")
            if not isinstance(encoded, str) or type(size) is not int or size <= 0:
                continue
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError):
                continue
            if len(raw) != size:
                continue
            t = item.get("t")
            yield (t if type(t) is int and t >= 0 else None, direction, raw)


def iter_packets(path: str | Path) -> Iterator[Packet]:
    """Yield relative milliseconds or None, direction and private binary payload.

    Only fully dated streams can be merged by time. Otherwise preserve capture
    order per direction, incoming first, without synthesising a shared clock.
    """
    try:
        archive = json.loads(Path(path).read_bytes())
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError("Invalid capture JSON") from None
    if not isinstance(archive, dict):
        raise ValueError("Expected a capture object")
    if "recv" in archive or "sent" in archive:
        packets = list(_records(archive))
    else:
        log = archive.get("log")
        streams = log.get("ws") if isinstance(log, dict) else None
        if not isinstance(streams, list):
            raise ValueError("Unknown capture layout")
        found = []
        for stream in streams:
            if not isinstance(stream, dict):
                continue
            candidate = list(_records(stream))
            if any(decode(d, raw) for _, d, raw in candidate):
                found.append(candidate)
        if len(found) != 1:
            raise ValueError("Expected exactly one game stream in the capture")
        packets = found[0]
    if all(t is not None for t, _, _ in packets):
        packets.sort(key=lambda p: p[0])
    yield from packets


def _local_votes(frames, times, outgoing):
    # Repeated packets at the same local position count once per incoming
    # snapshot. Cross-stream timing is unavailable for the flat captures.
    timed = None not in times and all(t is not None for t, _ in outgoing)
    if timed:
        # A missing timestamp on an unrelated packet prevents global sorting.
        outgoing = sorted(outgoing, key=lambda pair: pair[0])
        outgoing_times = [t for t, _ in outgoing]
    unique = {p for _, p in outgoing}
    votes = Counter()
    for t, (_, positions) in zip(times, frames):
        if timed:
            left = bisect_left(outgoing_times, t - _LOCAL_WINDOW_MS)
            right = bisect_right(outgoing_times, t + _LOCAL_WINDOW_MS)
            unique = {p for _, p in outgoing[left:right]}
        candidates = [
            slot
            for slot, p in positions.items()
            if any(math.dist(p, q) <= _RADIUS for q in unique)
        ]
        if len(candidates) == 1:
            votes[candidates[0]] += 1
    ranking = votes.most_common(2)
    best = None
    if ranking and ranking[0][1] >= 3 and 2 * ranking[0][1] > len(frames):
        best = ranking[0][0]
    return best, [count for _, count in ranking]


def _timing(times):
    if len(times) < 2 or None in times:
        return None
    span = times[-1] - times[0]
    if span <= 0 or any(b < a for a, b in zip(times, times[1:])):
        return None
    return {
        "span_ms": span,
        "rate_hz": round(1000 * (len(times) - 1) / span, 3),
        "median_interval_ms": statistics.median(
            b - a for a, b in zip(times, times[1:])
        ),
    }


def _candidate_runs(raw, known):
    """Diagnostic only. Require three adjacent short records with distinct IDs."""
    i = 0
    while i + 5 <= len(raw):
        start = i
        run = {}
        while i + 5 <= len(raw) and raw[i] in (0x38, 0x39):
            size = 5 if raw[i] == 0x38 else 7
            slot = raw[i + 1]
            if i + size > len(raw) or slot not in known or slot in run:
                break
            run[slot] = struct.unpack_from("<3b", raw, i + 2)
            i += size
        if len(run) >= 3:
            yield from run.items()
        if start == i:
            i += 1


def _delta_evidence(frames, inbound):
    """Compare sums of putative offsets with movement between absolute fixes."""
    predicted = []
    observed = []
    for (ia, a), (ib, b) in zip(frames, frames[1:]):
        common = a.keys() & b.keys()
        sums = defaultdict(lambda: [0, 0, 0])
        for _, raw in inbound[ia + 1 : ib]:
            for slot, delta in _candidate_runs(raw, common):
                for axis, value in enumerate(delta):
                    sums[slot][axis] += value
        for slot, total in sums.items():
            if 0.03 < math.dist(a[slot], b[slot]) < 20:
                predicted.append(total)
                observed.append([v - u for u, v in zip(a[slot], b[slot])])

    correlation = []
    scale = []
    for x, y in zip(zip(*predicted), zip(*observed)):
        try:
            coefficient = statistics.correlation(x, y)
        except statistics.StatisticsError:
            coefficient = None
        correlation.append(round(coefficient, 3) if coefficient is not None else None)
        denom = sum(v * v for v in x)
        scale.append(
            round(sum(u * v for u, v in zip(x, y)) / denom, 5) if denom else None
        )
    return {
        "samples": len(predicted),
        "correlation_xyz": correlation,
        "fitted_scale_xyz": scale,
    }


def summarize(path: str | Path) -> dict:
    """Aggregate capture statistics. The in-memory result includes local_id."""
    packets = list(iter_packets(path))
    inbound = [(t, raw) for t, d, raw in packets if d == "in"]
    outbound = [(t, raw) for t, d, raw in packets if d == "out"]
    frames = []
    for i, (_, raw) in enumerate(inbound):
        positions = dict(decode("in", raw))
        if positions:
            frames.append((i, positions))
    local = [(t, p) for t, raw in outbound for _, p in decode("out", raw)]
    times = [inbound[i][0] for i, _ in frames]
    slot, votes = _local_votes(frames, times, local)
    overlaps = [
        len(a.keys() & b.keys()) / len(a.keys() | b.keys())
        for (_, a), (_, b) in zip(frames, frames[1:])
    ]
    first = inbound[0][1] if inbound else b""
    header_check = None
    if slot is not None and len(first) == 4 and first[0] == 1:
        header_check = slot == first[1]
    framed = []
    complete_messages = 0
    for _, raw in inbound:
        parts = split_records(raw)
        framed.extend(parts)
        if parts and parts[-1].offset + len(parts[-1].raw) == len(raw):
            complete_messages += 1
    type_counts = Counter(record.opcode for record in framed)
    local_states = sum(
        1 for _, raw in outbound
        if len(raw) == 60 and raw[0] == 0x81 and decode_local_state(raw) is not None
    )
    return {
        "incoming_packets": len(inbound),
        "outgoing_packets": len(outbound),
        "timestamped_packets": sum(t is not None for t, _, _ in packets),
        "incoming_timing": _timing([t for t, _ in inbound]),
        "coordinate_packets": len(frames),
        "coordinate_timing": _timing(times),
        "coordinate_records": sum(len(frame) for _, frame in frames),
        "distinct_slots": len({k for _, frame in frames for k in frame}),
        "adjacent_slot_jaccard": round(statistics.mean(overlaps), 4)
        if overlaps
        else None,
        "outgoing_state_packets": sum(
            len(r) == 60 and r[0] == 0x81 for _, r in outbound
        ),
        "outgoing_positions": len(local),
        "outgoing_timing": _timing([t for t, _ in local]),
        "local_id": slot,
        "local_id_estimated": slot is not None,
        "top_vote_counts": votes,
        "first_header_agrees": header_check,
        "delta_candidates": _delta_evidence(frames, inbound),
        "v282_complete_messages": complete_messages,
        "v282_records": {
            f"0x{opcode:02x}": count for opcode, count in sorted(type_counts.items())
        },
        "v282_delta_records": {
            f"0x{opcode:02x}": type_counts[opcode]
            for opcode in (0x38, 0x39, 0x0B, 0x0F)
        },
        "outgoing_local_states": local_states,
    }


def estimate_local_id(path: str | Path) -> int | None:
    """Return a capture-local slot on repeated unambiguous proximity evidence."""
    return summarize(path)["local_id"]


def main():
    parser = argparse.ArgumentParser(description="Aggregate offline capture statistics")
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    reports = []
    for path in args.paths:
        try:
            report = summarize(path)
        except (OSError, ValueError):
            parser.error(
                f"Cannot read a unique game stream from input #{len(reports) + 1}"
            )
        del report["local_id"]
        reports.append(report)
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
