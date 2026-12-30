"""Public server browser discovery, filtering and server-join resolution."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


STORE_BASES = (
    "https://store1.warbrokers.io/316",
    "https://store2.warbrokers.io/316",
)
MAP_NAMES_PATH = Path(__file__).resolve().parent / "map_names.json"

GAME_MODE_NAMES = {
    0: "DeathMatch",
    1: "DemolitionDerby",
    2: "ProtectLeader",
    3: "ResourceCapture",
    4: "Race",
    5: "TankBattle",
    6: "TankKing",
    7: "CapturePoint",
    8: "VehicleEscort",
    9: "PackageDrop",
    10: "ScudLaunch",
    11: "BattleRoyale",
    12: "Competitive",
    13: "LobbyGeneric",
    14: "LobbyBR",
    15: "GunGame",
    16: "EscortScud",
}


def area_map_names() -> dict[int, str]:
    try:
        data = json.loads(MAP_NAMES_PATH.read_text())
    except (OSError, ValueError):
        return {}
    out = {}
    for key, value in data.items():
        try:
            if isinstance(value, str) and value:
                out[int(key)] = value
        except (TypeError, ValueError):
            continue
    return out


@dataclass(frozen=True)
class ServerInfo:
    endpoint: str
    ip: str
    port: int
    location: str
    protocol: int
    mode: int
    use_teams: bool
    players: int
    area: int
    private: bool = False
    max_players: int = 16

    @property
    def map_name(self) -> str:
        return area_map_names().get(self.area, f"area_{self.area}")

    @property
    def mode_label(self) -> str:
        if self.mode == 7:
            base = "Capture Point"
        elif self.mode == 8:
            base = "Vehicle Escort"
        elif self.mode == 9:
            base = "Package Drop"
        elif self.mode == 15:
            base = "Gun Game"
        elif self.mode == 11:
            base = "Battle Royale"
        elif self.mode == 0:
            base = "Death Match"
            return ("Team " if self.use_teams else "") + base
        else:
            base = GAME_MODE_NAMES.get(self.mode, f"Mode {self.mode}")
        return base


def parse_server_list(text: str) -> list[ServerInfo]:
    text = text.strip()
    if not text or text.startswith(("Error", "404")):
        return []
    tokens = text.split(",")
    try:
        count = int(tokens[0])
    except (ValueError, IndexError):
        return []
    if count <= 0 or len(tokens) < 1 + count * 6:
        return []
    out = []
    for i in range(count):
        row = tokens[1 + i * 6:1 + (i + 1) * 6]
        endpoint, location, proto_s, flags_s, players_s, area_s = row
        m = re.fullmatch(r"(\d+\.\d+\.\d+\.\d+):(\d+)", endpoint)
        if not m:
            continue
        try:
            protocol = int(proto_s)
            flags = int(flags_s)
            players = max(0, int(players_s))
            area = int(area_s)
        except ValueError:
            continue
        if protocol < 255:
            continue
        mode = flags & 63
        use_teams = bool(flags & 128)
        private = False
        max_players = 8 if "4V4" in location.upper() or location.upper().startswith("EU_4") else 16
        if mode == 11:
            max_players = max(60, players)
        out.append(ServerInfo(
            endpoint=endpoint,
            ip=m.group(1),
            port=int(m.group(2)),
            location=location,
            protocol=protocol,
            mode=mode,
            use_teams=use_teams,
            players=players,
            area=area,
            private=private,
            max_players=max_players,
        ))
    return out


def fetch_servers(location="EUROPE", *, bases=STORE_BASES, timeout=8.0, opener=None) -> list[ServerInfo]:
    open_fn = opener or urlopen
    last_error = None
    for base in bases:
        url = f"{base.rstrip('/')}/server_list.php?location={quote(str(location))}"
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with open_fn(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            rows = parse_server_list(raw)
            if rows or raw.strip() == "0":
                return rows
        except Exception as exc:
            last_error = exc
    if last_error is not None and not isinstance(last_error, ValueError):
        return []
    return []


def fetch_join_endpoint(server_name: str, *, bases=STORE_BASES, timeout=8.0, opener=None) -> tuple[str, str, int] | None:
    open_fn = opener or urlopen
    for base in bases:
        url = f"{base.rstrip('/')}/get_server_join.php?server={quote(server_name)}"
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with open_fn(req, timeout=timeout) as resp:
                lines = [ln.strip() for ln in resp.read().decode("utf-8", errors="replace").splitlines() if ln.strip()]
            if len(lines) == 2 and lines[1] != "Offline" and ":" in lines[1]:
                host, port_s = lines[1].rsplit(":", 1)
                if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", host) and port_s.isdigit():
                    return lines[0], host, int(port_s)
        except Exception:
            continue
    return None


def discover_named_endpoints(location="EUROPE", max_n=32, *, bases=STORE_BASES, timeout=8.0, workers=8) -> dict[str, str]:
    from concurrent.futures import ThreadPoolExecutor

    def probe(i):
        name = f"{location}_{i:02d}"
        return fetch_join_endpoint(name, bases=bases, timeout=timeout)

    out = {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 16))) as pool:
        for got in pool.map(probe, range(1, max_n + 1)):
            if got is None:
                continue
            name, host, port = got
            out[f"{host}:{port}"] = name
    return out


def select_server(
    servers: list[ServerInfo],
    *,
    modes=(0,),
    areas=None,
    compiled_areas=None,
    min_players=3,
    location_prefix=None,
) -> ServerInfo | None:
    area_names = area_map_names()
    best = None
    best_score = None
    for s in servers:
        if modes is not None and s.mode not in modes:
            continue
        if areas is not None and s.area not in areas:
            continue
        if compiled_areas is not None and s.area not in compiled_areas:
            continue
        if s.players < min_players or s.players >= s.max_players:
            continue
        if location_prefix is not None and not s.location.startswith(location_prefix):
            continue
        room = s.max_players - s.players
        score = (s.players * 10.0 + min(room, 4) * 2.0
                 + (5.0 if s.area in area_names else 0.0)
                 - (20.0 if not s.use_teams and s.mode == 0 else 0.0))
        key = (-score, s.area, s.endpoint)
        if best_score is None or key < best_score:
            best, best_score = s, key
    return best
