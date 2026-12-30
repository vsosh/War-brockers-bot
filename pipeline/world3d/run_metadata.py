"""Identify the code and settings used for a comparable live report."""

from hashlib import sha256
from pathlib import Path


PIPELINE = Path(__file__).resolve().parents[1]
SETTINGS = (
    "mode", "fire", "weapon_check", "equip_knife", "equip_sniper", "auto_navigate", "scan", "patrol", "seconds", "tick_hz", "stop_at_results",
    "plan_age_ms", "feed_window", "ready_timeout", "require_account", "playlist", "objective_distance", "tactical",
    "vision", "marks", "guided", "guided_every", "guided_max_targets", "route_jumps",
    "guided_strict_protection", "vision_every", "mark_every", "lock", "hot_reload",
    "assume_unprotected", "unprotected_by_time", "server_area", "server_mode", "expect_match_mode",
    "server_location", "server_auto", "min_players", "lobby_hops", "manual_assist", "fullscreen",
    "render_width", "mute_audio",
)


def run_metadata(args, *, pipeline=PIPELINE):
    """Fingerprint source bytes and capture settings without URLs or profile paths."""
    paths = {
        path for directory in ("world3d", "assist") for path in (pipeline / directory).iterdir()
        if path.is_file() and path.suffix in {".py", ".js", ".json"}
    }
    for name in ("analyze.py", "vision.py", "pyproject.toml", "uv.lock"):
        path = pipeline / name
        if path.is_file():
            paths.add(path)
    combined = sha256()
    for path in sorted(paths):
        combined.update(path.relative_to(pipeline).as_posix().encode())
        combined.update(b"\0")
        combined.update(sha256(path.read_bytes()).digest())
    return {
        "source_sha256": combined.hexdigest(), "source_files": len(paths),
        "settings": {name: getattr(args, name) for name in SETTINGS if hasattr(args, name)},
    }
