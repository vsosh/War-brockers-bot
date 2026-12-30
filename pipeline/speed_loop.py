"""One Speed match at a time, optionally on a private display."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time

OUT = Path("out/speed-live")
STATE_DIR = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "war-brokers-bot"
PROFILE = STATE_DIR / "profile"
BACKGROUND = Path("out/speed-background")
ACCOUNT = Path("out/speed-account")
GUEST = PROFILE.with_name("speed-guest")
KEEP_REPORTS = 120


def profile_busy(profile):
    """Keep live locks intact and let Chromium handle a dead local owner."""
    lock = profile / "SingletonLock"
    if not lock.is_symlink():
        return False
    try:
        host, _, pid = os.readlink(lock).rpartition("-")
    except FileNotFoundError:
        return False
    return host != socket.gethostname() or not pid.isdecimal() or (Path("/proc") / pid).exists()


def sign_in(account_name):
    """Wait for a manual sign-in in the project profile, without starting game controls."""
    from playwright.sync_api import sync_playwright
    from world3d.live_runner import CHROMIUM, _wait_for_account
    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            str(PROFILE), executable_path=CHROMIUM, headless=False, chromium_sandbox=True,
            no_viewport=True, args=["--no-first-run", "--window-size=1280,920"])
        try:
            page = context.pages[0]
            page.goto("https://warbrokers.io/", wait_until="domcontentloaded", timeout=30000)
            print("Waiting for sign-in in game profile", flush=True)
            _wait_for_account(page, 3600, expected=account_name)
            print("Account header and name confirmed", flush=True)
        finally:
            context.close()


def match_command(report, args):
    expected = getattr(args, "account_name", None)
    signed_in = not args.background or expected is not None
    session = ["--profile", str(PROFILE if signed_in else GUEST), "--reuse-profile"]
    if signed_in:
        session.append("--require-account")
    if expected is not None:
        session.extend(["--account-name", expected])
    # Default background runs preserve the saved equipment. A guest may
    # never change it. For visible runs leave the runner's default intact.
    if signed_in and args.equip_sniper is True:
        session.append("--equip-sniper")
    elif args.background or args.equip_sniper is False:
        session.append("--no-equip-sniper")
    if args.background:
        # Fail closed if Xvfb isn't available. Never fall back to the desktop.
        display = ["xvfb-run", "-a", "-s", "-screen 0 1440x960x24 -nolisten tcp"]
        session.append("--mute-audio")
    else:
        display = []
    return [*display, sys.executable, "-B", "-m", "world3d.supervisor",
            "--startup-timeout", "240" if args.background else "1050", "--out", str(report), "--",
            *session, "--verbose", "--ready-timeout", "150" if args.background else "900",
            "--mode", "fire", "--fire", "--lock", "--auto-navigate", "--no-tactical", "--no-marks",
            "--vision-every", "0.1", "--tick-hz", "16", "--seconds", "675",
            "--playlist", "speed", "--stop-at-results", "--hot-reload",
            "--route-jumps", args.route_jumps]


def background_history(root, keep=KEEP_REPORTS):
    # Only rotate the dedicated background series. Keep the visible account
    # reports and any other files out of this retention policy. Xvfb can
    # fail before the supervisor writes even a partial JSON.
    games = sorted({int(m[1]) for p in root.glob("game-*") if p.is_file()
                    and (m := re.fullmatch(r"game-(\d{4}|[1-9]\d{4,})\.(?:json(?:\.partial)?|log)", p.name))})
    for n in games[:-keep]:
        for suffix in (".json", ".json.partial", ".log"):
            (root / f"game-{n:04d}{suffix}").unlink(missing_ok=True)
    return (games[-1] if games else 0) + 1


def watch_background(root):
    from speed_report import collect, publish
    cache = {}
    while True:
        try:
            publish(root, collect(root, cache))
            for path in list(cache):
                if not path.exists():
                    del cache[path]
        except (OSError, ValueError, KeyError) as exc:
            print("Background report:", exc, file=sys.stderr, flush=True)
        time.sleep(5)


def next_delay(reason, interruptions):
    """Slow down after outages, but allow the next match to start."""
    if reason == "results":
        return 2
    if reason not in ("map_stale", "map_changed", "time_limit", "lobby_timeout"):
        return None
    return min(180, 8 * 2 ** min(5, max(0, interruptions-1)))


def retry_lobby(data):
    error = data.get("error_detail") or {}
    if data.get("playlist_selected") or data.get("ticks") or error.get("type") != "TimeoutError":
        return False
    return (error.get("phase") == "open_page" or
            (error.get("phase") == "lobby" and data.get("account_header_confirmed") is True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", action="store_true",
                        help="Play silently on Xvfb, keeping the latest 120 reports")
    parser.add_argument("--account-name", help="Use the saved account profile and verify its name each match")
    parser.add_argument("--sign-in-only", action="store_true",
                        help="Open the profile for manual sign-in, then close after verifying the name")
    parser.add_argument("--route-jumps", choices=("off", "single", "auto"), default="single")
    parser.add_argument("--equip-sniper", action=argparse.BooleanOptionalAction, default=None,
                        help="Equip the standard Sniper Rifle instead of secondary SCAR or Shotgun "
                             "(background requires --account-name and explicit --equip-sniper)")
    parser.add_argument("--equip-knife", action="store_true",
                        help="Replace Fist with Knife at the first spawn only")
    args = parser.parse_args()
    if args.account_name is not None and not args.account_name.strip():
        parser.error("--account-name cannot be empty")
    if args.sign_in_only and (args.background or not args.account_name):
        parser.error("--sign-in-only requires --account-name on the desktop")
    if args.background and args.equip_knife:
        parser.error("--equip-knife requires the visible account profile")
    os.umask(0o077)
    if args.sign_in_only:
        return sign_in(args.account_name.strip())
    root = (ACCOUNT if args.account_name else BACKGROUND) if args.background else OUT
    root.mkdir(parents=True, exist_ok=True)
    with (root / "loop.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.background:
            threading.Thread(target=watch_background, args=(root,), daemon=True).start()
        index = 1
        interruptions = 0
        lobby_timeouts = 0
        while True:
            if args.background:
                index = background_history(root, keep=KEEP_REPORTS - 1)
            while any(root.glob(f"game-{index:04d}.*")):
                index += 1
            base = root / f"game-{index:04d}"
            report = base.with_suffix(".json")
            if (not args.background or args.account_name) and profile_busy(PROFILE):
                raise RuntimeError("Game profile is in use")
            cmd = match_command(report, args)
            if args.equip_knife:
                cmd.append("--equip-knife")
                args.equip_knife = False
            check = root / "check-jumps.once"
            if args.route_jumps == "auto" and check.is_file():
                check.unlink()
                cmd.append("--check-jumps")
            print("Starting", report, flush=True)
            with base.with_suffix(".log").open("x") as log:
                result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log)
            if result.returncode and not report.exists():
                return result.returncode
            data = json.loads(report.read_text())
            reason = data.get("play_end")
            if result.returncode:
                # Only retry a stalled page or playlist click. Closing the window,
                # an account error or a broken client must stop the loop.
                if not retry_lobby(data) or lobby_timeouts >= 2:
                    return result.returncode
                lobby_timeouts += 1
                reason = "lobby_timeout"
            else:
                lobby_timeouts = 0
            print("Ended", report, reason, data.get("net_kills"), flush=True)
            interruptions = 0 if reason == "results" else interruptions + 1
            delay = next_delay(reason, interruptions)
            if delay is None:
                return 1
            print("Next client in", delay, "seconds", flush=True)
            time.sleep(delay)
            index += 1


if __name__ == "__main__":
    sys.exit(main())
