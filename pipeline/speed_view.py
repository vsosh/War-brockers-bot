"""View the private SPEED game without sending it input or joining another match."""
import json
import os
from pathlib import Path
import re
import select
import subprocess
import time

from PIL import Image, ImageDraw, ImageFont
from speed_loop import ACCOUNT, GUEST, PROFILE

UNIT = "war-speed-background.service"
# The Chromium guest has a 1276x720 viewport. The window on the virtual
# display clips the bottom 13 rows under the browser's startup banner.
WIDTH, HEIGHT, FPS = 1276, 706, 24
FRAME_BYTES = WIDTH * HEIGHT * 4


def guest_display():
    """Only accept the private Xvfb instance in this user's game service."""
    group = subprocess.check_output(
        ["systemctl", "--user", "show", UNIT, "-p", "ControlGroup", "--value"],
        text=True, timeout=3).strip()
    if not group.endswith("/" + UNIT):
        return None
    tasks = Path("/sys/fs/cgroup") / group.lstrip("/") / "cgroup.procs"
    for pid in tasks.read_text().split():
        proc = Path("/proc") / pid
        try:
            if (proc / "comm").read_text().strip() != "Xvfb":
                continue
            args = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
            if len(args) < 2 or not re.fullmatch(r":[0-9]+", args[1]) or "-auth" not in args:
                continue
            auth = args[args.index("-auth") + 1]
            if Path(auth).is_file():
                return dict(os.environ, DISPLAY=args[1], XAUTHORITY=auth, LC_ALL="C")
        except (FileNotFoundError, ProcessLookupError, IndexError):
            continue
    return None


def account_playing(root=ACCOUNT):
    """Only show the account profile after a verified match has started."""
    try:
        path = max(root.glob("game-*.json.partial"), key=lambda p: p.stat().st_mtime)
        if time.time() - path.stat().st_mtime > 15:
            return False
        data = json.loads(path.read_bytes())
        return (data.get("account_header_confirmed") is True
                and data.get("account_name_confirmed") is True
                and data.get("phase") == "observe" and data.get("playlist_selected") == "SPEED 4v4")
    except (OSError, ValueError):
        return False


def game_origin(windows, *, account=False):
    profile = PROFILE if account else GUEST
    for line in windows.splitlines():
        if f"({profile})" not in line or "War Brokers" not in line:
            continue
        geometry = re.search(r'\b1284x851\+\d+\+\d+\s+\+(\d+)\+(\d+)\s*$', line)
        if geometry:
            return int(geometry[1]), int(geometry[2]) + 144
    return None


def intermission():
    image = Image.new("RGB", (WIDTH, HEIGHT), "#111823")
    canvas = ImageDraw.Draw(image)
    for y, size, text, color in ((323, 46, "SPEED   4 × 4", "#e7f2ff"),
                                 (393, 25, "Подключение к матчу…", "#91c5ee")):
        font = ImageFont.truetype("DejaVuSans.ttf", size)
        canvas.text((WIDTH//2,y), text, font=font, anchor="mm", fill=color)
    return image.tobytes("raw", "BGRX")


def read_frame(pipe, timeout=1.):
    """Return one whole frame or abandon a stalled X11 capture."""
    data = bytearray(FRAME_BYTES)
    remaining = memoryview(data)
    deadline = time.monotonic() + timeout
    while remaining:
        wait = deadline - time.monotonic()
        if wait <= 0 or not select.select([pipe], [], [], wait)[0]:
            return None
        n = pipe.readinto(remaining)
        if not n:
            return None
        remaining = remaining[n:]
    return data


def stream(player, env, origin):
    x, y = origin
    source = f"{env['DISPLAY']}+{x},{y}"
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "x11grab",
               "-draw_mouse", "0", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
               "-i", source, "-c:v", "copy", "-f", "rawvideo", "pipe:1"]
    # xvfb-run can reuse the same display number. Its authority file is
    # unique to the match. FFmpeg may keep the old pipe open after X exits.
    auth = Path(env["XAUTHORITY"])
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, bufsize=0) as capture:
        try:
            frames = 0
            while player.poll() is None and auth.is_file():
                frame = read_frame(capture.stdout)
                if frame is None:
                    break
                player.stdin.write(frame)
                frames += 1
                if frames == FPS:
                    print("SPEED live", flush=True)
        finally:
            capture.terminate()
            try:
                capture.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                capture.kill()
            print("SPEED capture ended", frames, flush=True)


def main():
    # Keep one player across Xvfb restarts. Q closes only this viewer.
    command = ["mpv", "--no-config", "--no-audio", "--no-osc", "--no-input-terminal",
               "--no-cache", "--untimed", "--demuxer-readahead-secs=0", "--no-terminal",
               "--fs", "--screen=0", "--fs-screen=0", "--title=War Brokers · SPEED 4×4",
               "--demuxer=rawvideo", "--demuxer-rawvideo-mp-format=bgr0",
               f"--demuxer-rawvideo-w={WIDTH}", f"--demuxer-rawvideo-h={HEIGHT}",
               f"--demuxer-rawvideo-fps={FPS}", "-"]
    waiting = intermission()
    with subprocess.Popen(command, stdin=subprocess.PIPE) as player:
        try:
            while player.poll() is None:
                player.stdin.write(waiting)
                player.stdin.flush()
                time.sleep(.5)
                try:
                    env = guest_display()
                    if not env:
                        continue
                    windows = subprocess.check_output(
                        ["xwininfo", "-root", "-tree"], env=env, text=True, timeout=2)
                    origin = game_origin(windows)
                    if not origin and account_playing():
                        origin = game_origin(windows, account=True)
                    if origin:
                        stream(player, env, origin)
                except (FileNotFoundError, subprocess.SubprocessError):
                    # The next client gets a new display and authority file.
                    continue
        except BrokenPipeError:
            pass
        return player.wait()


if __name__ == "__main__":
    raise SystemExit(main())
