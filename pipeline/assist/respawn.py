"""Observe one guest respawn and optionally recover a released pointer lock."""

import time

import cv2
import numpy as np

from . import guest_sniper as menu
from .damage import health
from .hud import view, zero_health
from .map_name import name_vote
from .radar import SCREEN, visible

# Unity releases the pointer during the countdown and may leave it unlocked
# after spawning. The caller must check the lock again before resuming play.
_FOCUSED_UNLOCKED = """() => document.hasFocus() && !document.hidden &&
    !document.pointerLockElement && !document.activeElement?.isContentEditable &&
    !document.activeElement?.matches('input,textarea,select')"""


# The guest PLAYER tab shows these labels instead of loadout preset controls.
_CREATE_ACCOUNT = (510, 278, 766, 300, 0x00000000FDEFEFEFFDFFEFEF00000000)
_SIGN_IN = (433, 508, 584, 531, 0x000000004000FEF67EF6FEE700200000)


def _guest_player(im):
    """Recognize the guest Items tab, excluding Loadout and account views."""
    b, g, r = cv2.split(im[:678, :770].astype(np.int16))
    green = (g > 100) & (g - b > 42) & (g - r > 42)
    if not (
        menu._border(green, 175, 244, 297, 301)
        and not menu._border(green, 175, 170, 297, 228)
        and menu._border(green, 520, 636, 755, 671)
        and green[54:74, 318:400].sum() >= 300
        and green[642:666, 562:709].sum() >= 650
    ):
        return False
    bright = np.maximum.reduce((b, g, r)).astype(np.uint8)
    return all(
        menu._matches(bright, label)
        for label in (
            menu._PLAYER,
            menu._PLAY_GAME,
            menu._SLOT["ar_rifle"],
            _CREATE_ACCOUNT,
            _SIGN_IN,
        )
    )


def _active(page, panel, end, field, locked, require_lock=None, *, stage=None):
    if time.monotonic() >= end:
        reason = "deadline"
    elif not field(page):
        reason = "wrong_field"
    elif "● REC" not in panel.inner_text():
        reason = "recording_stopped"
    else:
        captured = locked(page)
        if stage is not None:
            stage["locked"] = captured
        if require_lock is not None and captured != require_lock:
            reason = "lock_changed"
        elif not captured and not page.evaluate(_FOCUSED_UNLOCKED):
            reason = "unsafe_focus"
        elif time.monotonic() >= end:
            reason = "deadline"
        else:
            return True
    if stage is not None:
        stage["reason"] = reason
    return False


def _valid(im, news):
    return (
        isinstance(im, np.ndarray)
        and im.shape == SCREEN
        and im.dtype == np.uint8
        and not news(im)
    )


def _full_hud(im):
    return (
        health(im) == 375
        and not zero_health(im)
        and visible(im)
        and view(im).weapon == "ar_rifle"
    )


def wait_respawn(page, panel, deadline, *, field, locked, screenshot, news) -> bool:
    """Passively confirm two initial zeros, then a stable full-health guest HUD."""
    end = min(deadline, time.monotonic() + 30)
    zeros = stable = 0
    name = None
    while time.monotonic() < end:
        try:
            if not _active(page, panel, end, field, locked):
                return False
            im = screenshot(page)
            if not _active(page, panel, end, field, locked):
                return False
        except Exception:  # noqa: BLE001 - page callbacks may fail on detach
            # A closed tab or detached recording panel ends the observation.
            return False
        if not _valid(im, news):
            return False

        if zeros < 2:
            if health(im) != 0 or not zero_health(im):
                return False
            zeros += 1
        elif _full_hud(im):
            vote = name_vote(im)
            if name and vote and name != vote:
                return False
            stable += 1
            if (vote and name == vote) or stable >= 3:
                return time.monotonic() < end
            name = vote or name
        else:
            # The minimap can disappear for the entire countdown.
            stable = 0
            name = None

        delay = min(250, int(1000 * (end - time.monotonic())))
        if delay <= 0:
            return False
        try:
            page.wait_for_timeout(delay)
        except Exception:  # noqa: BLE001 - never retry a wait on a closed tab
            return False
    return False


def restore_lock(
    page, panel, deadline, *, field, locked, screenshot, news, report=None
) -> bool:
    """One M round trip. Log timings, lock states, codes and HUD readings only."""
    started = time.monotonic()
    # Four captures at 482 ms plus the shortest key/wait sequence take 3018 ms.
    lock_deadline = min(deadline, started + 4)
    end = lock_deadline
    stages = []
    stage = {}
    since = started

    def begin(name):
        nonlocal stage, since
        now = time.monotonic()
        if stage:
            stage["ms"] = round((now - since) * 1000)
        since = now
        stage = {"stage": name}
        stages.append(stage)

    def finish(reason=None):
        now = time.monotonic()
        if now >= end:
            reason = "session_deadline" if end == deadline else "restore_timeout"
        elif reason is None:
            reason = stage["reason"]
        stage["ms"] = round((now - since) * 1000)
        if report is not None:
            report.update(
                reason=reason,
                elapsed_ms=round((now - started) * 1000),
                budget_ms=max(0, round((lock_deadline - started) * 1000)),
                final_extension_ms=round((end - lock_deadline) * 1000),
                stages=stages,
            )
        return reason == "ok"

    def active(require_lock=None):
        return _active(page, panel, end, field, locked, require_lock, stage=stage)

    def confirmed(check, require_lock=None):
        if not active(require_lock):
            return False
        before = time.monotonic()
        try:
            im = screenshot(page)
        finally:
            stage["capture_ms"] = round((time.monotonic() - before) * 1000)
        if time.monotonic() >= end:
            return False
        if not _valid(im, news):
            stage["reason"] = "invalid_frame"
            return False
        if not check(im):
            stage["reason"] = (
                "menu_missing" if check is _guest_player else "hud_missing"
            )
            if report is not None and check is _full_hud:
                # The recorder can be a frame ahead of the actual check.
                # Retain only the four signals from the rejected screenshot.
                stage["hud"] = {
                    "hp": health(im),
                    "zero": bool(zero_health(im)),
                    "radar": bool(visible(im)),
                    "weapon": view(im).weapon,
                }
            return False
        return active(require_lock)

    begin("initial_hud")
    try:
        if not confirmed(_full_hud):
            return finish()
        if stage["locked"]:
            return finish("ok")
        begin("open_menu")
        if not active(False):
            return finish()
        if end - time.monotonic() < 1:
            return finish("insufficient_time")
        page.keyboard.press("m", delay=100)
        for i, delay in enumerate((350, 150), 1):
            begin(f"menu_{i}")
            if end - time.monotonic() <= delay / 1000:
                return finish("insufficient_time")
            page.wait_for_timeout(delay)
            if not confirmed(_guest_player, False):
                return finish()
        begin("close_menu")
        # Leave time for the key release and at least one passive poll.
        if end - time.monotonic() <= 0.14 + 0.35:
            return finish("insufficient_time")
        page.keyboard.press("m", delay=140)
        # If the two menu captures consumed almost the entire local budget,
        # start polling earlier. Keep the usual 350 ms observation too.
        # No additional keys and no change to either deadline.
        waits = (350, 180, 180, 220, 250, 300, 350)
        if end < deadline and 0.20 < end - time.monotonic() < 0.55:
            waits = (200, 150, *waits[1:])
        for i, delay in enumerate(waits, 1):
            begin(f"poll_{i}")
            if end - time.monotonic() <= delay / 1000:
                return finish("insufficient_time")
            page.wait_for_timeout(delay)
            if not active():
                return finish()
            if stage["locked"]:
                observed = time.monotonic()
                if observed >= lock_deadline:
                    return finish("deadline")
                # Only the last passive confirmation may outlive the poll
                # budget. Keep the session deadline and never repeat input.
                end = min(deadline, max(lock_deadline, observed + 1))
                begin("final_hud")
                return finish("ok") if confirmed(_full_hud, True) else finish()
        return finish("no_lock")
    except Exception:  # noqa: BLE001 - end recovery on any browser error
        # Never record exception text from the page or send another key.
        return finish("error")
