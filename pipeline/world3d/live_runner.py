"""Playwright runner for the live 3D loop.

Starts the loopback bridge with a ``LiveAgent``, injects the WebSocket client
into the game page before Unity loads, captures sparse HUD/vision frames in a
worker and ticks the agent.  Safe defaults: observation only (fire and
autonomous navigation off, execution mode ``observe``).
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import math
import os
import signal
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from functools import partial
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import cv2
import numpy as np

from .agent import (LIVE_CONTROLLER_TOLERANCE, LOCAL_ROUTE_RADIUS, LiveAgent, LiveConfig,
                    area_levels, find_level_file)
from .live import MODES, WorldBridge, WorldServer
from .live_vision import (analyze_guided, analyze_hud_crop, analyze_image,
                          decode_hud_image, error_detail)
from .model import Mark, associate
from .preflight import check_runtime, vision_backend
from .runtime import WorldFeed
from .weapon_check import WeaponCheckAgent
from .aim_metrics import AimLog
from .server_browser import (area_map_names, discover_named_endpoints,
                             fetch_servers, select_server)

ROOT = Path(__file__).resolve().parents[2]
CHROMIUM = "/usr/bin/chromium"

CAPTURE_JS = """anchor => new Promise(resolve => {
  const c = document.querySelector('canvas#unity-canvas');
  if (!c) return resolve(null);
  if (c.width < 320 || c.height < 180) return resolve(null);
  // The detectors use reference pixels. Never resize the game's own buffer.
  const w = 1276, h = 720;
  const t0 = performance.now();
  let finished = false;
  let tries = 0;
  const probe = document.createElement('canvas');
  probe.width = 8; probe.height = 8;
  const px = probe.getContext('2d', {alpha: false, willReadFrequently: true});
  const finish = info => { if (!finished) { finished = true; resolve(info); } };
  const run = () => {
    if (finished) return;
    try {
      const b = document.createElement('canvas');
      b.width = w; b.height = h;
      const x = b.getContext('2d', {alpha: false});
      const started = performance.now();
      // The counter and slot strip are bottom anchored. The Player
      // panel is centred. Keep normal camera captures in their own frame.
      if (anchor && c.height*w > c.width*h) {
        const height = c.width * h / w;
        const top = (c.height - height) * (anchor === 'bottom' ? 1 : .5);
        x.drawImage(c, 0, top, c.width, height, 0, 0, w, h);
      } else {
        x.drawImage(c, 0, 0, w, h);
      }
      // WebGL readback can sporadically yield a fully black frame after a
      // buffer swap.  Retry on the next animation frame before accepting it.
      px.drawImage(b, 0, 0, 8, 8);
      const sample = px.getImageData(0, 0, 8, 8).data;
      let peak = 0;
      for (let i = 0; i < sample.length; i += 4) {
        peak = Math.max(peak, sample[i], sample[i + 1], sample[i + 2]);
      }
      if (peak <= 6 && tries < 6) {
        tries++;
        requestAnimationFrame(run);
        return;
      }
      const captured = performance.now();
      // Keep the frozen frame in the page so Python can snapshot the agent
      // state at capture time before paying the JPEG encode latency.
      window.__WB3D_CAPTURE = b;
      finish({w, h, at_ms: captured, wait_ms: captured - t0,
              connection: window.__WB3DClient?.activeConnection ?? 0,
              draw_ms: captured - started, tries});
    } catch (e) { finish(null); }
  };
  requestAnimationFrame(run);
  setTimeout(run, 350);
})"""

CAPTURE_ENCODE_JS = """lossless => {
  const b = window.__WB3D_CAPTURE;
  window.__WB3D_CAPTURE = null;
  if (!b) return null;
  try {
    const started = performance.now();
    const data = lossless ? b.toDataURL('image/png') : b.toDataURL('image/jpeg', 0.85);
    return {jpeg_ms: performance.now() - started,
            data: data.slice(data.indexOf(',') + 1)};
  } catch (e) { return null; }
}"""

CAPTURE_HUD_JS = """collectMarker => new Promise(resolve => {
  const c = document.querySelector('canvas#unity-canvas');
  if (!c || c.width < 320 || c.height < 180) return resolve(null);
  const t0 = performance.now();
  let finished = false;
  const finish = info => { if (!finished) { finished = true; resolve(info); } };
  const run = () => {
    if (finished) return;
    try {
      const b = document.createElement('canvas');
      b.width = 160; b.height = 68;
      const x = b.getContext('2d', {alpha: false});
      const started = performance.now();
      const sx = c.width / 1276, sy = c.height / 720;
      const hud = Math.min(sx, sy);
      x.drawImage(c, c.width/2-78*hud, c.height-132*hud, 160*hud, 68*hud, 0, 0, 160, 68);
      let marker = null, gauge = null;
      const breathAt = window.__WB3DClient?.breathAt;
      if (collectMarker) {
        const mid = document.createElement('canvas');
        const measuring = Number.isFinite(breathAt) && started - breathAt < 2500;
        const n = measuring ? 318 : 62;
        mid.width = mid.height = n;
        mid.getContext('2d', {alpha:false}).drawImage(c, (638-n/2)*sx, (360-n/2)*sy, n*sx, n*sy, 0, 0, n, n);
        marker = mid.toDataURL('image/png').split(',')[1];
        if (measuring) {
          const bar = document.createElement('canvas');
          bar.width = 83; bar.height = 267;
          bar.getContext('2d', {alpha:false}).drawImage(c, 1193*sx, 230*sy, 83*sx, 267*sy, 0, 0, 83, 267);
          gauge = bar.toDataURL('image/png').split(',')[1];
        }
      }
      const drawn = performance.now();
      const data = b.toDataURL('image/png');
      const done = performance.now();
      finish({w: 160, h: 68, marker, gauge, breathAt, at_ms: started, wait_ms: started - t0,
              connection: window.__WB3DClient?.activeConnection ?? 0,
              draw_ms: drawn - started, jpeg_ms: done - drawn,
              data: data.slice(data.indexOf(',') + 1)});
    } catch (e) { finish(null); }
  };
  requestAnimationFrame(run);
  setTimeout(run, 180);
})"""

BENCH_JS = """() => new Promise(resolve => {
  const c = document.querySelector('canvas#unity-canvas');
  if (!c) return resolve(null);
  requestAnimationFrame(async () => {
    try {
      const w = c.width, h = c.height, R = {w, h};
      const rAF = () => new Promise(r => requestAnimationFrame(r));
      const timed = async (label, fn) => {
        const t = performance.now();
        const out = await fn();
        R[label] = Math.round((performance.now() - t) * 10) / 10;
        return out;
      };
      const full = document.createElement('canvas'); full.width = w; full.height = h;
      const fx = full.getContext('2d', {alpha:false});
      await timed('full_draw', async () => { fx.drawImage(c, 0, 0, w, h); });
      await timed('full_get', async () => fx.getImageData(0, 0, 1, 1));
      await timed('full_jpeg', async () => full.toDataURL('image/jpeg', 0.85));
      await rAF();
      const half = document.createElement('canvas'); half.width = w/2; half.height = h/2;
      const hx = half.getContext('2d', {alpha:false});
      await timed('half_draw', async () => { hx.drawImage(c, 0, 0, w/2, h/2); });
      await timed('half_jpeg', async () => half.toDataURL('image/jpeg', 0.85));
      await rAF();
      const q = document.createElement('canvas'); q.width = w/4; q.height = h/4;
      const qx = q.getContext('2d', {alpha:false});
      await timed('quarter_draw', async () => { qx.drawImage(c, 0, 0, w/4, h/4); });
      await timed('quarter_jpeg', async () => q.toDataURL('image/jpeg', 0.85));
      await rAF();
      const crop = document.createElement('canvas'); crop.width = 638; crop.height = 360;
      const cx = crop.getContext('2d', {alpha:false});
      await timed('crop_draw', async () => { cx.drawImage(c, 319, 180, 638, 360, 0, 0, 638, 360); });
      await timed('crop_jpeg', async () => crop.toDataURL('image/jpeg', 0.85));
      await rAF();
      try {
        const bmp = await timed('bitmap', async () => createImageBitmap(c));
        R.bitmap_size = [bmp.width, bmp.height];
        await timed('bitmap_draw', async () => { fx.drawImage(bmp, 0, 0, w, h); bmp.close(); });
      } catch (e) { R.bitmap_error = String(e); }
      try {
        await timed('full_blob', async () => full.toBlob(() => {}, 'image/jpeg', 0.85));
      } catch (e) { R.blob_error = String(e); }
      resolve(R);
    } catch (e) { resolve({error:String(e)}); }
  });
})"""



INPUT_TEST_MOUSE_JS = """([dx, dy, type]) => {
  const c = document.querySelector('canvas#unity-canvas');
  if (!c) return false;
  const r = c.getBoundingClientRect();
  c.dispatchEvent(new MouseEvent(type || 'mousemove', {
    bubbles: true, cancelable: true, view: window, button: 0,
    buttons: type === 'mousedown' ? 1 : 0, movementX: dx, movementY: dy,
    clientX: r.left + r.width / 2, clientY: r.top + r.height / 2,
  }));
  return true;
}"""

INPUT_TEST_MOUSE_AT_JS = """([dx, dy, where]) => {
  const c = document.querySelector('canvas#unity-canvas');
  if (!c) return false;
  const r = c.getBoundingClientRect();
  const target = where === 'document' ? document : where === 'window' ? window : c;
  target.dispatchEvent(new MouseEvent('mousemove', {
    bubbles: true, cancelable: true, view: window, button: 0,
    buttons: 0, movementX: dx, movementY: dy,
    clientX: r.left + r.width / 2, clientY: r.top + r.height / 2,
  }));
  return true;
}"""

INPUT_TEST_POINTER_JS = """([dx, dy]) => {
  const c = document.querySelector('canvas#unity-canvas');
  if (!c) return false;
  const r = c.getBoundingClientRect();
  c.dispatchEvent(new PointerEvent('pointermove', {
    bubbles: true, cancelable: true, view: window, pointerId: 1,
    pointerType: 'mouse', isPrimary: true, button: 0, buttons: 0,
    movementX: dx, movementY: dy,
    clientX: r.left + r.width / 2, clientY: r.top + r.height / 2,
  }));
  return true;
}"""


INPUT_TEST_KEY_JS = """([code, key, num, down]) => {
  const c = document.querySelector('canvas#unity-canvas');
  if (!c) return false;
  c.dispatchEvent(new KeyboardEvent(down ? 'keydown' : 'keyup', {
    bubbles: true, cancelable: true, view: window, key, code,
    keyCode: num, which: num,
  }));
  return true;
}"""


def _loading_splash(im):
    """Gameplay HUD can already be visible over the black loading screen."""
    if im is None or im.shape != (720, 1276, 3):
        return False
    # Ignore the minimap, compass, timer, kill log and weapon strip.
    g = cv2.cvtColor(im[160:515, 70:1206], cv2.COLOR_BGR2GRAY)
    return bool((g[:, :300] < 12).mean() > .98 and
                (g[:, -300:] < 12).mean() > .98 and
                (g[:, 340:740] > 170).mean() > .035)


def _news(im):
    if im.shape != (720, 1276, 3):
        return False
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return bool((g[168:170, 344:932] > 175).sum() >= 500
                and g[172:190, 380:820].mean() < 52)


def _grab(page, on_frame=None, *, lossless=False, anchor=None):
    from .live_vision import decode_jpeg
    try:
        result = page.evaluate(CAPTURE_JS, anchor) if anchor else page.evaluate(CAPTURE_JS)
    except Exception:
        return None
    if not result or not isinstance(result.get("w"), (int, float)):
        return None
    # Snapshot any time-sensitive context after the pixels are frozen but
    # before JPEG encoding and transfer add their latency.
    if on_frame is not None:
        try:
            on_frame(result)
        except Exception:
            pass
    try:
        encoded = (page.evaluate(CAPTURE_ENCODE_JS, True) if lossless
                   else page.evaluate(CAPTURE_ENCODE_JS))
    except Exception:
        return None
    if not encoded or not isinstance(encoded.get("data"), str):
        return None
    result = {**result, "jpeg_ms": encoded.get("jpeg_ms", 0.0),
              "data": encoded["data"]}
    try:
        im = decode_jpeg(base64.b64decode(result["data"], validate=True))
    except Exception:
        return None
    return im, result


def _grab_hud(page, collect_marker=False):
    try:
        result = page.evaluate(CAPTURE_HUD_JS, collect_marker)
    except Exception:
        return None
    if not result or not isinstance(result.get("data"), str):
        return None
    try:
        crop = decode_hud_image(base64.b64decode(result["data"], validate=True))
    except Exception:
        return None
    return crop, result


def _canvas_click(page, x, y, **kwargs):
    rect = page.locator("canvas#unity-canvas").bounding_box()
    if rect:
        # CDP dispatches mouse input in the outer viewport, whereas the DOM
        # reports its bounding rect in the emulated viewport.
        scale = getattr(page, "_wb_render_scale", 1.)
        if not isinstance(scale, (int, float)):
            scale = 1.
        page.mouse.click((rect["x"] + x * rect["width"] / 1276) * scale,
                         (rect["y"] + y * rect["height"] / 720) * scale, **kwargs)


def _close_news(page):
    """Close the in-game news modal if it appeared after initial loading."""
    for _ in range(3):
        grabbed = _grab(page)
        if grabbed is None:
            return False
        im, _ = grabbed
        if not _news(im):
            return True
        try:
            _canvas_click(page, 898, 180)
        except Exception:
            return False
        page.wait_for_timeout(300)
    return True


def _page_now(page):
    page_ms, connection = page.evaluate(
        "() => [performance.now(), window.__WB3DClient?.activeConnection ?? 0]")
    return float(page_ms), connection


def _clock_at_page(bridge, page_ms, connection):
    """Project a sample of the active stream; caller holds bridge.lock."""
    if bridge.offset is not None and connection == bridge.connection:
        return bridge._clock(page_ms)
    return None


def _page_status(page, bridge):
    page_ms, connection = _page_now(page)
    with bridge.lock:
        now = _clock_at_page(bridge, page_ms, connection)
        return None if now is None else bridge.agent.feed.local_status(now)


class _RoundWatch:
    """Track server map samples on the bridge's monotonic clock."""
    def __init__(self, area, started, timeout=5.):
        self.timeout = timeout
        self.area = area
        self.last_at = started

    def end_reason(self, info, now):
        if info is not None:
            if info.area != self.area:
                return "map_changed"
            self.last_at = info.at
        # A live page can continue sending local camera updates long after
        # the last decoded map sample. The countdown itself may pause.
        if now - self.last_at >= self.timeout:
            return "map_stale"
        if info is not None and info.state == 3:
            return "results"
        return None

    def stop(self, agent, now, report, *, speed_autoplay):
        """Check the current map and connection-local decoder under the bridge lock."""
        reason = self.end_reason(agent.feed.map_info, now)
        if speed_autoplay and reason in (None, "map_stale") and now >= self.last_at + .8:
            # A partial frame can increment version_mismatch and be safely
            # discarded. Only a rejected follow-up confirms the decoder has
            # stopped. A reconnect replaces this decoder during the grace period.
            decoder = agent._decoder
            if (decoder is not None and decoder.version != 282
                    and decoder.diagnostics.get("version_mismatch", 0) > 0
                    and decoder.diagnostics.get("unsupported_version", 0) > 0):
                reason = "map_stale"
                report["stream_end_detail"] = "unsupported_version"
        if reason is None:
            return False
        report["play_end"] = reason
        return True


def _match_sample(bridge, page_ms, connection):
    """Check one stream and life using capture times, independent of HTTP batching."""
    with bridge.lock:
        feed = bridge.agent.feed
        now = _clock_at_page(bridge, page_ms, connection)
        info = None if now is None else feed._map_at(now)
        status = None if now is None else feed.local_status(now)
        stamps = [] if now is None else sorted(
            t for t in bridge.in_page_ms if 0 <= page_ms - t <= 2000)
        # A burst released by scene loading is not proof of a running match.
        # Use the most recent continuous segment, including on quiet servers.
        start = 0
        for i in range(1, len(stamps)):
            if stamps[i] - stamps[i - 1] > 500:
                start = i
        stamps = stamps[start:]
        span = stamps[-1] - stamps[0] if stamps else 0
        age = page_ms - stamps[-1] if stamps else None
        live = (span >= 500 and len(set(stamps)) >= 3 and age <= 500)
        alive = status is not None and status.hp > 0 and not feed.local_dead
        return {
            "present": info is not None,
            "area": None if info is None else info.area,
            "state": None if info is None else info.state,
            "mode": None if info is None else info.mode,
            "teams": None if info is None else info.use_teams,
            "alive": alive, "local_hp": None if status is None else status.hp,
            "stream_live": live, "dead": now is not None and feed.local_dead,
            "incoming_frames": len(stamps),
            "incoming_span_ms": round(span, 1),
            "incoming_age_ms": None if age is None else round(age, 1),
            "incoming_hz": round((len(stamps) - 1) * 1000 / span, 1) if span else 0,
            "match_active": info is not None and info.state == 2 and alive and live,
        }


def _respawn_due(now, dead_since, last, stream_ok):
    # The first click at 7.5s routinely lands inside the eight-second timer.
    return (stream_ok and dead_since is not None and now - dead_since >= 8.15
            and now - last >= 2.0)


def _default_spawn(page):
    """Request the normal default spawn. Only a later status can confirm it."""
    return bool(page.evaluate("""() => {
        const game = window.gameInstance;
        if (!game || typeof game.SendMessage !== 'function') return false;
        try {
            game.SendMessage('ScriptObject', 'onDefaultSpawnButton');
            return true;
        } catch (e) { return false; }
    }"""))


def _wait_for_match(page, bridge, timeout, progress, *, allow_spawn=False, expected_mode=None):
    started = time.monotonic()
    attempts = sent = 0
    next_spawn = 0.0
    while True:
        sample = _match_sample(bridge, *_page_now(page))
        elapsed = time.monotonic() - started
        sample["wait_s"] = round(elapsed, 2)
        sample["spawn_attempts"] = attempts
        sample["spawn_requests"] = sent
        progress.report["map_ready"] = sample
        progress.pulse()
        if sample["match_active"] or elapsed >= timeout:
            return sample
        # A guest may already have died while the map was loading. Never
        # infer death from a missing status, a silent stream or an old map.
        if (allow_spawn and sample["state"] == 2 and sample["stream_live"]
                and sample["dead"] and sample["local_hp"] in (None, 0)
                and attempts < 8 and elapsed >= next_spawn):
            _require_match_mode(sample["mode"], expected_mode)
            attempts += 1
            sent += int(_default_spawn(page))
            next_spawn = elapsed + 1.5
        page.wait_for_timeout(150)


def _wait_for_ready(page, timeout, *, bridge=None, progress=None):
    from assist.hud import view, zero_health

    started = time.monotonic()
    last_error = None
    while time.monotonic() - started < timeout:
        if progress is not None:
            progress.pulse()
        page.wait_for_timeout(250)
        grabbed = _grab(page)
        if grabbed is None:
            continue
        im, info = grabbed
        if _loading_splash(im):
            if progress is not None:
                progress.report["loading_frames"] = progress.report.get("loading_frames", 0) + 1
            continue
        if _news(im):
            _canvas_click(page, 898, 180)
            continue
        try:
            weapon = view(im).weapon
            ready = weapon == "ar_rifle" or zero_health(im)
            if bridge is not None:
                # Direct joins must have live telemetry for this document.
                ready = ready or weapon not in (None, "", "unknown")
                if ready or isinstance(bridge.agent, WeaponCheckAgent) or getattr(bridge, "manual_assist", False):
                    with bridge.lock:
                        now = _clock_at_page(bridge, info["at_ms"], info["connection"])
                        feed = bridge.agent.feed
                        if not ready and now is not None:
                            # The guest can spawn with the knife. Its icon may
                            # never match a HUD template. Input still waits for
                            # a live match, positive HP, lock and fresh view.
                            state = feed.local_player_state(now, window=.5)
                            ready = bool(state and state.get("weapon_slots")
                                         and feed.view(now) is not None)
                        ready = (ready and now is not None and feed.local_status(now) is not None)
            if ready:
                return round(time.monotonic() - started, 2)
        except (OSError, ImportError):
            raise
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        detail = error_detail(last_error)
        raise RuntimeError(f"HUD did not become ready ({detail['type']}: {detail['message']})") from last_error
    raise RuntimeError("HUD did not become ready")


def _switch_via_unity(page, bridge, server_name, target_area, report, log, progress=None):
    result = {"name": server_name, "target_area": target_area, "sent": False}
    report["server_switch"] = result
    before_conn = getattr(bridge, "connection", None)
    feed = getattr(getattr(bridge, "agent", None), "feed", None)
    before_gen = getattr(feed, "generation", None)
    info0 = getattr(feed, "map_info", None)
    before_area = None if info0 is None else info0.area
    result["before_area"] = before_area
    result["before_conn"] = before_conn
    deadline = time.monotonic() + 12.0
    sent = False
    while time.monotonic() < deadline:
        if progress is not None:
            progress.pulse()
        try:
            sent = bool(page.evaluate(
                """name => {
                    try {
                        if (!window.gameInstance) return false;
                        window.gameInstance.SendMessage('ScriptObject', 'joinServer', name);
                        return true;
                    } catch (e) { return false; }
                }""", server_name))
        except Exception:
            sent = False
        if sent:
            break
        page.wait_for_timeout(300)
    result["sent"] = sent
    if not sent:
        log({"stage": "server_switch_failed", "reason": "unity_not_ready", "name": server_name})
        return
    sw_deadline = time.monotonic() + 15.0
    while time.monotonic() < sw_deadline:
        if progress is not None:
            progress.pulse()
        page.wait_for_timeout(250)
        try:
            info = getattr(feed, "map_info", None)
            conn = getattr(bridge, "connection", None)
            gen = getattr(feed, "generation", None)
            if info is not None and info.state == 2:
                area = info.area
                hit_target = target_area is not None and area == target_area
                new_conn = (conn is not None and before_conn is not None and conn != before_conn)
                changed_map = before_area is not None and area != before_area
                new_gen = (before_gen is not None and gen is not None
                           and gen > before_gen and area is not None)
                if hit_target or new_conn or changed_map or new_gen:
                    result["landed_area"] = area
                    result["connection_changed"] = new_conn
                    log({"stage": "server_switched", **result})
                    return
        except Exception:
            continue
    try:
        info = getattr(feed, "map_info", None)
        result["landed_area"] = None if info is None else info.area
    except Exception:
        pass
    log({"stage": "server_switch_timeout", **result})


def _menu_connect_visible(im):
    import numpy as np
    arr = np.asarray(im)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return False
    h, w = arr.shape[:2]
    if h < 480 or w < 840:
        return False
    patch = arr[453:469, 735:825, :3].astype(int)
    green = (patch[:, :, 1] > 180) & (patch[:, :, 1] > patch[:, :, 0] * 2.5) & (patch[:, :, 1] > patch[:, :, 2] * 2.5)
    return bool(green.mean() > 0.6)


def _wait_for_account(page, timeout, progress=None, *, expected=None):
    """Wait for the signed-in header. Only compare the visible display name."""
    deadline = time.monotonic() + timeout
    stable = 0
    while time.monotonic() < deadline:
        if progress is not None:
            progress.pulse()
        url = urlsplit(page.url)
        signed_in = (url.scheme == "https" and url.hostname in ("warbrokers.io", "www.warbrokers.io")
                     and page.locator("#logged-in-container #logout").is_visible()
                     and page.locator("#logged-in-container #user-name").is_visible()
                     and not page.locator("#login-create-account-header").is_visible())
        if signed_in and expected is not None:
            name = page.locator("#logged-in-container #user-name").inner_text(timeout=2000).strip()
            signed_in = name == expected
            if not signed_in and name and progress is not None and progress.phase == "wait_account":
                progress.enter("account_mismatch")
        stable = stable + 1 if signed_in else 0
        if stable >= 2:
            return
        page.wait_for_timeout(500)
    raise TimeoutError("Waiting for War Brokers sign-in timed out before joining a match")


def _open_game(page, bridge, args, server_name, report, log, progress=None):
    lobby_url = args.game_url
    url = urlsplit(lobby_url)
    if url.path.endswith("/game3d.php"):
        lobby_url = urlunsplit(url._replace(path=url.path.removesuffix("game3d.php"),
                                           query="", fragment=""))
    if progress is not None:
        progress.enter("open_page")
    page.goto(lobby_url, wait_until="domcontentloaded", timeout=30000)
    if getattr(args, "require_account", False):
        if progress is not None:
            progress.enter("wait_account")
        expected = getattr(args, "account_name", None)
        _wait_for_account(page, args.ready_timeout, progress, expected=expected)
        report["account_header_confirmed"] = True
        if expected is not None:
            report["account_name_confirmed"] = True
        log({"stage": "account_header_confirmed", "name_checked": expected is not None})
    if progress is not None:
        progress.enter("lobby")
    speed = getattr(args, "playlist", "classic") == "speed"
    label = "SPEED 4v4" if speed else "CLASSIC 8v8"
    page.get_by_text(label, exact=False).first.click()
    report["playlist_selected"] = label
    log({"stage": "playlist_selected", "label": label})
    page.locator("canvas#unity-canvas").wait_for(timeout=20000)
    if speed:
        # Speed does its own matchmaking. A direct Classic join here would
        # silently override the player's choice of team size.
        if progress is not None:
            progress.enter("wait_hud")
        return _wait_for_ready(page, args.ready_timeout, bridge=bridge, progress=progress)
    from assist.hud import view, zero_health
    joined_direct = False
    join_target = server_name or "EUROPE_01"
    last_join_try = -100.0
    last_conn_click = -100.0
    menu_since = None
    for _poll in range(90):
        if progress is not None:
            progress.pulse()
        grabbed = _grab(page)
        in_game_hud = False
        menu_vis = False
        if grabbed is not None:
            im, _info = grabbed
            if _loading_splash(im) and not joined_direct:
                report["loading_frames"] = report.get("loading_frames", 0) + 1
                page.wait_for_timeout(350)
                continue
            try:
                wname = view(im).weapon
            except (OSError, ImportError):
                raise
            except Exception:
                wname = None
            if wname not in (None, "", "unknown") or zero_health(im):
                in_game_hud = True
            else:
                menu_vis = _menu_connect_visible(im)
        now_m = time.monotonic()
        if in_game_hud and _poll >= 2:
            break
        if menu_vis and grabbed is not None:
            if menu_since is None:
                menu_since = now_m
            if now_m - menu_since >= 8.0 and now_m - last_conn_click >= 6.0:
                last_conn_click = now_m
                try:
                    _canvas_click(page, 780, 461, button="left", delay=30)
                except Exception:
                    pass
        else:
            menu_since = None
        if grabbed is not None and (menu_vis or _poll % 6 == 0) and now_m - last_join_try >= 4.5:
            last_join_try = now_m
            try:
                sent = bool(page.evaluate(
                    """name => {
                        try {
                            if (!window.gameInstance) return false;
                            window.gameInstance.SendMessage('ScriptObject', 'joinServer', name);
                            return true;
                        } catch (e) { return false; }
                    }""", join_target))
                if sent:
                    joined_direct = True
                    log({"stage": "menu_direct_join", "server": join_target, "sent": True})
                    break
            except Exception:
                pass
        page.wait_for_timeout(350)
    report["menu_connect_clicked"] = joined_direct
    if progress is not None:
        progress.enter("wait_hud")
    ready_s = _wait_for_ready(page, args.ready_timeout, bridge=bridge, progress=progress)
    if server_name is not None and not joined_direct:
        target_area = (report.get("server_target") or {}).get("area")
        if progress is not None:
            progress.enter("server_switch")
        _switch_via_unity(page, bridge, server_name, target_area, report, log, progress)
    return ready_s


def _vision_job(im, page_ms, with_marks, mark_context=None, *,
                guided_context=None, strict_protection=False, max_targets=6,
                allow_full_frame=True):
    if with_marks and guided_context is not None:
        camera, targets = guided_context
        facts, meta = analyze_guided(
            im, page_ms, camera, targets, strict_protection=strict_protection,
            max_targets=max_targets, input_size=320, allow_full_frame=allow_full_frame)
    else:
        facts, meta = analyze_image(im, page_ms, with_marks=with_marks and allow_full_frame,
                                    strict_protection=strict_protection)
    rows = facts.get("marks", ())
    unbound = [m for m in rows if m.get("uid") is None]
    if unbound and mark_context is not None:
        camera, tracks, mark_at = mark_context
        marks = [Mark(tuple(m["head"]), m["team"], m["alive"],
                      mark_at + (m["at_ms"] - page_ms) / 1000.0, m.get("protected"))
                 for m in unbound]
        bound_uids = {m["uid"] for m in rows if m.get("uid") is not None}
        matched = {id(mark): uid for uid, mark in associate(camera, tracks, marks).items()
                   if uid not in bound_uids}
        for row, mark in zip(unbound, marks):
            if id(mark) in matched:
                row["uid"] = matched[id(mark)]
    if rows:
        meta["mark_assoc"] = sum(m.get("uid") is not None for m in rows)
        meta["mark_unassociated"] = len(rows) - meta["mark_assoc"]
    return facts, meta, page_ms


def _mark_context_locked(bridge, page_ms, clock_state):
    """Snapshot camera/tracks for marks; caller holds ``bridge.lock``."""
    if bridge.offset is None:
        return None
    if clock_state.get("connection", bridge.connection) != bridge.connection:
        return None
    base_ms = clock_state.get("page_ms")
    base_mono = clock_state.get("mono")
    if base_ms is None or base_mono is None:
        return None
    now_ms = base_ms + (time.monotonic() - base_mono) * 1000.0
    page_s = bridge._clock(page_ms)
    now_s = bridge._clock(now_ms)
    if not 0.0 <= now_s - page_s <= 0.043:
        return None
    agent = bridge.agent
    sight = (getattr(agent, "_vision", None) or {}).get("sight") or "hip"
    camera_for_time = getattr(agent, "camera_for_time", None)
    if callable(camera_for_time):
        camera = camera_for_time(page_s, sight)
    else:
        camera, _ = agent._camera(page_s, sight)
    if camera is None:
        camera, _ = agent._camera(now_s, sight)
    if camera is None:
        return None
    tracks = tuple(t for t in agent.feed.snapshot(camera.at).remotes
                   if t.fresh(camera.at))
    return camera, tracks, page_s


def _capture_mark_context(bridge, page_ms, clock_state):
    """Snapshot camera and remote tracks for capture-time mark association."""
    return _capture_snapshot(bridge, page_ms, clock_state)[1]


def _hud_job(crop, page_ms):
    facts, meta = analyze_hud_crop(crop, page_ms)
    return facts, meta, page_ms


def _capture_epoch(bridge, page_ms, *, connection=None):
    """Return ``(connection, generation)`` for pixels frozen at page time.

    The bridge maps capture page times to its page-clock generation log, so a
    late vision result or a HUD crop from the previous life cannot be applied
    after a respawn/map/connection reset, and an improved latency estimate
    cannot move an already-recorded epoch boundary.
    """
    if bridge is None or page_ms is None:
        return None
    try:
        return bridge.epoch_at_page(page_ms, connection=connection)
    except Exception:
        return None


def _capture_snapshot(bridge, page_ms, clock_state, *, connection=None):
    """Return ``(epoch, mark_context)`` from one locked feed snapshot.

    The bridge lock keeps the epoch, camera and tracks consistent. Captures
    from an earlier epoch keep their tag for fact filtering.
    """
    epoch, context, _ = _capture_contexts(
        bridge, page_ms, clock_state, connection=connection)
    return epoch, context


def _capture_contexts(bridge, page_ms, clock_state, *, connection=None, guided=False):
    """Snapshot optional guided targets under the same lock as the frame epoch."""
    if bridge is None or page_ms is None:
        return None, None, None
    epoch, context = None, None
    try:
        with bridge.lock:
            if bridge.offset is None or bridge.connection is None:
                return None, None, None
            epoch = bridge.epoch_at_page(page_ms, connection=connection)
            if epoch != (bridge.connection, bridge.agent.feed.generation):
                return epoch, None, None
            context = _mark_context_locked(bridge, page_ms, clock_state)
            if guided and context is not None:
                camera, tracks, page_s = context
                if math.isclose(camera.at, page_s, rel_tol=0.0, abs_tol=1e-9):
                    from .guided_vision import targets_from_tracks

                    actor_infos = getattr(bridge.agent.feed, "actor_infos", None)
                    infos = actor_infos(page_s) if callable(actor_infos) else ()
                    info_by_uid = {a.uid: a for a in infos}
                    scene = getattr(bridge.agent, "scene", None)
                    chosen = []
                    for t in targets_from_tracks(
                            tracks, infos, now=page_s, default_team="enemy"):
                        if t.team != "enemy" or (t.hp is not None and t.hp <= 0):
                            continue
                        ai = info_by_uid.get(t.uid)
                        if ai is not None and getattr(ai, "vehicle_type", None) not in (None, 3):
                            continue
                        if scene is not None and hasattr(scene, "visible"):
                            try:
                                head_pt = (t.pos[0], t.pos[1] + 2.2, t.pos[2])
                                chest_pt = (t.pos[0], t.pos[1] + 1.5, t.pos[2])
                                if not (scene.visible(camera.pos, head_pt)
                                        or scene.visible(camera.pos, chest_pt)):
                                    continue
                            except Exception:
                                pass
                        chosen.append(t)
                    targets = tuple(chosen)
                    stats = getattr(bridge.agent, "los_stats", None)
                    if isinstance(stats, dict):
                        stats["captures"] = stats.get("captures", 0) + 1
                        stats["los_targets"] = stats.get("los_targets", 0) + len(targets)
                        if targets:
                            stats["frames_with_los_target"] = stats.get("frames_with_los_target", 0) + 1
                    return epoch, context, (camera, targets)
    except Exception:
        pass
    return epoch, context, None


def _fresh_facts(full, hud, epoch, sent, max_age_ms=1000.0, *,
                 mark_max_age_ms=None, hud_max_age_ms=1500.0, meta_max_age_ms=15000.0):
    """Merge fresh HUD/full facts belonging to the current capture epoch."""
    ttl = {"marks": max_age_ms if mark_max_age_ms is None else mark_max_age_ms,
           "weapon": meta_max_age_ms, "sight": meta_max_age_ms,
           "local_ammo": hud_max_age_ms, "reloading": hud_max_age_ms,
           "local_hp": max(hud_max_age_ms, 1500.0)}
    chosen = {}
    for bucket in (full, hud):
        for key, entry in bucket.items():
            if not isinstance(entry, tuple) or len(entry) != 3:
                continue
            value, at_ms, tag = entry
            if tag != epoch:
                continue
            if not 0.0 <= sent - at_ms <= ttl.get(key, max_age_ms):
                continue
            if key not in chosen or at_ms >= chosen[key][0]:
                chosen[key] = (at_ms, value)
    return {key: value for key, (_, value) in chosen.items()}



def _input_test(page, bridge, *, locked_ok, report, calib_dir=None):
    """Dispatch known synthetic events and read back 0x81 deltas (no fire)."""
    from .model import wrap

    out = {"lock": locked_ok}
    if not locked_ok:
        return out
    saved = {}

    def snap(name):
        grabbed = _grab(page)
        if grabbed is None:
            return
        im, info = grabbed
        saved[name] = {"info": info, "im": im}
        if calib_dir is not None:
            calib_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            raw = base64.b64decode(info["data"])
            path = calib_dir / f"{name}.jpg"
            path.write_bytes(raw)
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass

    def view_now():
        sent, connection = _page_now(page)
        with bridge.lock:
            now = _clock_at_page(bridge, sent, connection)
            return sent, None if now is None else bridge.agent.feed.view(now)

    try:
        status = _page_status(page, bridge)
        out["alive"] = bool(status is not None and status.hp > 0)
        out["hp"] = None if status is None else status.hp
    except Exception:
        out["alive"] = None

    def wait_change(before, field, limit=1.8, settle=0.0):
        started = time.monotonic()
        last = before
        changed_at = None
        while time.monotonic() - started < limit:
            page.wait_for_timeout(40)
            _, v = view_now()
            if v is None:
                continue
            value = getattr(v, field) if field != "pos" else v.pos
            old = getattr(before, field) if field != "pos" else before.pos
            if field == "pos":
                moved = sum((a - b) ** 2 for a, b in zip(value, old)) > 1e-6
            else:
                moved = abs(wrap(value - old)) > 1e-4
            last = v
            if moved:
                if settle <= 0:
                    return v
                if changed_at is None:
                    changed_at = time.monotonic()
                elif time.monotonic() - changed_at >= settle:
                    return v
            elif changed_at is not None and time.monotonic() - changed_at >= settle:
                return v
        return last

    base = view_now()[1]
    if base is None:
        out["error"] = "no_view"
        return out
    if calib_dir is not None:
        snap("base")
    out["base"] = {"pos": list(base.pos), "yaw": base.yaw, "pitch": base.pitch}
    page.evaluate(INPUT_TEST_MOUSE_JS, [40, 0, "mousemove"])
    yaw_view = wait_change(base, "yaw", settle=0.25)
    if calib_dir is not None:
        snap("yaw_right_40")
    out["yaw"] = {
        "dx": 40,
        "from": base.yaw,
        "to": None if yaw_view is None else yaw_view.yaw,
        "delta": None if yaw_view is None else round(wrap(yaw_view.yaw - base.yaw), 4),
        "gain_deg_per_px": None if yaw_view is None else round(wrap(yaw_view.yaw - base.yaw) / 40, 5),
    }
    pitch_base = yaw_view or base
    page.evaluate(INPUT_TEST_MOUSE_JS, [0, -30, "mousemove"])
    pitch_view = wait_change(pitch_base, "pitch", settle=0.25)
    if calib_dir is not None:
        snap("pitch_up_30")
    out["pitch"] = {
        "dy": -30,
        "from": pitch_base.pitch,
        "to": None if pitch_view is None else pitch_view.pitch,
        "delta": None if pitch_view is None else round(pitch_view.pitch - pitch_base.pitch, 4),
        "gain_deg_per_px": None if pitch_view is None else round(
            (pitch_view.pitch - pitch_base.pitch) / -30, 5),
    }
    probes = {}
    for name, dx in (("left_250", -250), ("right_250", 250),
                     ("left_80", -80), ("right_40", 40)):
        probe_base = view_now()[1]
        if probe_base is None:
            probes[name] = {"dx": dx, "delta": None}
            continue
        page.evaluate(INPUT_TEST_MOUSE_JS, [dx, 0, "mousemove"])
        probe_after = wait_change(probe_base, "yaw", settle=0.25)
        probes[name] = {
            "dx": dx,
            "from": probe_base.yaw,
            "to": None if probe_after is None else probe_after.yaw,
            "delta": None if probe_after is None else round(
                wrap(probe_after.yaw - probe_base.yaw), 4),
            "gain_deg_per_px": None if probe_after is None else round(
                wrap(probe_after.yaw - probe_base.yaw) / dx, 5),
        }
    out["mouse_probes"] = probes
    # Response curve of one clamped 200 px synthetic mousemove.
    curve = []
    curve_base = view_now()[1]
    if curve_base is not None:
        started = time.monotonic()
        page.evaluate(INPUT_TEST_MOUSE_JS, [200, 0, "mousemove"])
        for _ in range(10):
            page.wait_for_timeout(40)
            _, v = view_now()
            if v is not None:
                curve.append({
                    "ms": round((time.monotonic() - started) * 1000, 1),
                    "dyaw": round(wrap(v.yaw - curve_base.yaw), 3),
                })
    out["curve_200"] = curve
    bursts = {}
    for name, mode in (("sync3", "sync"), ("async3", "async")):
        burst_base = view_now()[1]
        if burst_base is None:
            bursts[name] = None
            continue
        if mode == "sync":
            page.evaluate("""([dx]) => {
              const c = document.querySelector('canvas#unity-canvas');
              const r = c.getBoundingClientRect();
              for (let i = 0; i < 3; i++) c.dispatchEvent(new MouseEvent('mousemove', {
                bubbles: true, cancelable: true, view: window, button: 0,
                buttons: 0, movementX: dx, movementY: 0,
                clientX: r.left + r.width / 2, clientY: r.top + r.height / 2,
              }));
            }""", [200])
        else:
            for _ in range(3):
                page.evaluate(INPUT_TEST_MOUSE_JS, [200, 0, "mousemove"])
                page.wait_for_timeout(30)
        after = wait_change(burst_base, "yaw", settle=0.3)
        bursts[name] = round(wrap(after.yaw - burst_base.yaw), 3) if after is not None else None
    out["bursts"] = bursts
    diagnostics = {}
    try:
        diagnostics["state"] = page.evaluate("""() => ({
          focus: document.hasFocus(),
          visible: document.visibilityState,
          active: document.activeElement ? document.activeElement.tagName : null,
          locked: document.pointerLockElement ===
                  document.querySelector('canvas#unity-canvas'),
          width: window.innerWidth, height: window.innerHeight,
        })""")
    except Exception as exc:
        diagnostics["state"] = {"error": type(exc).__name__}
    def probe_extra(name, action):
        probe_base = view_now()[1]
        if probe_base is None:
            diagnostics[name] = None
            return
        try:
            action()
        except Exception as exc:
            diagnostics[name] = {"error": type(exc).__name__}
            return
        after = wait_change(probe_base, "yaw", limit=1.0)
        diagnostics[name] = round(wrap(after.yaw - probe_base.yaw), 4) if after is not None else None
    probe_extra("at_document", lambda: page.evaluate(INPUT_TEST_MOUSE_AT_JS, [40, 0, "document"]))
    probe_extra("at_window", lambda: page.evaluate(INPUT_TEST_MOUSE_AT_JS, [40, 0, "window"]))
    probe_extra("pointermove", lambda: page.evaluate(INPUT_TEST_POINTER_JS, [40, 0]))
    probe_extra("real_move", lambda: page.mouse.move(700, 360, steps=4))
    probe_extra("real_move2", lambda: page.mouse.move(820, 400, steps=4))
    out["diagnostics"] = diagnostics
    before_keys = view_now()[1] or pitch_view or base
    out_before = len(bridge.out_times)
    packets_before = bridge.summary()["agent"]["packets"].get("out", 0)
    page.evaluate(INPUT_TEST_KEY_JS, ["KeyW", "w", 87, True])
    page.wait_for_timeout(1000)
    page.evaluate(INPUT_TEST_KEY_JS, ["KeyW", "w", 87, False])
    moved = wait_change(before_keys, "pos", limit=1.8)
    packets_after = bridge.summary()["agent"]["packets"].get("out", 0)
    times = list(bridge.out_times)[out_before:]
    gaps = [round((b - a) * 1000, 1) for a, b in zip(times, times[1:])]
    delta = None if moved is None else [round(a - b, 3) for a, b in zip(moved.pos, before_keys.pos)]
    heading = None if delta is None else round(math.degrees(math.atan2(delta[0], delta[2])), 2)
    out["walk"] = {
        "ms": 1000,
        "out_packets": packets_after - packets_before,
        "out_gaps_ms": gaps[:20],
        "from_yaw": before_keys.yaw,
        "delta": delta,
        "distance": None if delta is None else round(math.hypot(delta[0], delta[2]), 3),
        "heading": heading,
        "expected_heading": before_keys.yaw,
    }
    if calib_dir is not None and saved:
        state = {k: {"at_ms": v["info"]["at_ms"], "w": v["info"]["w"],
                     "h": v["info"]["h"], "draw_ms": v["info"]["draw_ms"]}
                 for k, v in saved.items()}
        meta = calib_dir / "state.json"
        meta.write_text(json.dumps({"input_test": out, "frames": state,
                                    "views": {
                                        "base": out.get("base"),
                                    }}, indent=2))
        try:
            os.chmod(meta, 0o600)
        except OSError:
            pass
    return out


def _warm_vision():
    """Warm model requests on the serial vision worker."""
    from assist import detect
    import torch

    backend = vision_backend()
    warmed = {"backend": backend.name}
    threads = torch.get_num_threads()
    torch.set_num_threads(min(4, threads))
    try:
        if backend.name == "openvino":
            from assist.ov_cpu import Engine

            try:
                with redirect_stdout(sys.stderr):
                    detect.engine = Engine(backend.folder, gpu=backend.device == "GPU")
            except Exception as exc:
                if os.environ.get("WB_OV_DIR") or os.environ.get("WB_OV_DEVICE"):
                    raise
                warmed = {"backend": "pytorch", "fallback": error_detail(exc)}
                detect.engine = None
        else:
            detect.engine = None
        if detect.engine is None:
            for name in ("moving", "cover"):
                detect.detector(detect.WEIGHTS[name])
        detect.predict(np.zeros((256, 256, 3), np.uint8), "skins", 320)
    finally:
        torch.set_num_threads(threads)
    return warmed


def _prepare_profile(path, reuse=False):
    """Create a profile or open an existing directory when reuse is requested."""
    if path is None:
        return Path(tempfile.mkdtemp(prefix="world_profile_"))
    path = Path(path)
    if path.exists():
        if not path.is_dir():
            raise ValueError("Profile path is not a directory")
        if not reuse and any(path.iterdir()):
            raise ValueError("Refusing to remove an existing non-empty profile directory")
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    return path


def loadable_areas():
    """Return area IDs with a compiled level file available locally."""
    areas = set()
    for area, level in area_levels().items():
        path = find_level_file(level) if level else None
        if path is not None and path.is_file():
            areas.add(area)
    return areas


def _resolve_server_target(args, *, fetch_fn=fetch_servers,
                           discover_fn=discover_named_endpoints,
                           compiled=None) -> tuple[str | None, dict]:
    """Resolve an explicit name or a filtered server-list selection."""
    name = getattr(args, "server_name", None)
    area = getattr(args, "server_area", None)
    mode = getattr(args, "server_mode", 0)
    location = getattr(args, "server_location", "EUROPE")
    info = {"requested_server_name": name, "requested_area": area,
            "server_name": name, "location": location, "area": area,
            "mode": mode, "map_name": None, "players": None, "endpoint": None}
    if name:
        if area is not None:
            info["map_name"] = area_map_names().get(area)
        return name, info
    if area is None and not getattr(args, "server_auto", False) and location == "EUROPE":
        return None, {}
    if compiled is None:
        compiled = loadable_areas()
    chosen = select_server(fetch_fn(location), modes=(mode,),
                           areas=None if area is None else (area,),
                           compiled_areas=compiled,
                           min_players=getattr(args, "min_players", 4))
    if chosen is None:
        info["fallback_reason"] = "no_matching_server"
        return None, info
    name = discover_fn(location=chosen.location).get(chosen.endpoint)
    info.update(server_name=name, location=chosen.location, area=chosen.area,
                map_name=chosen.map_name, players=chosen.players,
                endpoint=chosen.endpoint)
    if name is None:
        info["fallback_reason"] = "endpoint_has_no_server_name"
    return name, info


def _require_match_mode(actual, expected):
    if expected is not None and actual != expected:
        raise RuntimeError(f"Expected match mode {expected}, observed {actual}")


def _server_url(game_url, server_name):
    url = urlsplit(game_url)
    path = url.path if url.path.endswith("/game3d.php") else "/game3d.php"
    query = [(key, value) for key, value in parse_qsl(url.query, keep_blank_values=True)
             if key not in ("server", "classic")]
    if not any(key == "nick" and value for key, value in query):
        query = [(key, value) for key, value in query if key != "nick"]
        query.append(("nick", "WBAgent"))
    if ("fvf", "true") not in query:
        query.append(("classic", "true"))
    query.append(("server", server_name))
    return urlunsplit(url._replace(path=path, query=urlencode(query)))


def _sample_clock(page):
    """Sample the page time and stream together, with a monotonic anchor."""
    before = time.monotonic()
    page_ms, connection = _page_now(page)
    after = time.monotonic()
    return {"page_ms": page_ms, "connection": connection,
            "mono": (before + after) * 0.5}


def _runner_tick_stamp(bridge, sample, now_mono, previous):
    """Return the next (connection, page_ms); caller holds bridge.lock."""
    connection = sample.get("connection")
    if not connection or connection != bridge.connection:
        return None
    sent = sample["page_ms"] + (now_mono - sample["mono"]) * 1000.0
    if previous is not None and previous[0] == connection and sent <= previous[1]:
        sent = previous[1] + 0.001
    return connection, sent


CHECK_LOCK_JS = (
    "() => document.pointerLockElement === "
    "document.querySelector('canvas#unity-canvas')"
)


def _is_locked(page):
    try:
        return bool(page.evaluate(CHECK_LOCK_JS))
    except Exception:
        return False


def _focus_canvas(page):
    """Keep document focus on the Unity canvas, never on outer HTML buttons."""
    try:
        page.evaluate("""() => {
          const c = document.querySelector('canvas#unity-canvas');
          if (!c) return;
          if (!window.__wbFocusGuardInstalled) {
            window.__wbFocusGuardInstalled = true;
            document.addEventListener('focusin', (e) => {
              const t = e && e.target;
              if (t && (t.tagName === 'BUTTON' || t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')) {
                try { t.blur(); } catch (err) {}
                try { c.focus({preventScroll: true}); } catch (err) {}
              }
            }, true);
          }
          c.setAttribute('tabindex', '0');
          const a = document.activeElement;
          if (a && a !== c && (a.tagName === 'BUTTON' || a.tagName === 'INPUT' || a.tagName === 'TEXTAREA')) {
            try { a.blur(); } catch (e) {}
          }
          c.focus({preventScroll: true});
        }""")
    except Exception:
        pass


_HOT_RELOADABLE = ("local_astar", "steering", "combat_motion", "target_motion")
_HOT_RESTART = ("policy", "agent", "jump_route", "ladder_route", "weapon_control")
_HOT_DIR = Path(__file__).resolve().parent
_HOT_EXPORTS = {"local_astar": "plan_local_path", "steering": "steer_step",
                "combat_motion": "allow_strafe", "target_motion": "intercept_velocity"}


def _hot_stamps():
    mtimes = {}
    for name in (*_HOT_RELOADABLE, *_HOT_RESTART):
        try:
            mtimes[name] = (_HOT_DIR / f"{name}.py").stat().st_mtime_ns
        except OSError:
            mtimes[name] = None
    return mtimes


def _maybe_hot_reload(bridge, hr_state, report, log=None):
    previous = hr_state["mtimes"]
    mtimes = _hot_stamps()
    if mtimes == previous:
        return
    changed = [name for name, stamp in mtimes.items() if stamp != previous[name]]
    restart = set(hr_state.get("restart_required", ()))
    restart.update(name for name in changed if name in _HOT_RESTART)
    pending = set(changed) | set(hr_state.get("pending", ()))
    reloadable = [name for name in _HOT_RELOADABLE if name in pending]
    rec = {"at": round(time.monotonic(), 2), "ok": [], "err": [],
           "restart_required": sorted(restart)}
    if restart:
        rec["deferred"] = reloadable
    else:
        # Prepare fresh namespaces so a bad edit or stale bytecode never
        # mutates the modules currently used by the running agent.
        modules = {}
        for name in reloadable:
            path = _HOT_DIR / f"{name}.py"
            try:
                spec = importlib.util.spec_from_file_location(f"{__package__}.{name}", path)
                module = importlib.util.module_from_spec(spec)
                exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
                if not callable(getattr(module, _HOT_EXPORTS[name], None)):
                    raise ValueError(f"Missing callable {_HOT_EXPORTS[name]}")
                modules[name] = module
            except Exception as exc:
                rec["err"].append(f"{name}:{type(exc).__name__}")
        with bridge.lock:
            if mtimes != _hot_stamps():
                return
            if not rec["err"]:
                package = sys.modules[__package__]
                for name, module in modules.items():
                    sys.modules[module.__name__] = module
                    setattr(package, name, module)
                rec["ok"] = list(modules)
    hr_state["mtimes"] = mtimes
    hr_state["pending"] = reloadable if rec["err"] else []
    hr_state["restart_required"] = rec["restart_required"]
    report["restart_required"] = rec["restart_required"]
    hr_log = report.setdefault("hot_reloads", [])
    hr_log.append(rec)
    if len(hr_log) > 200:
        del hr_log[:-200]
    if log is not None:
        log({"stage": "hot_reload", **rec})


def _recovery_hud(image, account, *, weapon=None):
    """Recognize the account HUD for a verified secondary rifle as well as AR."""
    from assist.respawn import _full_hud, health, visible, view, zero_health
    sniper = account and weapon == 6
    if not sniper and _full_hud(image):
        return True
    if not account:
        return False
    hp = health(image)
    if hp is None or not 0 < hp <= 375 or zero_health(image) or not visible(image):
        return False
    hud = view(image)
    if sniper:
        return hud.weapon == "sniper" and hud.sight == "hip"
    return hp < 375 and hud.weapon == "ar_rifle"


def _alive_epoch(page, bridge, *, account=False):
    """Positive HP can persist on the results screen after the round ends."""
    t, conn = _page_now(page)
    with bridge.lock:
        feed = bridge.agent.feed
        now = _clock_at_page(bridge, t, conn)
        state = feed.local_status(now) if now is not None else None
        if (state and state.hp > 0 and not feed.local_dead and
                feed.map_info is not None and feed.map_info.state == 2):
            return conn, feed.generation, getattr(state, "weapon", None) if account else None
    return None


def _speed_relock_ready(page, bridge, epoch=None):
    from assist.respawn import _FOCUSED_UNLOCKED
    alive = _alive_epoch(page, bridge)
    return (alive is not None and (epoch is None or alive[:2] == epoch)
            and page.evaluate(_FOCUSED_UNLOCKED))


def _menu_relock(page, bridge, report):
    """Verify the in-game menu twice before returning to play with M."""
    from assist.guest_sniper import menu_state
    from assist.respawn import _FOCUSED_UNLOCKED, _guest_player
    from .player_panel import align_items, guest_labels, play_footer
    account = bool(report.get("account_header_confirmed"))
    classic = bool(report.get("classic_autoplay") and report.get("display"))
    entry = {"outcome": "unavailable"}
    report.setdefault("menu_relocks", []).append(entry)
    alive_epoch = partial(_alive_epoch, page, bridge, account=account)

    try:
        epoch = alive_epoch()
        if epoch is None or not page.evaluate(_FOCUSED_UNLOCKED):
            return False
        entry["generation"] = epoch[1]
        entry["weapon"] = weapon = epoch[2]
        # The HUD verifier reads small health digits that JPEG can erase.
        frame = _grab(page, lossless=True, anchor="bottom")
        if not frame or _loading_splash(frame[0]) or _news(frame[0]):
            entry["outcome"] = "no_full_hud"
            return False
        already_open = not _recovery_hud(frame[0], account, weapon=weapon)
        if already_open:
            # A failed round trip can leave the panel open across respawns.
            # Do not toggle anything on a missing HUD alone.
            if not classic or report.get("pending_menu_connection") != epoch[0]:
                entry["outcome"] = "no_full_hud"
                return False
            entry["checking_open_panel"] = True
        if alive_epoch() != epoch or not page.evaluate(_FOCUSED_UNLOCKED):
            return False
        if not already_open:
            entry["attempted"] = True
            page.keyboard.press("m", delay=100)
            if classic:
                report["pending_menu_connection"] = epoch[0]
        # Wait for two matching frames. Opening the tab can take a frame
        # longer while the map or the respawn animation is still loading.
        seen, previous = 0, None
        for delay in ((0 if already_open else 350), 150, 150):
            page.wait_for_timeout(delay)
            frame = _grab(page, lossless=True, anchor="center")
            panel = None
            if frame and not _loading_splash(frame[0]) and not _news(frame[0]):
                # Registration alone is never permission to press M. Both
                # consecutive frames must still pass the profile's checks.
                def recognize(image):
                    if not account:
                        return "guest" if _guest_player(image) else None
                    name = menu_state(image)
                    if name == "player_ar_rifle" or (weapon == 6 and name == "player_sniper"):
                        return name
                    return None

                panel = recognize(frame[0])
                if not panel and report.get("display"):
                    aligned = align_items(frame[0], entry)
                    if aligned is not None:
                        panel = recognize(aligned)
                        if not panel and not account and guest_labels(aligned, entry):
                            panel = "guest"
                        if panel:
                            entry["aligned"] = True
                if not panel and classic and play_footer(frame[0], entry):
                    panel = "play_footer"
            seen = (seen + 1 if panel == previous else 1) if panel else 0
            previous = panel
            if seen == 2:
                break
        if seen < 2:
            entry["outcome"] = "no_full_hud" if already_open else "menu_not_seen"
            return False
        if alive_epoch() != epoch or not page.evaluate(_FOCUSED_UNLOCKED):
            entry["outcome"] = "changed"
            return False
        entry["attempted"] = True
        entry["panel"] = panel
        page.keyboard.press("m", delay=140)
        for delay in (80, 100, 170, 180, 220, 300):
            page.wait_for_timeout(delay)
            if _is_locked(page):
                if alive_epoch() != epoch:
                    entry["outcome"] = "changed"
                    return False
                entry["outcome"] = "locked"
                report.pop("pending_menu_connection", None)
                return True
        entry["outcome"] = "unlocked"
    except Exception as exc:
        entry["outcome"] = type(exc).__name__
    return False


def _flat_suffix(samples):
    """Exclude the healthy turn that preceded a freeze."""
    flat = []
    lo = hi = samples[-1][1]
    for row in reversed(samples):
        lo, hi = min(lo, row[1]), max(hi, row[1])
        if hi - lo > .8:
            break
        flat.append(row)
    return flat[::-1]


def _frozen_turn(samples):
    """Require a sustained command and fresh orientation reports in one life."""
    if len(samples) < 5:
        return False
    # A long stationary wait followed by the first large turn is normal.
    # Check that actual turn commands, not just camera reports, span time.
    commanded = [t for t, _, dx, _ in samples if dx]
    if len(commanded) < 3 or commanded[-1] - commanded[0] < .32 or not samples[-1][2]:
        return False
    duration = samples[-1][0] - samples[0][0]
    if duration < .46 or len({s[3] for s in samples}) < 3:
        return False
    threshold = 90 if duration >= .8 else 165
    return (abs(sum(s[2] for s in samples)) >= threshold and
            max(s[1] for s in samples) - min(s[1] for s in samples) <= .8)


def _turn_response_due(samples):
    """Only count turns the latest camera packet could already reflect."""
    # A 600 px turn is delivered over three steps 28 ms apart. Allow a
    # render frame too. Both the watcher and orientation use monotonic time.
    before = samples[-1][3] - .080
    sent = sum(abs(dx) for at, _, dx, _ in samples if at <= before)
    # At spawn the view can be completely frozen. Keep the early recovery
    # even with small corrections. With visible motion, require an earlier
    # turn budget comparable to the sustained 90 px threshold. The signed
    # total and the length of the turn are checked by _frozen_turn.
    still = all(yaw == samples[-1][1] for _, yaw, _, _ in samples)
    return sent >= (20 if still else 90)


def _next_after_press(now, scheduled, period, cooldown_ms):
    # At 16 Hz two ticks leave only 1 ms of slack on the 124 ms AR.
    # Shift the tick phase slightly, then recompute aim on every tick.
    # Never queue the shot or shorten the browser cooldown.
    slack = 2 * period - cooldown_ms / 1000
    if cooldown_ms and 0 <= slack < .015:
        return max(scheduled, now + period + .015 - slack)
    return scheduled


def _yaw_freeze_watch(page, bridge, yw, report, log):
    """Detect mouse-look freeze and recover via canvas focus or pointer relock."""
    from collections import deque
    from .model import wrap
    now_m = time.monotonic()
    if now_m < yw.get("next_check", 0.0):
        return
    yw["next_check"] = now_m + 0.065
    samples = yw.get("samples")
    if samples is None:
        samples = yw["samples"] = deque(maxlen=40)
    speed = yw.get("speed_autoplay", False)
    try:
        with bridge.lock:
            ag = bridge.agent
            watch_epoch = bridge.connection, ag.feed.generation
            if yw.get("sample_epoch") != watch_epoch:
                yw["sample_epoch"] = watch_epoch
                yw["failures"] = 0
                yw["menu_attempts"] = 0
                yw["next_menu_at"] = 0.0
                yw["last_rec"] = 0.0
                yw["retry_after_slot"] = False
                samples.clear()
            if speed and getattr(ag.feed.map_info, "state", None) != 2:
                samples.clear()
                return
            now_s = (ag._ms or 0) / 1000.0
            v = ag.feed.view(now_s)
            lp, seq, plan_ms = bridge.last_plan, bridge.plan_seq, bridge.last_plan_ms
            st = ag.feed.local_status(now_s)
            hp = None if st is None else st.hp
            reason_l = getattr(lp, "reason", None) if lp is not None else None
        yaw = None if v is None else v.yaw
        ldx = (lp.get("dx", 0) if isinstance(lp, dict) else getattr(lp, "dx", 0)) if lp is not None else 0
        dxp = ldx or 0
        if (yaw is None or getattr(lp, "action", None) == "wait"
                or reason_l in ("dead", "results", "manual", "unfocused", "no_control")
                or not hp or ag.feed.local_dead or now_s - v.orientation_time > .35):
            samples.clear()
            return
        if samples and now_m - samples[-1][0] > .3:
            samples.clear()
        if yw.get("last_seq") == seq:
            return
        yw["last_seq"] = seq
        samples.append((now_m, yaw, dxp, v.orientation_time))
        while samples and now_m - samples[0][0] > 1.2:
            samples.popleft()
        yw["calls"] = yw.get("calls", 0) + 1
        if samples:
            yw["max_cmd"] = max(yw.get("max_cmd", 0), abs(sum(s[2] for s in samples)))
            ys = [s[1] for s in samples if s[1] is not None]
            if len(ys) >= 5:
                yw["min_span"] = min(yw.get("min_span", 999.0), max(ys) - min(ys))
        watch_debug = report.setdefault("yaw_watch_dbg", {})
        watch_debug.update((k, yw.get(k)) for k in ("calls", "max_cmd", "min_span", "last_err"))
        # A failed relock releases all live inputs for several seconds.
        # Back off within the same life instead of repeatedly interrupting it.
        # A partial knife HUD after respawn is not a failed menu toggle.
        # Allow one earlier probe only after the server confirms the AR,
        # with a new frozen turn and no switch or reload in progress.
        slot_retry = (yw.get("retry_after_slot") and st.weapon == 0
                      and 0 <= now_s - st.at <= .35
                      and lp.action in ("navigate", "aim", "cover")
                      and reason_l != "slot_wait" and lp.slot is None and not lp.taps)
        cooldown = .6 if slot_retry else 1.6 * 2 ** min(4, yw.get("failures", 0))
        if now_m - yw.get("last_rec", 0.0) < cooldown:
            return
        flat = _flat_suffix(samples)
        if not _frozen_turn(flat):
            return
        if speed and not _turn_response_due(flat):
            watch_debug["turns_pending"] = watch_debug.get("turns_pending", 0) + 1
            return
        if not _is_locked(page):
            return
        if speed and not page.evaluate("() => document.hasFocus() && !document.hidden"):
            samples.clear()
            return
        cmd_sum = abs(sum(s[2] for s in flat))
        span_deg = max(s[1] for s in flat) - min(s[1] for s in flat)
        duration = now_m - flat[0][0]
        yw["last_rec"] = now_m
        samples.clear()
        entry = {"at": round(now_m, 2), "span_deg": round(span_deg, 3),
                 "generation": watch_epoch[1], "seq": seq, "plan_ms": plan_ms,
                 "cmd_sum": round(cmd_sum, 1), "window_s": round(duration, 3), "steps": []}
        if slot_retry:
            entry["retry_after_slot"] = True
        yw["retry_after_slot"] = False
        report.setdefault("yaw_recoveries", []).append(entry)
        if len(report["yaw_recoveries"]) > 40:
            del report["yaw_recoveries"][:-40]

        def read_yaw():
            try:
                with bridge.lock:
                    ag2 = bridge.agent
                    v2 = ag2.feed.view((ag2._ms or 0) / 1000.0)
                    return None if v2 is None else v2.yaw
            except Exception:
                return None

        def probe(label, fn):
            y0 = read_yaw()
            try:
                fn()
            except Exception as exc:
                entry["steps"].append({"label": label, "err": type(exc).__name__})
                return None
            for delay in (80, 80, 90):
                page.wait_for_timeout(delay)
                y1 = read_yaw()
                dy = None if (y0 is None or y1 is None) else round(wrap(y1 - y0), 3)
                if dy is not None and abs(dy) > .8 and _is_locked(page):
                    break
            entry["steps"].append({"label": label, "dyaw": dy,
                                   "elapsed_ms": round((time.monotonic() - now_m)*1000)})
            return dy

        def js_turn(px):
            page.evaluate("""(px) => {
              const c = document.querySelector('canvas#unity-canvas');
              if (c) for (let i = 0; i < 4; i++)
                c.dispatchEvent(new MouseEvent('mousemove', {bubbles:true, cancelable:true, view:window, movementX:px, movementY:0}));
            }""", px)

        def refocus():
            _focus_canvas(page)
            # Right-click activates ADS independently of the policy. Keep
            # the probe small and in the direction of the pending turn.
            js_turn(24 if dxp > 0 else -24)

        d_re = probe("refocus_js", refocus)
        with bridge.lock:
            if watch_epoch != (bridge.connection, ag.feed.generation) or ag.feed.local_dead:
                entry["resolved"] = "life_changed"
                return
        if d_re is not None and abs(d_re) > 0.8 and _is_locked(page):
            yw["failures"] = 0
            entry["resolved"] = "refocus_js"
            log({"stage": "yaw_recovered", "method": "refocus_js", "dyaw": d_re})
            return

        def full_relock():
            if speed and (not page.evaluate("() => document.hasFocus() && !document.hidden")
                          or getattr(ag.feed.map_info, "state", None) != 2):
                return
            try:
                page.evaluate("() => { try { document.exitPointerLock(); } catch (e) {} }")
            except Exception:
                pass
            page.wait_for_timeout(200)
            # A DOM pointer lock alone can leave Unity in menu mode after
            # death. Retry only after verified recovery or a skipped HUD probe.
            with bridge.lock:
                epoch = bridge.connection, ag.feed.generation
            restored = False
            if (ag.fire and epoch == watch_epoch and yw.get("menu_epoch") != epoch
                    and yw["menu_attempts"] < 2 and now_m >= yw["next_menu_at"]):
                restored = _menu_relock(page, bridge, report)
                entry["menu"] = report["menu_relocks"][-1]["outcome"]
                # Reading a partial HUD does not consume an actual menu attempt.
                if report["menu_relocks"][-1].get("attempted"):
                    yw["menu_attempts"] += 1
                    if not (report.get("classic_autoplay") and entry["menu"] == "menu_not_seen"):
                        yw["menu_epoch"] = epoch
            with bridge.lock:
                if watch_epoch != (bridge.connection, ag.feed.generation) or ag.feed.local_dead:
                    return
            if not restored:
                if speed and not _speed_relock_ready(page, bridge, watch_epoch):
                    return
                _try_pointer_lock(page, allow_keys=ag.fire,
                                  order=FIRE_LOCK_ORDER if ag.fire else ("middle", "right"))
            _focus_canvas(page)
            js_turn(24 if dxp > 0 else -24)

        with bridge.recovering_control():
            d_fr = probe("full_relock_js", full_relock)
        yw["last_rec"] = time.monotonic()
        with bridge.lock:
            same_life = (watch_epoch == (bridge.connection, ag.feed.generation)
                         and not ag.feed.local_dead)
        if d_fr is not None and abs(d_fr) > 0.8 and same_life and _is_locked(page):
            yw["failures"] = 0
            entry["resolved"] = "menu" if entry.get("menu") == "locked" else "full_relock_js"
            if entry["resolved"] == "menu":
                yw.pop("menu_epoch", None)
                yw["next_menu_at"] = time.monotonic() + 12
            log({"stage": "yaw_recovered", "method": entry["resolved"], "dyaw": d_fr})
        else:
            entry["resolved"] = "unresolved" if same_life else "life_changed"
            if same_life:
                failures = yw.get("failures", 0) + 1
                yw["failures"] = min(1, failures) if entry.get("menu") == "no_full_hud" else failures
                if (speed and report.get("account_header_confirmed") and failures == 1
                        and reason_l == "slot_wait" and st.weapon == 13
                        and entry.get("menu") == "no_full_hud"
                        and not report["menu_relocks"][-1].get("attempted")):
                    yw["retry_after_slot"] = True
            log({"stage": "yaw_recover_failed", "steps": entry["steps"], "menu": entry.get("menu"),
                 "panel": (report.get("menu_relocks") or [{}])[-1]})
    except Exception as exc:
        yw["last_err"] = f"{type(exc).__name__}:{exc}"



def _claim_server_pid(name):
    """Atomically claim a game server by live runner PID so parallel bots never collide."""
    if not name:
        return False
    cdir = "/tmp/opencode/lobby_claims"
    os.makedirs(cdir, exist_ok=True)
    path = os.path.join(cdir, f"{name}.pid")
    for _ in range(2):
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            try:
                with open(path) as fh:
                    pid = int(fh.read().strip() or "0")
            except Exception:
                return False
            if pid == os.getpid() and pid > 0:
                return True
            alive = False
            if pid > 0:
                try:
                    os.kill(pid, 0)
                    alive = True
                except OSError:
                    alive = False
            if not alive:
                try:
                    os.unlink(path)
                    continue
                except OSError:
                    return False
            return False
        try:
            with os.fdopen(fd, "w") as f:
                f.write(str(os.getpid()))
        except OSError:
            return False
        return True
    return False


def _release_server_pid(name):
    if not name:
        return
    try:
        path = os.path.join("/tmp/opencode/lobby_claims", f"{name}.pid")
        with open(path) as fh:
            pid = int(fh.read().strip() or "0")
        if pid == os.getpid():
            os.unlink(path)
    except Exception:
        pass


FIRE_LOCK_ORDER = ("canvas", "shift_canvas")


def _recover_pointer(page, bridge, report, failures, log):
    """Escalate repeated lost-lock failures independently of the frozen-yaw watch."""
    from assist.respawn import _FOCUSED_UNLOCKED
    if _is_locked(page):
        return "canvas"
    if not page.evaluate(_FOCUSED_UNLOCKED):
        return None
    method = _try_pointer_lock(page, allow_keys=True, order=FIRE_LOCK_ORDER)
    if method:
        return method
    if failures in (1, 4) and _menu_relock(page, bridge, report):
        return "menu"
    report["failed_lock_attempts"] = report.get("failed_lock_attempts", 0) + 1
    if failures < 3 or failures % 5 == 0:
        log({"stage": "pointer_retry", "attempt": failures + 1,
             "reason": page.evaluate("() => window.__wbLockError || 'no_lock'"),
             "panel": (report.get("menu_relocks") or [{}])[-1].get("outcome")})
    return None


def _try_pointer_lock(page, *, allow_keys, order=("middle", "right"), guard_focus=True):
    """Try trusted gestures in order and return the method that locked, if any."""
    if guard_focus:
        _focus_canvas(page)
    for method in order:
        try:
            if method == "keys":
                if not allow_keys:
                    continue
                for _ in range(2):
                    page.keyboard.down("h")
                    page.keyboard.down("w")
                    page.wait_for_timeout(900)
                    page.keyboard.up("w")
                    page.keyboard.up("h")
                    page.wait_for_timeout(300)
                    if _is_locked(page):
                        return "keys"
                    page.wait_for_timeout(250)
            elif method == "right":
                page.mouse.move(638, 360)
                page.mouse.down(button="right")
                page.wait_for_timeout(120)
                page.mouse.up(button="right")
                page.wait_for_timeout(500)
                _focus_canvas(page)
                if _is_locked(page):
                    return "right"
            elif method in ("canvas", "shift_canvas"):
                # Use the preceding trusted gesture. A middle click changes
                # weapons and a left click can discharge the selected weapon.
                if method == "shift_canvas" and not allow_keys:
                    continue
                page.evaluate("""onShift => {
                  const c = document.querySelector('canvas#unity-canvas');
                  const request = () => {
                    if (!c || document.pointerLockElement) return;
                    window.__wbLockError = null;
                    try {
                      const p = c.requestPointerLock();
                      if (p) p.catch(e => {window.__wbLockError = e.name;});
                    } catch (e) {window.__wbLockError = e.name;}
                  };
                  if (onShift) {
                    const activate = e => {
                      if (e.isTrusted && e.key === 'Shift' && document.hasFocus() && !document.hidden)
                        request();
                    };
                    window.addEventListener('keydown', activate, {once:true, capture:true});
                    setTimeout(() => window.removeEventListener('keydown', activate, true), 400);
                  } else {
                    request();
                  }
                }""", method == "shift_canvas")
                if method == "shift_canvas":
                    page.keyboard.press("Shift")
                page.wait_for_timeout(150)
                if _is_locked(page):
                    return method
            elif method == "middle":
                page.mouse.move(638, 360)
                page.mouse.down(button="middle")
                page.wait_for_timeout(120)
                page.mouse.up(button="middle")
                page.wait_for_timeout(500)
                if _is_locked(page):
                    return "middle"
        except Exception:
            continue
    return None


def _select_goal(nav, pos, yaw, distance, min_distance=0.0, *, prefer_walk=False,
                 failed_goal=None):
    """Pick a reachable objective node; None means the raw position has no path.

    The start node must be validated by ``Navigator.near`` (which checks a
    clear swept path from the player).  A raw ``snap`` or a ring probe can lie
    behind a wall and used to produce a goal that ``Runtime`` could never
    reach, so no goal is better than an unreachable one.  ``min_distance``
    rejects candidates inside the controller's arrival radius (used when a
    patrol replacement would otherwise report ``arrived`` immediately).
    """
    from collections import deque
    from .geometry import point as _point
    from .model import forward as _forward

    node = nav.near(pos)
    if node is None:
        return None, None
    offsets = (0, 45, -45, 90, -90, 135, -135, 180,
               22, -22, 67, -67, 112, -112, 157, -157)
    candidates = []
    seen_targets = {node, failed_goal}
    for target_dist in dict.fromkeys((distance, 4.0, 3.0, 2.0, 1.0)):
        if target_dist > distance + 1e-9:
            continue
        for offset in offsets:
            fx, _, fz = _forward(yaw + offset, 0.0)
            cand = _point((node[0] + fx * target_dist,
                           node[1], node[2] + fz * target_dist))
            target = nav.snap(cand)
            if target is None or target in seen_targets:
                continue
            seen_targets.add(target)
            if min_distance > 0 and math.dist(pos, target) <= min_distance:
                continue
            if prefer_walk:
                # The local controller may time out on an A* detour that
                # looked reachable to the global planner. Try clear lanes first.
                if nav.can_walk_direct(pos, target):
                    return target, node
                candidates.append(target)
                continue
            if nav.plan(node, target, (), exposure_weight=0,
                        fast=True) is None:
                continue
            return target, node
    deadline = time.monotonic() + 0.1
    for target in candidates:
        if time.monotonic() >= deadline:
            break
        if nav.plan(node, target, (), exposure_weight=0, fast=True, deadline=deadline):
            return target, node
    # Small disconnected collision islands may have no node at a ring offset:
    # walk the reachable local component instead.
    seen = {node}
    queue = deque([node])
    best = None
    while queue and len(seen) < 256 and (not prefer_walk or time.monotonic() < deadline):
        cur = queue.popleft()
        d2 = sum((a - b) ** 2 for a, b in zip(cur, node))
        if cur != failed_goal and 0 < d2 <= distance ** 2:
            if min_distance <= 0 or math.dist(pos, cur) > min_distance:
                if best is None or d2 > best[0]:
                    best = (d2, cur)
        for nxt, _ in nav.neighbors(cur):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return (None if best is None else best[1]), node


def _objective_refresh_reason(*, respawned, status, has_goal, seq,
                              patrol=False, absorbed=False, action="navigate",
                              world_changed=False, goal_current=True):
    """Return why the runner should select a new objective, or None.

    ``goal_current`` is false when the tick snapshot was produced for a
    previous goal/plan epoch (for example after a new goal was installed).
    Its ``arrived``/``no_route`` status must not be attributed to the new
    goal.  ``absorbed`` is retained for callers/tests that explicitly consume
    one arrival status.  ``no_route`` and ``arrived`` only apply to explicit
    navigation plans, never cover/wait.
    """
    if respawned:
        return "respawn"
    if world_changed:
        return "world"
    if not goal_current:
        action, status = None, None
    if (action == "navigate" and has_goal
            and status == "no_route"):
        return "no_route"
    if not has_goal and seq > 0:
        return "retry"
    if (patrol and action == "navigate" and has_goal
            and status == "arrived" and not absorbed):
        return "arrived"
    return None


def _objective_status_current(tick_snapshot, objective_state):
    """Whether a tick's plan status belongs to the currently installed goal."""
    return (tick_snapshot.get("goal_id") == objective_state.get("goal_id")
            and tick_snapshot.get("generation") == objective_state.get("generation"))


def _update_arrival_evidence(feed, pending, report, now):
    """Allow delayed server positions to corroborate a client arrival."""
    for at, row in tuple(pending):
        if row["generation"] != feed.generation:
            pending.remove((at, row))
            continue
        distance = feed.closest_server_distance(row["goal"], at - 0.2, min(now, at + 0.5))
        if distance is not None:
            row["server_min_distance"] = round(distance, 3)
            if distance <= report["arrival_radius"] and not row["server_confirmed"]:
                row["server_confirmed"] = True
                report["server_confirmed_goals"] += 1
        if now >= at + 0.5:
            pending.remove((at, row))


def _new_respawn_state():
    """Monotonic respawn notification state (sequence + acknowledged seq)."""
    return {"seq": 0, "acked": 0, "generation": None}


def _note_respawn(respawn_state, *, world_reset, prev_reason, prev_dead,
                  generation):
    """Record a respawn only for a confirmed world-generation transition.

    A plan leaving ``wait/dead`` because a HUD zero expired or the actor
    status aged out within the same generation is not a respawn.
    """
    if not world_reset:
        return False
    if prev_reason != "dead" and not prev_dead:
        return False
    respawn_state["seq"] = respawn_state.get("seq", 0) + 1
    respawn_state["generation"] = generation
    return True


def _respawn_pending(respawn_state):
    return respawn_state.get("seq", 0) > respawn_state.get("acked", 0)


def _ack_respawn(respawn_state, *, observed_seq, committed_generation):
    """Consume one specific respawn notification after its goal commit.

    A newer notification (different sequence) stays pending, and a commit for
    an older generation than the notification cannot acknowledge it.
    """
    if observed_seq is None:
        return False
    if respawn_state.get("seq") != observed_seq:
        return False
    if respawn_state.get("acked", 0) >= observed_seq:
        return False
    event_generation = respawn_state.get("generation")
    if event_generation is None:
        return False
    if committed_generation < event_generation:
        return False
    respawn_state["acked"] = observed_seq
    return True


def _objective_refresh_delay(bridge, committed, lock, objective_state,
                             respawn_state, *, observed_seq):
    """Acknowledge and back off once the refresh installs a current goal."""
    if committed is None:
        return 0.25
    goal_id, generation = committed
    with bridge.lock:
        if bridge.agent.feed.generation != generation:
            return 0.25
        with lock:
            if (goal_id is None or objective_state["goal"] is None
                    or objective_state["goal_id"] != goal_id):
                return 0.25
            if observed_seq is not None or _respawn_pending(respawn_state):
                if not _ack_respawn(respawn_state, observed_seq=observed_seq,
                                    committed_generation=generation):
                    return 0.25
    return 2.0


def _objective_snapshot(bridge, page_ms=None, *, connection=None):
    """Read nav, view and world epoch atomically under the bridge lock."""
    with bridge.lock:
        feed = bridge.agent.feed
        nav = getattr(bridge.agent, "nav", None)
        view = None
        if (page_ms is not None and bridge.offset is not None
                and (connection is None or connection == bridge.connection)):
            view = feed.view(bridge._clock(page_ms))
        return bridge.connection, feed.generation, nav, view


def _commit_objective(bridge, lock, objective_state, *, connection, generation,
                      nav, goal, base_node):
    """Install ``goal`` only if its world epoch is still current.

    Searches run outside ``bridge.lock``; a respawn/map/connection reset may
    happen before the commit.  Checking the captured connection/generation
    (and cached navigator) under the lock prevents an old goal from being
    written back after the reset cleared it.  Returns
    ``(goal_id, committed_generation)`` or None.
    """
    with bridge.lock:
        feed = bridge.agent.feed
        if bridge.connection != connection or feed.generation != generation:
            return None
        if getattr(bridge.agent, "nav", None) is not nav:
            return None
        bridge.agent.set_objective(goal)
        with lock:
            objective_state["goal"] = goal
            objective_state["base"] = base_node
            objective_state["generation"] = generation
            objective_state["goal_id"] = objective_state.get("goal_id", 0) + 1
            return objective_state["goal_id"], generation


def _refresh_objective(page, bridge, lock, objective_state, report, log,
                       distance, reason, *, wait_s=0.0,
                       expected_generation=None):
    """Select and atomically commit a goal for the current world."""
    if distance is None:
        return None
    with lock:
        objective_state["attempts"] += 1
        failed_goal = objective_state.get("goal") if reason == "no_route" else None
    deadline = time.monotonic() + max(0.0, wait_s)
    while True:
        try:
            page_ms, sampled_connection = _page_now(page)
        except Exception:
            page_ms, sampled_connection = None, 0
        snapshot = _objective_snapshot(
            bridge, page_ms, connection=sampled_connection)
        if snapshot[3] is not None or time.monotonic() >= deadline:
            break
        page.wait_for_timeout(150)
    connection, generation, nav, v = snapshot
    if (expected_generation is not None
            and generation != expected_generation):
        log({"stage": "objective_stale", "reason": reason,
             "expected_generation": expected_generation,
             "generation": generation})
        return None
    goal = None
    base_node = None
    if nav is not None and v is not None:
        try:
            min_distance = (bridge.agent.config.arrival_radius
                            if bridge.agent.steer_fallback_enabled
                            else LIVE_CONTROLLER_TOLERANCE)
            goal, base_node = _select_goal(
                nav, v.pos, v.yaw, distance,
                min_distance=min_distance, prefer_walk=bridge.agent.config.route_only,
                failed_goal=failed_goal)
        except Exception:
            goal, base_node = None, None
    committed = _commit_objective(
        bridge, lock, objective_state,
        connection=connection, generation=generation,
        nav=nav, goal=goal, base_node=base_node)
    if committed is None:
        log({"stage": "objective_stale", "reason": reason,
             "expected_generation": expected_generation,
             "generation": generation})
        return None
    committed_id, committed_gen = committed
    with lock:
        attempts = objective_state["attempts"]
    report["objective"] = {
        "distance": distance,
        "start_node": (None if base_node is None else
                       [round(x, 3) for x in base_node]),
        "goal": None if goal is None else [round(x, 3) for x in goal],
        "nav": nav is not None,
        "attempts": attempts,
        "reason": reason,
        "generation": committed_gen,
        "goal_id": committed_id,
    }
    entry = {
        "at_tick": report["ticks"], "reason": reason,
        "start_node": report["objective"]["start_node"],
        "goal": report["objective"]["goal"],
        "generation": committed_gen,
        "goal_id": committed_id,
    }
    history = report.setdefault("objective_history", [])
    if len(history) < 32:
        history.append(entry)
    log({"stage": "objective", "present": goal is not None,
         "reason": reason,
         "start_node": None if base_node is None else list(base_node),
         "goal": None if goal is None else list(goal)})
    return committed_id if goal is not None else None, committed_gen


def _guard_tick_goal(bridge, objective_state, lock, *, last_world_gen,
                     explicit_objective):
    """Validate a runner-owned goal before a tick; caller holds bridge.lock.

    Returns ``(last_world_gen, world_reset, planned_goal_id)``.  A goal
    stamped with any generation other than the current feed generation is
    cleared before the tick, including on the very first tick.  An explicit
    objective is also cleared on any world reset so the tick cannot publish
    movement toward the previous life's goal.
    """
    feed = bridge.agent.feed
    world_gen = feed.generation
    if last_world_gen is None:
        last_world_gen = world_gen
        world_reset = False
    elif world_gen != last_world_gen:
        last_world_gen = world_gen
        world_reset = True
    else:
        world_reset = False
    with lock:
        goal = objective_state.get("goal")
        goal_gen = objective_state.get("generation")
        goal_id = objective_state.get("goal_id", 0)
    invalid = goal is not None and goal_gen != world_gen
    if invalid:
        with lock:
            objective_state["goal"] = None
            objective_state["base"] = None
            objective_state["goal_id"] = objective_state.get("goal_id", 0) + 1
            planned_goal_id = objective_state["goal_id"]
        bridge.agent.set_objective(None)
        world_reset = True
    else:
        planned_goal_id = goal_id
    if world_reset and explicit_objective:
        bridge.agent.set_objective(None)
    return last_world_gen, world_reset, planned_goal_id


def _fullscreen_window(page, session):
    """Prefer native fullscreen. A desktop may restore the old window placement."""
    page.wait_for_timeout(300)
    window = session.send("Browser.getWindowForTarget")
    if window["bounds"]["windowState"] != "fullscreen":
        def resize(state):
            session.send("Browser.setWindowBounds", {
                "windowId": window["windowId"], "bounds": {"windowState": state}})
            page.wait_for_timeout(250)
        if window["bounds"]["windowState"] != "normal":
            resize("normal")
        resize("fullscreen")


def _fit_game(page, session, render_width=None):
    """Check the rendered game as well as the surrounding browser window."""
    scale = 1.
    if render_width:
        width, height = page.evaluate("() => [innerWidth, innerHeight]")
        if render_width < width:
            # Unity resizes its drawing buffer to the viewport. Keep the
            # compositor surface at the original fullscreen size.
            scale = width / render_width
            session.send("Emulation.setDeviceMetricsOverride", {
                "width": render_width, "height": round(height / scale),
                "deviceScaleFactor": 1, "mobile": False, "scale": scale,
                "dontSetVisibleSize": True})
            page._wb_render_scale = scale
            page.wait_for_timeout(500)
    size = page.evaluate("""() => {
      const c = document.querySelector('#unity-canvas');
      if (!c) return null;
      const box = c.getBoundingClientRect();
      if (Math.abs(box.width-innerWidth)>1 || Math.abs(box.height-innerHeight)>1 ||
          Math.abs(box.left)>1 || Math.abs(box.top)>1) {
        const style = document.createElement('style');
        style.textContent = 'canvas#unity-canvas { position:fixed !important; inset:0 !important;' +
          'width:100vw !important; height:100vh !important;' +
          'max-width:none !important; max-height:none !important; margin:0 !important;' +
          'transform:none !important; }';
        document.head.appendChild(style);
        window.dispatchEvent(new Event('resize'));
      }
      const rect = c.getBoundingClientRect();
      return {screen:[screen.width, screen.height], viewport:[innerWidth, innerHeight],
              canvas:[Math.round(rect.width), Math.round(rect.height)], buffer:[c.width, c.height]};
    }""")
    if size:
        size["scale"] = scale
        size["presented"] = [round(x * scale) for x in size["canvas"]]
    return size


def _init_script(port, key, apply, plan_age_ms, *, stream_plans=False, manual_assist=False):
    config = {
        "url": f"http://127.0.0.1:{port}/world",
        "key": key,
        "apply": apply,
        "streamPlans": stream_plans,
        "manualAssist": manual_assist,
        "requirePointerLock": True,
        "maxPlanAgeMs": plan_age_ms,
        "holdLeaseMs": max(450, plan_age_ms),
        "respawnMode": "runner_click",
    }
    client_js = Path(__file__).with_name("world_client.js").read_text()
    return (
        "(() => {\n"
        "  if (window.top !== window) return;\n"
        "  const host = location.hostname;\n"
        "  if (location.protocol !== 'https:' ||\n"
        "      (host !== 'warbrokers.io' && host !== 'www.warbrokers.io')) return;\n"
        "  window.__WB3D = " + json.dumps(config) + ";\n"
        + client_js + "\n})();\n"
    )


class _CombatLog:
    def __init__(self):
        self.events = deque(maxlen=2048)
        self.kills_history = deque(maxlen=200)
        self.kills = None
        self._kills_connection = None
        self.deaths = 0
        self._dead_epoch = None
        self._target_epoch = None
        self._target_hp = {}

    def observe(self, feed, now, connection, plan=None):
        event = {"at": round(now, 6), "connection": connection,
                 "generation": feed.generation}
        status = getattr(feed, "local_status", None)
        kills = getattr(status(now), "kills", None) if callable(status) else None
        previous = self.kills if connection == self._kills_connection else None
        if type(kills) is int and kills != previous:
            self.kills = kills
            self._kills_connection = connection
            self.kills_history.append({**event, "kills": kills, "previous": previous})
            if previous is not None and kills > previous:
                self.events.append({**event, "kind": "local_kills", "kills": kills,
                                    "delta": kills - previous})

        epoch = connection, feed.generation
        if getattr(feed, "local_dead", False) is True and self._dead_epoch != epoch:
            self.deaths += 1
            self._dead_epoch = epoch
            self.events.append({**event, "kind": "local_death"})
        if epoch != self._target_epoch:
            self._target_hp.clear()
            self._target_epoch = epoch
        if plan is not None:
            uid = plan.get("target")
            if type(uid) is int:
                self._target_hp.setdefault(uid, None)
            if plan["action"] == "fire":
                self.events.append({**event, "at": plan["at"], "kind": "fire",
                                    "dx": plan["dx"], "dy": plan["dy"],
                                    "press_ms": plan["press_ms"], "target": uid})

        actor_infos = getattr(feed, "actor_infos", None)
        if self._target_hp and callable(actor_infos):
            for actor in actor_infos(now):
                uid, hp = actor.uid, actor.hp
                if uid in self._target_hp and type(hp) is int:
                    previous_hp = self._target_hp[uid]
                    self._target_hp[uid] = hp
                    if previous_hp is not None and hp != previous_hp:
                        self.events.append({**event, "kind": "target_hp", "target": uid,
                                            "hp": hp, "previous": previous_hp})

    def report(self):
        return {"local_kills": self.kills, "local_deaths": self.deaths,
                "local_kills_history": list(self.kills_history),
                "combat_events": list(self.events)}


def _write_report(path, data):
    """Publish one complete JSON object, even if a run is stopped mid-write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class _RunProgress:
    """Phase deadlines and checkpoints reflect progress on the browser thread."""

    def __init__(self, report, out):
        self.report = report
        self.partial = None if out is None else out.with_name(out.name + ".partial")
        self.started = self.phase_started = time.monotonic()
        self.phase = None
        self.next_pulse = self.started
        report.update(status="running", phases=[])

    def enter(self, phase, *, emit=True):
        now = time.monotonic()
        if self.phase is not None:
            self.report["phases"][-1]["duration_s"] = round(now - self.phase_started, 3)
        self.phase = phase
        self.phase_started = now
        self.report["phase"] = phase
        self.report["phases"].append({"name": phase, "at_s": round(now - self.started, 3)})
        self.next_pulse = now
        if emit:
            self.pulse()

    def pulse(self, *, checkpoint=True):
        now = time.monotonic()
        if now < self.next_pulse:
            return
        self.next_pulse = now + 5.0
        event = {"stage": "progress", "phase": self.phase,
                 "elapsed_s": round(now - self.started, 3),
                 "phase_s": round(now - self.phase_started, 3),
                 "ticks": self.report["ticks"], "tick_errors": self.report["tick_errors"]}
        for key in ("account_header_confirmed", "account_name_confirmed", "playlist_selected"):
            if key in self.report:
                event[key] = self.report[key]
        if self.report.get("match_progress"):
            event["match"] = self.report["match_progress"]
        if "map_ready" in self.report:
            event["map_ready"] = self.report["map_ready"]
            event["goals_reached"] = self.report.get("goals_reached", 0)
        print(json.dumps({"event": event}), file=sys.stderr, flush=True)
        if checkpoint and self.partial is not None:
            try:
                _write_report(self.partial, {
                    **event, "status": self.report["status"],
                    "phases": self.report["phases"], "error": self.report["error"],
                    "error_detail": self.report.get("error_detail"),
                })
            except OSError as exc:
                self.report.setdefault("checkpoint_error", error_detail(exc))


def _latency_stats(values):
    data = sorted(values)
    n = len(data)
    if not n:
        return {"n": 0}
    return {"n": n, "median": round(data[n // 2], 1),
            "p95": round(data[math.ceil(0.95 * n) - 1], 1),
            "p99": round(data[math.ceil(0.99 * n) - 1], 1), "max": round(data[-1], 1)}


def _traceback_locations(exc):
    frames = traceback.extract_tb(exc.__traceback__)[-8:]
    return [f"{Path(frame.filename).name}:{frame.lineno} {frame.name}" for frame in frames]


class _Terminated(KeyboardInterrupt):
    """Complete cleanup and a failure report when the CLI receives SIGTERM."""


def _on_terminate(signum, _frame):
    raise _Terminated(signal.Signals(signum).name)


def run(args):
    manual_assist = getattr(args, "manual_assist", False)
    autoplay = bool(args.auto_navigate and args.fire and not manual_assist
                    and args.objective_distance is None)
    classic_autoplay = autoplay and args.playlist == "classic"
    speed_autoplay = autoplay and args.playlist == "speed"
    fullscreen = getattr(args, "fullscreen", False)
    feed_window = (args.feed_window if args.feed_window is not None
                   else (2.0 if args.mode == "observe" else
                         1.5 if args.mode == "move" else 0.9))
    plan_age_ms = (args.plan_age_ms if args.plan_age_ms is not None
                   else (400 if args.mode == "fire" else 1200))
    route_only = args.mode == "move" and args.auto_navigate and args.objective_distance is not None
    config = LiveConfig(auto_chase=args.objective_distance is None and not manual_assist,
                        manual_assist=manual_assist,
                        speed_autoplay=speed_autoplay,
                        route_only=route_only,
                        route_jumps=getattr(args, "route_jumps", "auto"),
                        arrival_radius=min(LOCAL_ROUTE_RADIUS, args.objective_distance / 2)
                        if args.objective_distance is not None else LOCAL_ROUTE_RADIUS,
                        assume_unprotected=bool(args.assume_unprotected),
                        track_window=(0.5 if args.mode == "fire" else feed_window), camera_window=(0.35 if args.mode == "fire" else feed_window))
    if args.auto_navigate:
        config = replace(config, max_turn_deg=28., turn_gain=.85, turn_deadband_deg=1.)
    if args.fire and hasattr(config, "enable_calibrated_weapon"):
        config = replace(config, enable_calibrated_weapon=True,
                         tactical_reload=not manual_assist and not getattr(args, "weapon_check", False))
    feed = WorldFeed(window=feed_window, actor_window=max(2.5, feed_window),
                     orientation_window=feed_window)
    agent_type = WeaponCheckAgent if getattr(args, "weapon_check", False) else LiveAgent
    agent = agent_type(fire=bool(args.fire), auto_navigate=bool(args.auto_navigate),
                      config=config, feed=feed, scan=bool(args.scan))
    agent.steer_fallback_enabled = True
    agent.gain_adapt_enabled = True
    options = getattr(agent, "policy_options", None)
    if isinstance(options, dict):
        options.update(assume_ready_when_clear=True, combat_strafe=not manual_assist,
                       pre_aim_juke=not manual_assist, threat_base_angle=1.6, threat_max_angle=3.5,
                       retreat_hp=0 if manual_assist else 90, adaptive_combat=bool(args.fire), auto_fire=bool(args.fire),
                       allow_network_fire=bool(args.fire), prefer_network_targets=False, aim_loop_gain=0.56 if args.fire else 0.85,
                       fine_aim_gain=0.42 if args.fire else 0.62, aim_radius_floor=0.46,
                       classic_autoplay=classic_autoplay,
                       sniper_min_dist=60.0, sniper_engage_max_dist=320.0 if classic_autoplay else 185.0,
                       aim_max_px=600, aim_settle_s=0.0, fire_tolerance_px=4.5,
                       body_target_height=2.25, prefer_head=True,
                       net_engage_max_dist=185.0 if classic_autoplay else 135.0,
                       knife_enabled=bool(args.fire) and not manual_assist, knife_reach=2.8,
                       knife_approach_reach=4.8, knife_head_height=2.2,
                       ads_enabled=True,
                       spawn_protection_s=10.5, allow_unprotected_by_time=bool(
                           getattr(config, "assume_unprotected", False)
                           or getattr(args, "unprotected_by_time", False)))
    bridge = WorldBridge(agent, mode=args.mode)
    bridge.require_live_stream = bool(getattr(args, "stop_at_results", False))
    with_marks = args.marks and not args.no_vision
    guided = with_marks and getattr(args, "guided", True)
    mark_every = getattr(args, "guided_every", 0.25) if guided else args.mark_every
    guided_max_targets = getattr(args, "guided_max_targets", 6)
    strict_protection = getattr(args, "guided_strict_protection", False)

    report = {
        "mode": args.mode, "fire": agent.fire, "auto_navigate": agent.auto_navigate,
        "classic_autoplay": classic_autoplay,
        "scan": agent.scan, "patrol": bool(args.patrol),
        "route_only": route_only, "arrival_radius": config.arrival_radius,
        "goals_reached": 0, "server_confirmed_goals": 0, "arrivals": [],
        "vision": not args.no_vision, "seconds": args.seconds,
        "guided": guided, "tactical": False,
        "ready_seconds": None, "ticks": 0, "tick_errors": 0, "valid_ticks": 0,
        "plans": {}, "plan_reasons": {}, "plan_statuses": {},
        "captures": 0, "hud_captures": 0,
        "full_captures": 0, "capture_retries": 0, "full_black": 0,
        "capture_draw_ms": [], "capture_jpeg_ms": [],
        "hud_draw_ms": [], "hud_jpeg_ms": [], "hud_wait_ms": [], "hud_interval_ms": [],
        "full_wait_ms": [], "vision_runs": 0, "vision_total_ms": [],
        "vision_detect_ms": [], "vision_marks": 0, "vision_players": 0,
        "vision_players_vetoed": 0, "vision_protected_marks": 0,
        "vision_unprotected_marks": 0, "vision_mark_stats": {},
        "vision_marks_skipped": {}, "vision_errors": {},
        "guided_frames": 0, "guided_marks": 0,
        "guided_protected_true": 0, "guided_protected_false": 0,
        "vision_paths": {},
        "hud": {"hp": None, "ammo": None, "capacity": None, "weapon": {},
                "sight": {}, "zero_hp": False, "reloading": None},
        "hud_reads": {"hp": 0, "ammo": 0, "capacity": 0, "weapon": 0,
                      "sight": 0},
        "hud_reloading": {"true": 0, "false": 0, "none": 0},
        "lifecycle": [],
        "objective_history": [],
        "world_resets": 0,
        "pointer_lock_reacquires": 0, "pointer_lock_losses": 0,
        "local_sources": {"both": 0, "view": 0, "entity": 0, "none": 0},
        "marks_sent": 0, "marks_dropped_local": 0,
        "mark_contexts": 0, "mark_context_skipped": 0,
        "vision_mark_assoc": 0, "vision_mark_unassociated": 0,
        "mark_result_age_ms": [],
        "mark_events": [], "error": None,
    }
    out = None if args.out is None else Path(args.out)
    ladder_probe = out.with_name("check-ladders.once") if out is not None else None
    if (args.playlist == "speed" and args.auto_navigate and args.fire
            and ladder_probe is not None and ladder_probe.is_file()):
        agent.check_ladder = True
        report["ladder_check"] = "pending"
    if getattr(args, "check_jumps", False):
        from .jump_check import JumpCheck
        agent.jump_check = JumpCheck()
        report["jump_check"] = agent.jump_check.report
    progress = _RunProgress(report, out)
    combat_log = _CombatLog()
    aim_log = AimLog() if args.fire and not isinstance(agent, WeaponCheckAgent) else None

    def log(message):
        if args.verbose:
            print(json.dumps({"event": message}), file=sys.stderr, flush=True)

    tactical = getattr(args, "tactical", None)
    if tactical is None:
        tactical = agent.auto_navigate and args.objective_distance is None
    planner = None
    if tactical:
        try:
            from .tactics import TacticalPlanner

            if hasattr(agent, "tactical_objective_fn"):
                planner = TacticalPlanner()
                agent.tactical_objective_fn = planner.live_objective
                report["tactical"] = True
        except Exception as exc:
            report["tactical_error"] = f"{type(exc).__name__}: {exc}"

    def update_tactical_stats():
        stats = getattr(planner, "stats", None)
        if stats is not None:
            try:
                report["tactical_stats"] = stats() if callable(stats) else dict(stats)
            except Exception as exc:
                report["tactical_stats_error"] = type(exc).__name__

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="world-vision")
    hud_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="world-hud")
    warmup = None
    pending = None
    pending_epoch = None
    pending_hud = None
    pending_hud_epoch = None
    last_vision_meta = None
    state_lock = threading.Lock()
    # Each field carries its own capture timestamp so a partial HUD update
    # cannot make unrelated older facts (or a server death) look fresh.
    facts_state = {"hud": {}, "full": {}}
    clock_state = {}
    stop_tick = threading.Event()
    tick_thread = None
    tick_lock = threading.Lock()
    tick_state = {"action": None, "reason": None, "status": None, "seq": 0,
                  "generation": None, "goal_id": 0}
    respawn_state = _new_respawn_state()
    objective_state = {"goal": None, "base": None, "attempts": 0,
                       "generation": None, "goal_id": 0}
    reload_state = {"last": "unset"}
    server = None
    thread = None
    profile = None
    profile_directory = None
    server_name = None
    claimed_servers = set()
    interrupted = False
    runner_timing = {name: deque(maxlen=4096) for name in ("lock_wait", "tick")}

    def record_event(kind, **fields):
        with tick_lock:
            events = report.setdefault("lifecycle", [])
            if len(events) < 240:
                events.append({"kind": kind, **fields})

    def anchor(sample):
        nonlocal clock_state
        with state_lock:
            clock_state = sample

    def cleanup(operation, label):
        try:
            operation()
        except Exception as exc:
            report.setdefault("cleanup_errors", []).append({"resource": label, **error_detail(exc)})

    def tick_loop():
        pending_arrivals = []
        period = 1.0 / args.tick_hz
        next_at = time.monotonic()
        last_tick = None
        prev_reason = None
        prev_dead_latch = False
        prev_map = None
        last_world_gen = None
        turn_until = jump_until = last_server_at = last_ladder_at = -1.
        while not stop_tick.is_set():
            now_mono = time.monotonic()
            if now_mono < next_at:
                stop_tick.wait(min(next_at - now_mono, 0.05))
                continue
            next_at = max(next_at + period, now_mono + 0.01)
            tick_started = time.perf_counter()
            tick_line = None
            try:
                with state_lock:
                    sample = clock_state
                    hud = dict(facts_state["hud"])
                    full = dict(facts_state["full"])
                lock_started = time.perf_counter()
                with bridge.lock:
                    runner_timing["lock_wait"].append((time.perf_counter() - lock_started) * 1000)
                    stamp = _runner_tick_stamp(bridge, sample, now_mono, last_tick)
                    if stamp is None:
                        continue
                    conn, sent = stamp
                    last_tick = stamp
                    feed = bridge.agent.feed
                    epoch = (conn, feed.generation)
                    mark_limit_ms = bridge.agent.config.mark_window * 1000.0
                    facts = _fresh_facts(full, hud, epoch, sent,
                                         mark_max_age_ms=mark_limit_ms, meta_max_age_ms=350)
                    if "local_hp" in facts:
                        facts["local_hp_generation"] = epoch[1]
                    marks = []
                    for mark in facts.get("marks", ()):
                        age = sent - mark["at_ms"]
                        if 0 <= age <= mark_limit_ms:
                            marks.append(mark)
                        elif age > mark_limit_ms:
                            report["marks_dropped_local"] += 1
                    if "marks" in facts or marks:
                        facts["marks"] = marks
                    facts.pop("zero_hp", None)
                    report["marks_sent"] += len(marks)
                    now_s = bridge._clock(sent)
                    view_ok = (feed._local_view is not None and
                               feed._fresh(feed._local_view.at, now_s, feed.window))
                    entity_ok = (feed._local_entity is not None and
                                 feed._fresh(feed._local_entity.at, now_s, feed.window))
                    src = ("both" if view_ok and entity_ok else
                           "view" if view_ok else
                           "entity" if entity_ok else "none")
                    report["local_sources"][src] += 1
                    generation_reset = (
                        last_world_gen is not None
                        and feed.generation != last_world_gen)
                    last_world_gen, world_reset, planned_goal_id = (
                        _guard_tick_goal(
                            bridge, objective_state, tick_lock,
                            last_world_gen=last_world_gen,
                            explicit_objective=(
                                args.objective_distance is not None)))
                    if world_reset:
                        report["world_resets"] += 1
                        record_event(
                            "world_reset", at=round(sent, 1),
                            generation=feed.generation,
                            goal_id=planned_goal_id)
                    result = bridge.tick(
                        connection=conn, stream_epoch=conn, sent_ms=sent, facts=facts,
                        recv=time.monotonic())
                    report["ticks"] += 1
                    plan = result["plan"]
                    if not result["stale"] and not plan["reason"].startswith("error:"):
                        report["valid_ticks"] += 1
                    if not result["stale"] and plan["action"] == "fire" and not plan.get("sustain"):
                        next_at = _next_after_press(now_mono, next_at, period, plan.get("cooldown_ms", 0))
                    combat_log.observe(feed, now_s, conn,
                                       None if result["stale"] else plan)
                    if aim_log is not None:
                        aim_log.observe(bridge.agent, result, sent, conn)
                    report["plans"][plan["action"]] = (
                        report["plans"].get(plan["action"], 0) + 1)
                    report["plan_reasons"][plan["reason"]] = (
                        report["plan_reasons"].get(plan["reason"], 0) + 1)
                    report["plan_statuses"][str(plan["status"])] = (
                        report["plan_statuses"].get(str(plan["status"]), 0) + 1)
                    with tick_lock:
                        if (not result["stale"] and plan["action"] == "navigate"
                                and plan["status"] == "arrived"
                                and objective_state["goal"] is not None
                                and planned_goal_id == objective_state["goal_id"]
                                and feed.generation == objective_state["generation"]
                                and objective_state.get("arrived_id") != planned_goal_id):
                            objective_state["arrived_id"] = planned_goal_id
                            report["goals_reached"] += 1
                            goal = objective_state["goal"]
                            pos = feed.snapshot(now_s).local
                            server_pos = feed._local_entity
                            if server_pos is not None and not server_pos.fresh(now_s, 0.5):
                                server_pos = None
                            arrival = {
                                "goal_id": planned_goal_id, "generation": feed.generation,
                                "at_tick": report["ticks"], "goal": list(goal),
                                "distance": None if pos is None else round(math.dist(pos.pos, goal), 3),
                                "server_distance": (None if server_pos is None else
                                                    round(math.dist(server_pos.pos, goal), 3)),
                                "server_age_ms": (None if server_pos is None else
                                                  round((now_s - server_pos.at) * 1000, 1)),
                                "server_min_distance": None, "server_confirmed": False,
                            }
                            pending_arrivals.append((now_s, arrival))
                            if len(report["arrivals"]) < 128:
                                report["arrivals"].append(arrival)
                        _update_arrival_evidence(feed, pending_arrivals, report, now_s)
                        _note_respawn(
                            respawn_state, world_reset=generation_reset,
                            prev_reason=prev_reason,
                            prev_dead=prev_dead_latch,
                            generation=feed.generation)
                        tick_state.update(action=plan["action"],
                                          reason=plan["reason"],
                                          status=plan["status"],
                                          seq=report["ticks"],
                                          generation=feed.generation,
                                          goal_id=planned_goal_id)
                    if plan["reason"] != prev_reason:
                        if (plan["reason"] in ("dead", "reloading")
                                or prev_reason in ("dead", "reloading")):
                            ts = feed.snapshot(now_s)
                            record_event(
                                "plan", at=round(sent, 1),
                                reason=plan["reason"], prev=prev_reason,
                                hp=facts.get("local_hp"),
                                pos=(None if ts.local is None else
                                     [round(v, 2) for v in ts.local.pos]))
                        prev_reason = plan["reason"]
                    prev_dead_latch = bool(feed.local_dead)
                    info = feed.map_info
                    if info is not None and (report["ticks"] % 16 == 1 or info.state == 3):
                        current_weapon = feed.local_player_state(now_s, window=.5)
                        current_view = feed.view(now_s)
                        decoder = getattr(bridge.agent, "_decoder", None)
                        report["match_progress"] = dict(
                            decoder=(None if decoder is None else dict(
                                version=decoder.version, diagnostics=dict(decoder.diagnostics))),
                            prefer_head=bool(getattr(getattr(getattr(bridge.agent, "runtime", None),
                                                            "policy", None), "prefer_head", False)),
                            adaptive_combat=bool(getattr(getattr(getattr(bridge.agent, "runtime", None),
                                                                "policy", None), "adaptive_combat", False)),
                            rounds=(aim_log.observed_rounds if aim_log is not None else None),
                            area=info.area, state=info.state, remaining_s=round(info.game_time, 1),
                            yaw_deg=(None if current_view is None else round(current_view.yaw, 2)),
                            camera_age_ms=(None if current_view is None else
                                           round((now_s - current_view.orientation_time) * 1000, 1)),
                            inputs=report.get("live_inputs"),
                            hud_reads=dict(report["hud_reads"]),
                            position=([round(v, 2) for v in current_view.pos] if current_view else None),
                            decision=plan["reason"], target=plan.get("target"),
                            target_m=(getattr(getattr(agent.runtime, "policy", None),
                                              "_last_debug", None) or {}).get("dist")
                                     if plan.get("target") is not None else None,
                            recovery_count=len(report.get("yaw_recoveries", ())),
                            await_server=report["plan_reasons"].get("await_server", 0),
                            spawn_requests=report.get("respawn_clicks", 0),
                            nav=dict(getattr(bridge.agent, "nav_debug", {})),
                            jump_check=report.get("jump_check"),
                            aim_motion=(dict(aim_log.counts) if aim_log is not None else None),
                            weapon=(current_weapon or {}).get("weapon"),
                            ammo=(current_weapon or {}).get("ammo"),
                            capacity=(current_weapon or {}).get("capacity"),
                            reloading=(current_weapon or {}).get("reloading"),
                            tactical_reload=config.tactical_reload,
                            fire_mode=(current_weapon or {}).get("fire_mode"),
                            slots=(current_weapon or {}).get("weapon_slots"),
                            map_age_s=round(now_s - info.at, 2),
                            incoming_age_s=(round((sent - max(bridge.in_page_ms)) / 1000, 2)
                                            if bridge.in_page_ms else None),
                            fire_plans=report["plans"].get("fire", 0), kills=combat_log.kills,
                            deaths=combat_log.deaths,
                            dead=prev_dead_latch, respawns=len(report.get("respawn_latencies_s", [])))
                    map_key = (None if info is None else
                               (info.area, info.state, info.mode))
                    if map_key != prev_map:
                        record_event(
                            "map", at=round(sent, 1),
                            area=None if info is None else info.area,
                            state=None if info is None else info.state,
                            mode=None if info is None else info.mode,
                            game_time=None if info is None else round(info.game_time, 2),
                            state_timer=None if info is None else round(info.state_timer, 2))
                        prev_map = map_key
                    trace = report.setdefault("trace", [])
                    if generation_reset:
                        turn_until = jump_until = last_server_at = last_ladder_at = -1.
                    if plan["reason"].startswith("ladder_"):
                        if report.get("ladder_check") == "pending" and plan["reason"] == "ladder_climb":
                            report["ladder_check"] = "engaged"
                            ladder_probe.unlink(missing_ok=True)
                        samples = report.setdefault("ladder_positions", [])
                        for at, pos in feed._server_positions:
                            if last_ladder_at < at <= now_s and now_s-at <= .30:
                                last_ladder_at = at
                                if len(samples) < 8000:
                                    samples.append(dict(t=round(sent+1000*(at-now_s), 1),
                                                        generation=feed.generation,
                                                        pos=[round(v, 3) for v in pos]))
                    if abs(plan["dx"]) >= 350:
                        turn_until = now_s + .5
                    if plan.get("jump"):
                        jump_until = now_s + 2.8
                    if now_s <= jump_until:
                        samples = report.setdefault("jump_positions", [])
                        # The feed may deliver multiple 0x02 samples between
                        # ticks. Keep the original timestamps on the page clock.
                        for at, pos in feed._server_positions:
                            if last_server_at < at <= now_s and now_s - at <= .3:
                                last_server_at = at
                                if len(samples) < 8000:
                                    samples.append(dict(t=round(sent + 1000*(at-now_s), 1),
                                                        generation=feed.generation,
                                                        pos=[round(v, 3) for v in pos]))
                    if len(trace) < 6000 and (report["ticks"] % 3 == 0 or report["ticks"] <= 160
                                             or now_s <= max(turn_until, jump_until)
                                             or plan["action"] in ("fire", "switch")
                                             or plan["reason"].startswith(("sniper_", "ladder_"))
                                             or plan.get("breath")
                                             or plan.get("status") == "jump"):
                        tv = feed.view(now_s)
                        ts = feed.snapshot(now_s)
                        weapon_state = feed.local_player_state(now_s, window=.25) or {}
                        trace.append({
                            "n": report["ticks"],
                            "generation": feed.generation,
                            "t": round(sent, 1),
                            "map_age_s": None if info is None else round(now_s - info.at, 2),
                            "action": plan["action"],
                            "reason": plan.get("reason"),
                            "status": plan["status"],
                            "dx": plan["dx"], "dy": plan["dy"],
                            "slot": plan.get("slot"), "ads": plan.get("ads"),
                            "breath": plan.get("breath"),
                            "zoom": None if tv is None else tv.zoom,
                            "vertical_speed": None if tv is None else round(tv.vertical_speed, 3),
                            "weapon": weapon_state.get("weapon"), "ammo": weapon_state.get("ammo"),
                            "reload_timer": weapon_state.get("reload_timer"),
                            "target": plan.get("target"),
                            "distance": (getattr(getattr(agent.runtime, "policy", None),
                                                 "_last_debug", None) or {}).get("dist")
                                        if plan.get("target") is not None else None,
                            "sustain": plan.get("sustain"), "jump": plan.get("jump"),
                            "press_ms": plan.get("press_ms"), "seq": result.get("sequence"),
                            "keys": plan["keys"],
                            "replan": plan["replan"],
                            "yaw": None if tv is None else round(tv.yaw, 3),
                            "pitch": None if tv is None else round(tv.pitch, 3),
                            "pos": (None if ts.local is None else
                                    [round(v, 2) for v in ts.local.pos]),
                            "wp": (None if plan["waypoint"] is None else
                                   [round(v, 2) for v in plan["waypoint"]]),
                            "va": (None if feed._local_view is None else
                                   round(now_s - feed._local_view.at, 2)),
                            "ea": (None if feed._local_entity is None else
                                   round(now_s - feed._local_entity.at, 2)),
                            "oa": (None if (feed._local_view is None or
                                            feed._local_view.orientation_at is None)
                                   else round(now_s - feed._local_view.orientation_at, 2)),
                            "src": src,
                        })
                    if args.verbose and (report["ticks"] <= 6 or
                                         report["ticks"] % 10 == 0):
                        update_tactical_stats()
                        tick_line = {"stage": "tick", "n": report["ticks"],
                                     "action": plan["action"], "reason": plan["reason"],
                                     "status": plan["status"], "keys": plan["keys"],
                                     "dx": plan["dx"], "dy": plan["dy"], "src": src,
                                     "hp": facts.get("local_hp"),
                                     "ammo": facts.get("local_ammo"),
                                     "marks": len(marks), "kills": combat_log.kills,
                                     "tactical": report.get("tactical_stats")}
                if tick_line is not None:
                    log(tick_line)
            except Exception as tick_exc:
                report["tick_errors"] += 1
                samples = report.setdefault("tick_error_samples", [])
                detail = error_detail(tick_exc)
                message = f"{detail['type']}: {detail['message']}"
                sample = next((row for row in samples if row["msg"] == message), None)
                if sample is None:
                    samples.append({"msg": message, "detail": detail, "count": 1,
                                    "at": round(time.monotonic(), 2),
                                    "tb": "\n".join(_traceback_locations(tick_exc))})
                    del samples[:-16]
                else:
                    sample["count"] += 1
            finally:
                runner_timing["tick"].append((time.perf_counter() - tick_started) * 1000)

    try:
        progress.enter("preflight")
        environment = check_runtime(with_marks=with_marks, check_driver=True, chromium_path=CHROMIUM)
        report["environment"] = environment
        from .run_metadata import run_metadata

        report["run_metadata"] = run_metadata(args)
        if not environment["ok"]:
            raise RuntimeError("Live runtime preflight failed; see environment.errors")
        progress.enter("playwright_import")
        from playwright.sync_api import sync_playwright

        progress.enter("profile")
        requested_profile = args.profile
        if requested_profile is None:
            profile_directory = tempfile.TemporaryDirectory(prefix="world_profile_")
            requested_profile = profile_directory.name
        profile = _prepare_profile(requested_profile, reuse=bool(getattr(args, "reuse_profile", False)))
        if with_marks:
            warmup = pool.submit(_warm_vision)
        progress.enter("server_target")
        try:
            server_name, target_info = _resolve_server_target(args)
            if server_name and _claim_server_pid(server_name):
                claimed_servers.add(server_name)
        except Exception as exc:
            server_name = None
            target_info = {"fallback_reason": f"{type(exc).__name__}: {exc}"}
        if target_info:
            report["server_target"] = target_info
            log({"stage": "server_target", **target_info})
        progress.enter("bridge")
        server = WorldServer(bridge, port=0)
        port = server.server_port
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        init = _init_script(port, server.key, args.mode != "observe", plan_age_ms,
                            manual_assist=manual_assist,
                            stream_plans=args.fire and not isinstance(agent, WeaponCheckAgent))
        progress.enter("playwright_driver")
        with sync_playwright() as pw:
            browser_env = {k: v for k, v in os.environ.items() if k != "WAYLAND_DISPLAY"}
            browser_env["XDG_SESSION_TYPE"] = "x11"
            progress.enter("chromium")
            context = pw.chromium.launch_persistent_context(
                str(profile), headless=False,
                executable_path=CHROMIUM,
                env=browser_env,
                args=["--no-first-run", "--disable-dev-shm-usage", "--ozone-platform=x11",
                      *(["--mute-audio"] if getattr(args, "mute_audio", False) else []),
                      # Without --test-type Chromium reserves a 56px infobar even in fullscreen.
                      *(["--start-fullscreen", "--window-position=0,0", "--test-type"] if fullscreen
                        else ["--window-size=1360,900"]),
                      # Use the host GPU through ANGLE/EGL. Without these
                      # Chromium falls back to SwiftShader in Xvfb and the
                      # main thread stalls for hundreds of ms per frame.
                      "--ignore-gpu-blocklist", "--enable-gpu",
                      "--use-gl=angle", "--use-angle=gl-egl",
                      "--disable-features=LocalNetworkAccessChecks,PrivateNetworkAccessSendPreflights,BlockInsecurePrivateNetworkRequests",
                      "--allow-running-insecure-content"],
                **({"no_viewport": True} if fullscreen else {"viewport": {"width": 1276, "height": 720}}),
            )
            page = None
            try:
                context.add_init_script(init)
                page = context.pages[0]
                # Browser-side filtering keeps localhost control requests out
                # of Playwright's synchronous request interception loop.
                blocked = ("google-analytics.com", "googletagmanager.com",
                           "googlesyndication.com", "googleadservices.com",
                           "doubleclick.net", "adinplay.com", "amazon-adsystem.com")
                network = context.new_cdp_session(page)
                if fullscreen:
                    _fullscreen_window(page, network)
                network.send("Network.enable")
                network.send("Network.setBlockedURLs", {"urls": [
                    f"*://{prefix}{host}/*" for host in blocked for prefix in ("", "*.")
                ]})
                report["ready_seconds"] = _open_game(
                    page, bridge, args, server_name, report, log, progress)
                # The weapon icon and 0x12 can appear before the server
                # stream is active.  Wait for a live local status and a
                # sustained incoming rate before any input or map tick.
                progress.enter("wait_map")
                expected_mode = getattr(args, "expect_match_mode", None)
                report["map_ready"] = _wait_for_match(
                    page, bridge, args.ready_timeout, progress,
                    allow_spawn=args.lock and args.mode in ("move", "fire"),
                    expected_mode=expected_mode)
                log({"stage": "map_ready", **report["map_ready"]})
                if not report["map_ready"]["match_active"]:
                    raise TimeoutError("No active match with live incoming data and positive local HP")
                _require_match_mode(report["map_ready"]["mode"], expected_mode)
                if warmup is not None:
                    progress.enter("vision_ready")
                    warm_deadline = time.monotonic() + args.ready_timeout
                    while not warmup.done() and time.monotonic() < warm_deadline:
                        progress.pulse()
                        page.wait_for_timeout(100)
                    if not warmup.done():
                        raise TimeoutError("Vision backend did not finish warming up")
                    report["vision_warmup"] = warmup.result()
                progress.enter("input_setup")
                if fullscreen:
                    size = report["display"] = _fit_game(page, network, getattr(args, "render_width", None))
                    log({"stage": "display", "size": size})
                    if (manual_assist or classic_autoplay) and size and size["canvas"][1] and not with_marks:
                        w, h = size["canvas"]
                        agent.config = replace(agent.config, cx=360. * w / h)
                if args.bench:
                    try:
                        report["bench"] = page.evaluate(BENCH_JS)
                    except Exception as exc:
                        report["bench"] = {"error": type(exc).__name__}
                if args.lock:
                    _close_news(page)
                    sniper = getattr(args, "equip_sniper", None)
                    if sniper is None:
                        sniper = (getattr(args, "playlist", None) == "speed" and args.auto_navigate
                                  and args.fire and not getattr(args, "weapon_check", False))
                    if (getattr(args, "equip_knife", False) or sniper) and report.get("account_header_confirmed"):
                        from .loadout import equip_knife, equip_sniper

                        def read_slots():
                            ms, conn = _page_now(page)
                            with bridge.lock:
                                now = _clock_at_page(bridge, ms, conn)
                                if now is None or feed.local_dead or not feed.map_info or feed.map_info.state != 2:
                                    return None
                                state = feed.local_player_state(now, window=.4)
                                return (state or {}).get("weapon_slots")

                        def capture_loadout():
                            return (_grab(page, lossless=True) or (None,))[0]

                        if getattr(args, "equip_knife", False):
                            report["equip_knife"] = equip_knife(page, read_slots, capture_loadout)
                            log(dict(stage="equip_knife", result=report["equip_knife"]))
                        if sniper:
                            report["equip_sniper"] = equip_sniper(
                                page, read_slots, capture_loadout,
                                replace_shotgun=speed_autoplay and getattr(args, "equip_sniper", None) is True)
                            log(dict(stage="equip_sniper", result=report["equip_sniper"]))
                    try:
                        report["hit_test"] = page.evaluate("""() => {
                          const c = document.querySelector('canvas#unity-canvas');
                          if (!c) return null;
                          const r = c.getBoundingClientRect();
                          const x = r.left + r.width / 2, y = r.top + r.height / 2;
                          const a = document.activeElement;
                          return {
                            canvases: document.querySelectorAll('canvas').length,
                            rect: [r.left, r.top, r.width, r.height],
                            at: document.elementsFromPoint(x, y).slice(0, 6)
                              .map(e => e.tagName + '#' + (e.id || '') + '.' +
                                   String(e.className || '').slice(0, 24)),
                            active: a ? a.tagName + ':' +
                              (a.textContent || '').trim().slice(0, 24) : null,
                          };
                        }""")
                    except Exception as exc:
                        report["hit_test"] = {"error": type(exc).__name__}
                    locked = False
                    alive_ok = False
                    # Wait for an alive local status before trying input.
                    alive_deadline = time.monotonic() + 20.0
                    while time.monotonic() < alive_deadline:
                        progress.pulse()
                        try:
                            status = _page_status(page, bridge)
                        except Exception:
                            status = None
                        if status is not None and status.hp > 0:
                            alive_ok = True
                            break
                        page.wait_for_timeout(200)
                    # Keyboard events target the focused element; make the
                    # game canvas focusable/focused before the trusted
                    # gesture attempts so Unity receives them.
                    try:
                        report["focus_before"] = page.evaluate("""() => {
                          const a = document.activeElement;
                          return a ? a.tagName + ':' + (a.textContent || '').trim().slice(0, 24) : null;
                        }""")
                        report["focus_after"] = page.evaluate("""() => {
                          const c = document.querySelector('canvas#unity-canvas');
                          if (!c) return 'no-canvas';
                          c.setAttribute('tabindex', '0');
                          c.focus({preventScroll: true});
                          window.focus();
                          const a = document.activeElement;
                          return a ? a.tagName + '#' + (a.id || '') : 'none';
                        }""")
                    except Exception as exc:
                        report["focus_after"] = type(exc).__name__
                    # A primary click can shoot even with the fire gate closed.
                    if alive_ok:
                        if args.mode == "fire":
                            page.bring_to_front()
                            if not manual_assist:
                                page.mouse.move(638, 360)
                        method = _try_pointer_lock(
                            page, allow_keys=args.mode in ("move", "fire"),
                            guard_focus=not manual_assist,
                            order=(FIRE_LOCK_ORDER if args.mode == "fire"
                                   else ("middle", "keys", "right")))
                        locked = method is not None
                        if method is not None:
                            report["pointer_lock_method"] = method
                    report["pointer_lock"] = bool(locked)
                    report["pointer_lock_gate"] = (
                        "alive" if alive_ok else "no_alive_status")
                    try:
                        report["active_element"] = page.evaluate("""() => {
                          const a = document.activeElement;
                          return a ? (a.tagName + '#' + (a.id || '') +
                                      ':' + (a.textContent || '').trim().slice(0, 24)) : null;
                        }""")
                    except Exception:
                        report["active_element"] = None
                    log({"stage": "lock", "locked": bool(locked),
                         "alive": alive_ok,
                         "method": report.get("pointer_lock_method")})
                refresh_objective = partial(
                    _refresh_objective, page, bridge, tick_lock, objective_state,
                    report, log, args.objective_distance)
                if args.objective_distance is not None:
                    refresh_objective("initial", wait_s=12.0)
                if args.input_test:
                    report["input_test"] = _input_test(
                        page, bridge, locked_ok=bool(report.get("pointer_lock")),
                        report=report, calib_dir=args.calib_dir)
                def local_pos():
                    try:
                        sample = _sample_clock(page)
                        anchor(sample)
                        with bridge.lock:
                            now_s = _clock_at_page(
                                bridge, sample["page_ms"], sample["connection"])
                            if now_s is None:
                                return None
                            snap = bridge.agent.feed.snapshot(now_s)
                            return None if snap.local is None else list(snap.local.pos)
                    except Exception:
                        return None

                report["start_pos"] = local_pos()
                progress.enter("observe")
                observe_started = time.monotonic()
                next_hud = observe_started
                next_full = observe_started
                next_full_scan = observe_started
                last_hud_capture = None
                next_clock = observe_started
                next_lock_check = observe_started + 0.12
                next_focus_check = observe_started + 0.5
                next_objective_check = observe_started + 0.25
                lock_had = bool(report.get("pointer_lock"))
                lock_failures = 0
                # Do not let a post-respawn slot request start its cooldown
                # while the browser is still rejecting input without a lock.
                if args.lock and autoplay:
                    bridge.pointer_state(lock_had)
                tick_thread = threading.Thread(
                    target=tick_loop, name="world-ticks", daemon=True)
                tick_thread.start()

                def apply_result(kind, epoch, outcome):
                    nonlocal last_vision_meta
                    try:
                        facts, meta, page_ms = outcome
                    except Exception as exc:
                        detail = error_detail(exc)
                        facts, meta, page_ms = {}, {"error": detail["type"], "error_detail": detail}, None
                    report["vision_runs"] += 1
                    if meta:
                        if path := meta.get("vision_path"):
                            report["vision_paths"][path] = report["vision_paths"].get(path, 0) + 1
                        if meta.get("marks_skipped"):
                            key = str(meta["marks_skipped"])
                            report["vision_marks_skipped"][key] = (
                                report["vision_marks_skipped"].get(key, 0) + 1)
                        if "reloading" in meta:
                            rel = meta.get("reloading")
                            if rel is True:
                                report["hud_reloading"]["true"] += 1
                            elif rel is False:
                                report["hud_reloading"]["false"] += 1
                            else:
                                report["hud_reloading"]["none"] += 1
                            state = ("zero" if rel is None and meta.get("zero_hp")
                                     else str(rel).lower())
                            if state != reload_state["last"]:
                                reload_state["last"] = state
                                record_event(
                                    "hud_reload",
                                    at=None if page_ms is None else round(page_ms, 1),
                                    source=kind, value=rel,
                                    zero_hp=bool(meta.get("zero_hp")),
                                    hp=meta.get("hp"), ammo=meta.get("ammo"),
                                    capacity=meta.get("capacity"))
                        report["vision_total_ms"].append(meta.get("total_ms", 0))
                        if meta.get("detect_ms"):
                            report["vision_detect_ms"].append(meta["detect_ms"])
                        report["vision_marks"] += meta.get("marks", 0)
                        report["vision_players"] += meta.get("players", 0)
                        report["vision_players_vetoed"] += meta.get(
                            "players_vetoed", 0)
                        report["vision_protected_marks"] += meta.get(
                            "protected_marks", 0)
                        report["vision_unprotected_marks"] += meta.get(
                            "unprotected_marks", 0)
                        if meta.get("guided"):
                            report["guided_frames"] += 1
                            report["guided_marks"] += meta.get("marks", 0)
                            report["guided_protected_true"] += meta.get("protected_marks", 0)
                            report["guided_protected_false"] += meta.get("unprotected_marks", 0)
                        report["vision_mark_assoc"] += meta.get(
                            "mark_assoc", 0)
                        report["vision_mark_unassociated"] += meta.get(
                            "mark_unassociated", 0)
                        for key, count in meta.get("mark_stats", {}).items():
                            report["vision_mark_stats"][key] = (
                                report["vision_mark_stats"].get(key, 0) + count)
                        if facts.get("marks"):
                            apply_age = None
                            if page_ms is not None and epoch is not None:
                                with state_lock:
                                    sample = clock_state
                                if sample.get("connection") == epoch[0]:
                                    apply_age = round(
                                        sample["page_ms"]
                                        + (time.monotonic() - sample["mono"]) * 1000.0
                                        - page_ms, 1)
                                    report["mark_result_age_ms"].append(apply_age)
                            if len(report["mark_events"]) < 64:
                                remaining = 64 - len(report["mark_events"])
                                for mark in facts["marks"][:remaining]:
                                    report["mark_events"].append({
                                        "at_ms": mark.get("at_ms"),
                                        "head": mark.get("head"),
                                        "team": mark.get("team"),
                                        "alive": mark.get("alive"),
                                        "protected": mark.get("protected"),
                                        "uid": mark.get("uid"),
                                        "apply_age_ms": apply_age,
                                    })
                        if meta.get("error"):
                            key = str(meta["error"])
                            report["vision_errors"][key] = (
                                report["vision_errors"].get(key, 0) + 1)
                            sample_key = {"kind": kind, "code": key,
                                          **meta.get("error_detail", {})}
                            samples = report.setdefault("vision_error_samples", [])
                            sample = next((row for row in samples if all(
                                row.get(k) == v for k, v in sample_key.items())), None)
                            if sample is None:
                                samples.append({**sample_key, "count": 1})
                                del samples[:-16]
                            else:
                                sample["count"] += 1
                        last_vision_meta = meta
                        if meta.get("weapon"):
                            report["hud"]["weapon"][meta["weapon"]] = (
                                report["hud"]["weapon"].get(meta["weapon"], 0) + 1)
                            report["hud_reads"]["weapon"] += 1
                        if meta.get("sight"):
                            report["hud"]["sight"][meta["sight"]] = (
                                report["hud"]["sight"].get(meta["sight"], 0) + 1)
                            report["hud_reads"]["sight"] += 1
                        if meta.get("hp") is not None:
                            report["hud"]["hp"] = meta["hp"]
                            report["hud_reads"]["hp"] += 1
                        if meta.get("ammo") is not None:
                            report["hud"]["ammo"] = meta["ammo"]
                            report["hud_reads"]["ammo"] += 1
                        if meta.get("capacity") is not None:
                            report["hud"]["capacity"] = meta["capacity"]
                            report["hud_reads"]["capacity"] += 1
                        report["hud"]["zero_hp"] = bool(meta.get("zero_hp"))
                        if "reloading" in meta and meta["reloading"] is not None:
                            report["hud"]["reloading"] = bool(meta["reloading"])
                    if page_ms is not None and epoch is not None:
                        with state_lock:
                            if kind == "full":
                                valid = bool(
                                    facts.get("weapon") or facts.get("sight")
                                    or facts.get("local_hp") is not None
                                    or facts.get("local_ammo") is not None
                                    or facts.get("marks"))
                                if valid:
                                    bucket = facts_state["full"]
                                    for key in ("local_hp", "local_ammo",
                                                "reloading", "weapon", "sight",
                                                "focused"):
                                        if key in facts:
                                            bucket[key] = (
                                                facts[key], page_ms, epoch)
                                    if "marks" in facts:
                                        bucket["marks"] = (
                                            list(facts["marks"]), page_ms, epoch)
                            else:
                                bucket = facts_state["hud"]
                                for key in ("local_hp", "local_ammo",
                                            "reloading", "focused"):
                                    if key in facts:
                                        bucket[key] = (
                                            facts[key], page_ms, epoch)

                def collect_result(kind, epoch, future):
                    try:
                        outcome = future.result()
                    except Exception as exc:
                        detail = error_detail(exc)
                        outcome = ({}, {"error": detail["type"], "error_detail": detail}, None)
                    apply_result(kind, epoch, outcome)

                report["respawn_clicks"] = 0
                report["respawn_latencies_s"] = []
                respawn_rt = {"last": 0.0, "dead_since": None}
                report["lobby_hops"] = []
                lobby_state = {"bad_since": None, "last_hop": 0.0, "next_check": 0.0,
                               "current": server_name, "pool": [],
                               "pkt_hist": [], "last_los_at": observe_started,
                               "last_los_n": -1, "last_am": None, "map_since": observe_started}
                hr_state = {}
                yaw_watch = {"speed_autoplay": speed_autoplay}
                if args.hot_reload:
                    hr_state["mtimes"] = _hot_stamps()
                    hr_state["next_hr"] = time.monotonic() + 2.0
                    report["hot_reloads"] = []

                def refresh_lobby_pool():
                    try:
                        from concurrent.futures import ThreadPoolExecutor
                        from .server_browser import fetch_servers, discover_named_endpoints
                        comp = loadable_areas()
                        ep_map = {}
                        with ThreadPoolExecutor(max_workers=2) as pool_ex:
                            futs = [pool_ex.submit(discover_named_endpoints, loc, 32, timeout=3.5, workers=8)
                                    for loc in ("EUROPE", "USA")]
                            maps = [f.result() for f in futs]
                        for mp in maps:
                            ep_map.update(mp)
                        srows = list(fetch_servers("EUROPE")) + list(fetch_servers("USA"))
                        compact = {3, 8, 29, 18, 6, 44, 13, 21, 19, 39}
                        good = [r for r in srows if r.mode == 0 and r.area in comp
                                and r.area not in (24, 4, 51, 2) and r.players >= 2
                                and r.players < (getattr(r, "max_players", 16) or 16)
                                and r.endpoint in ep_map]
                        good.sort(key=lambda r: (0 if r.location == "EUROPE" else 1, -r.players,
                                                 0 if r.area in compact else 1))
                        out = []
                        for r in good:
                            nm = ep_map[r.endpoint]
                            if nm not in out:
                                out.append(nm)
                        lobby_state["pool"] = out
                    except Exception:
                        pass

                if args.lobby_hops:
                    threading.Thread(target=refresh_lobby_pool, daemon=True).start()
                report["play_end"] = "time_limit"
                round_watch = (_RoundWatch(report["map_ready"]["area"], observe_started,
                                           timeout=12. if manual_assist or classic_autoplay or args.playlist == "speed" else 5.)
                               if getattr(args, "stop_at_results", False) else None)
                while time.monotonic() - observe_started < args.seconds:
                    if round_watch:
                        with bridge.lock:
                            if round_watch.stop(bridge.agent, time.monotonic(), report,
                                                speed_autoplay=speed_autoplay):
                                break
                    progress.pulse()
                    loop_now = time.monotonic()
                    if args.fire and loop_now >= yaw_watch.get("next_stats", 0):
                        yaw_watch["next_stats"] = loop_now + 2
                        try:
                            inputs = page.evaluate("""() => {
                              const s = window.__WB3DClient?.stats;
                              return s ? {presses:s.fireEvents, skips:s.cooldownSkips,
                                steady:s.weaponEvents.filter(e=>e.action==='fire' && e.weapon===6 &&
                                  e.breath_ms>=80 && e.ads && !e.movement?.length).length,
                                breath_skips:s.weaponEvents.filter(e=>e.action==='breath_skip').length,
                                reload_presses:s.weaponEvents.filter(e=>e.action==='KeyR').length,
                                starts:s.autoStarts, renewals:s.autoRenewals, continued:s.autoContinued,
                                timeouts:s.autoTimeouts, long_holds:s.longHolds,
                                unlocked_fire:s.controlByAction?.fire?.unlocked || 0,
                                sequences:s.weaponEvents.filter(e=>e.action==='fire').map(e=>e.seq),
                                assist_enabled:s.assistEnabled, assist_toggles:s.assistToggles,
                                locked:!!document.pointerLockElement, focused:document.hasFocus(),
                                screen:[screen.width, screen.height], viewport:[innerWidth, innerHeight],
                                canvas:[Math.round(document.querySelector('#unity-canvas')?.getBoundingClientRect().width),
                                        Math.round(document.querySelector('#unity-canvas')?.getBoundingClientRect().height)],
                                buffer:[document.querySelector('#unity-canvas')?.width,
                                        document.querySelector('#unity-canvas')?.height],
                                badge:document.querySelector('#wb-assist-mode')?.textContent,
                                key_events:s.keyEvents, mouse_events:s.mouseEvents,
                                locks:s.lockChanges} : null;
                            }""")
                            if inputs is not None:
                                sequences = inputs.pop("sequences", [])
                                with bridge.lock:
                                    if aim_log is not None:
                                        inputs["breakdown"] = aim_log.input_breakdown(
                                            sequences, inputs["presses"])
                                    report["live_inputs"] = inputs
                        except Exception:
                            # Preserve the last confirmed browser counters if
                            # the page closes before we can read final events.
                            report.setdefault("live_inputs", None)
                    if args.hot_reload and loop_now >= hr_state.get("next_hr", 0.0):
                        hr_state["next_hr"] = loop_now + 2.0
                        _maybe_hot_reload(bridge, hr_state, report, log)
                    if isinstance(agent, WeaponCheckAgent):
                        with bridge.lock:
                            if agent.check["status"] != "incomplete":
                                report["play_end"] = "weapon_check"
                                break
                    with bridge.lock:
                        stream_ok = (not bridge.require_live_stream or
                                     (bridge.offset is not None and
                                      bridge.stream_fresh((loop_now - bridge.offset)*1000)))
                    if not manual_assist and stream_ok and not isinstance(agent, WeaponCheckAgent) and args.lock and args.mode in ("move", "fire"):
                        try:
                            _yaw_freeze_watch(page, bridge, yaw_watch, report, log)
                        except Exception:
                            pass
                    active_mode = None
                    try:
                        with bridge.lock:
                            f0 = bridge.agent.feed
                            if f0.map_info is not None:
                                active_mode = f0.map_info.mode
                            lp0 = bridge.last_plan
                            dead_now = bool(f0.local_dead or (
                                lp0 is not None and lp0.action == "wait"
                                and lp0.reason == "dead"
                                and getattr(bridge, "_plan_generation", f0.generation) == f0.generation))
                    except Exception:
                        dead_now = False
                    if active_mode is not None:
                        _require_match_mode(active_mode, expected_mode)
                    can_click = (not manual_assist and args.mode != "observe" and
                                 (bridge.allow().get("mouse") or bridge.allow().get("keys")))
                    if dead_now and can_click:
                        if respawn_rt["dead_since"] is None:
                            respawn_rt["dead_since"] = loop_now
                        # Wait through the countdown. Avoid repeatedly invoking the
                        # spawn handler before it can accept the default selection.
                        if _respawn_due(loop_now, respawn_rt["dead_since"], respawn_rt["last"], stream_ok):
                            respawn_rt["last"] = loop_now
                            requested = time.monotonic()
                            dispatched, error = False, None
                            try:
                                dispatched = _default_spawn(page)
                                report["respawn_clicks"] += int(dispatched)
                            except Exception as exc:
                                error = type(exc).__name__
                            # Dispatch only confirms that the browser called
                            # the handler. Keep server recovery a separate event.
                            record_event("spawn_request", observed_s=round(requested-observe_started, 3),
                                         elapsed_s=round(requested-respawn_rt["dead_since"], 3),
                                         dispatched=dispatched, error=error)
                    elif respawn_rt["dead_since"] is not None and not dead_now:
                        report["respawn_latencies_s"].append(round(loop_now - respawn_rt["dead_since"], 2))
                        respawn_rt["dead_since"] = None
                    loop_now = time.monotonic()
                    if loop_now >= next_clock:
                        next_clock = loop_now + 0.2
                        try:
                            anchor(_sample_clock(page))
                        except Exception:
                            pass
                    if args.lobby_hops and loop_now >= lobby_state["next_check"]:
                        lobby_state["next_check"] = loop_now + 2.5
                        try:
                            info_l = bridge.agent.feed.map_info
                            scene_ok_l = bool(bridge.agent.scene_known)
                            am_l = (None if info_l is None else (info_l.area, info_l.mode, info_l.state))
                            if am_l != lobby_state.get("last_am"):
                                lobby_state["last_am"] = am_l
                                lobby_state["map_since"] = loop_now
                            pk_now = int(getattr(bridge.agent, "packets", {}).get("in", 0))
                            ph = lobby_state["pkt_hist"]
                            ph.append((loop_now, pk_now))
                            while ph and loop_now - ph[0][0] > 14.0:
                                ph.pop(0)
                            los_n = int(getattr(bridge.agent, "los_stats", {}).get("los_targets", 0))
                            lp_l = bridge.last_plan
                            if los_n != lobby_state["last_los_n"] or (lp_l is not None and lp_l.action == "fire"):
                                lobby_state["last_los_n"] = los_n
                                lobby_state["last_los_at"] = loop_now

                            state_not_results = info_l is not None and info_l.state != 3
                            reason_hop = None
                            bad_mode = state_not_results and (info_l.mode != 0 or not scene_ok_l)
                            if bad_mode:
                                if lobby_state["bad_since"] is None:
                                    lobby_state["bad_since"] = loop_now
                            else:
                                lobby_state["bad_since"] = None
                            if info_l is not None and info_l.state == 3:
                                if lobby_state.get("results_since") is None:
                                    lobby_state["results_since"] = loop_now
                            else:
                                lobby_state["results_since"] = None
                            if (bad_mode and lobby_state["bad_since"] is not None
                                    and loop_now - lobby_state["bad_since"] >= 8.0):
                                reason_hop = "mode_or_map"
                            elif (info_l is not None and info_l.state == 3
                                  and lobby_state["results_since"] is not None
                                  and loop_now - lobby_state["results_since"] >= 4.5):
                                reason_hop = "results_skip"
                            elif (state_not_results and info_l.state != 2 and len(ph) >= 4
                                  and loop_now - ph[0][0] >= 10.0
                                  and pk_now - ph[0][1] < 50
                                  and loop_now - observe_started > 20.0):
                                reason_hop = "load_stalled"
                            elif (state_not_results and info_l.state == 2 and len(ph) >= 4
                                  and loop_now - ph[0][0] >= 16.0
                                  and pk_now - ph[0][1] < 6
                                  and loop_now - observe_started > 25.0):
                                reason_hop = "net_stalled"
                            elif (state_not_results and info_l.mode == 0
                                  and loop_now - lobby_state["map_since"] >= 105.0
                                  and loop_now - lobby_state["last_los_at"] >= 95.0):
                                reason_hop = "combat_idle"

                            cooldown_hop = (12.0 if reason_hop == "results_skip"
                                            else 40.0 if reason_hop == "combat_idle" else 22.0)
                            report["lobby_debug"] = {
                                "pool_n": len(lobby_state["pool"] or []),
                                "pool_sample": list((lobby_state["pool"] or []))[:5],
                                "cur": lobby_state["current"],
                                "want": reason_hop,
                                "bad_mode_age": (round(loop_now - lobby_state["bad_since"], 1)
                                                 if lobby_state["bad_since"] is not None else None),
                                "idle_los_s": round(loop_now - lobby_state["last_los_at"], 1),
                                "map_age_s": round(loop_now - lobby_state["map_since"], 1),
                            }
                            if reason_hop and loop_now - lobby_state["last_hop"] >= cooldown_hop:
                                pool_cand = list(lobby_state["pool"] or [])
                                if not pool_cand:
                                    threading.Thread(target=refresh_lobby_pool, daemon=True).start()
                                recent_t = lobby_state.get("recent_targets", [])
                                fresh_c = [n for n in pool_cand if n and n != lobby_state["current"]
                                           and n not in recent_t]
                                target_l = next(
                                    (n for n in fresh_c if _claim_server_pid(n)), None)
                                if target_l is not None:
                                    claimed_servers.add(target_l)
                                if target_l is None:
                                    target_l = next((n for n in fresh_c), None)
                                if target_l is None and len(pool_cand) > 0:
                                    target_l = next(
                                        (n for n in pool_cand
                                         if n and n != lobby_state["current"]), None)
                                if target_l is None and reason_hop == "results_skip":
                                    target_l = lobby_state.get("current")
                                if target_l:
                                    if target_l != lobby_state["current"]:
                                        _release_server_pid(lobby_state["current"])
                                        claimed_servers.discard(lobby_state["current"])
                                    lobby_state["last_hop"] = loop_now
                                    lobby_state["bad_since"] = None
                                    lobby_state["pkt_hist"] = []
                                    lobby_state["last_los_at"] = loop_now
                                    lobby_state["map_since"] = loop_now
                                    page.evaluate(
                                        """name => { try {
                                            if (window.gameInstance)
                                                window.gameInstance.SendMessage('ScriptObject', 'joinServer', name);
                                        } catch (e) {} }""", target_l)
                                    report["lobby_hops"].append({
                                        "at_s": round(loop_now - observe_started, 2),
                                        "to": target_l, "why": reason_hop,
                                        "from_mode": None if info_l is None else info_l.mode,
                                        "from_area": None if info_l is None else info_l.area,
                                    })
                                    lobby_state["current"] = target_l
                                    lobby_state["results_since"] = None
                                    rt_list = lobby_state.setdefault("recent_targets", [])
                                    rt_list.append(target_l)
                                    del rt_list[:-3]
                                    log({"stage": "lobby_hop", "to": target_l, "why": reason_hop})
                        except Exception:
                            pass
                    if (not manual_assist and args.lock and args.mode != "observe"
                            and loop_now >= next_focus_check):
                        next_focus_check = loop_now + 0.7
                        _focus_canvas(page)
                    # Pointer lock is lost on some respawn transitions.
                    # Reacquire it without walking when possible, and only
                    # after server-confirmed local HP > 0.
                    if (not manual_assist and stream_ok and args.lock and args.mode != "observe"
                            and loop_now >= next_lock_check):
                        locked_now = _is_locked(page)
                        if autoplay:
                            bridge.pointer_state(locked_now)
                        next_lock_check = loop_now + (0.12 if not locked_now else 0.16)
                        if locked_now:
                            lock_had = True
                            lock_failures = 0
                        else:
                            if lock_had:
                                report["pointer_lock_losses"] += 1
                                lock_had = False
                                record_event(
                                    "lock",
                                    at=round(loop_now - observe_started, 2),
                                    state="lost")
                            if speed_autoplay:
                                can_relock = not dead_now and _speed_relock_ready(page, bridge)
                            else:
                                status = _page_status(page, bridge)
                                can_relock = not dead_now and status is not None and status.hp > 0
                            if can_relock:
                                with bridge.recovering_control():
                                    if classic_autoplay:
                                        method = _recover_pointer(page, bridge, report, lock_failures, log)
                                    else:
                                        method = _try_pointer_lock(
                                            page, allow_keys=args.fire,
                                            order=FIRE_LOCK_ORDER if args.fire else ("middle", "right"))
                                lock_failures += 1
                                next_lock_check = time.monotonic() + (.20 if classic_autoplay and lock_failures <= 2 else 1.)
                                if method is not None:
                                    lock_failures = 0
                                    if autoplay:
                                        bridge.pointer_state(True)
                                    report["pointer_lock_reacquires"] += 1
                                    report["pointer_lock_method_reacquire"] = method
                                    report["pointer_lock"] = True
                                    lock_had = True
                                    next_lock_check = time.monotonic() + 0.18
                                    record_event(
                                        "lock",
                                        at=round(time.monotonic() - observe_started, 2),
                                        state="reacquired", method=method)
                                    log({"stage": "lock_reacquired",
                                         "method": method})
                    # A respawn moves the player to a different map region or
                    # life epoch; the old goal is invalid.  A goal is stamped
                    # with the feed generation it was selected for and is only
                    # accepted from a tick that ran under the same goal id.
                    if (args.objective_distance is not None
                            and loop_now >= next_objective_check):
                        next_objective_check = loop_now + 0.25
                        with tick_lock:
                            tick_snapshot = dict(tick_state)
                            respawn_seq = respawn_state["seq"]
                            respawn_pending = _respawn_pending(respawn_state)
                        respawned = respawn_pending
                        gen = tick_snapshot.get("generation")
                        with tick_lock:
                            selected_gen = objective_state.get("generation")
                            world_changed = (gen is not None
                                             and gen != selected_gen)
                            if (world_changed
                                    and objective_state["goal"] is not None):
                                objective_state["goal"] = None
                                objective_state["base"] = None
                                objective_state["goal_id"] += 1
                            has_goal = objective_state["goal"] is not None
                            same_goal = _objective_status_current(
                                tick_snapshot, objective_state)
                        reason = _objective_refresh_reason(
                            respawned=respawned,
                            world_changed=world_changed,
                            status=tick_snapshot["status"],
                            action=tick_snapshot.get("action"),
                            has_goal=has_goal,
                            seq=tick_snapshot["seq"],
                            patrol=bool(args.patrol),
                            absorbed=False,
                            goal_current=same_goal,
                        )
                        if reason is not None:
                            alive = False
                            try:
                                st = _page_status(page, bridge)
                                alive = st is not None and st.hp > 0
                            except Exception:
                                alive = False
                            if alive:
                                committed = refresh_objective(
                                    reason, expected_generation=gen)
                                delay = _objective_refresh_delay(
                                    bridge, committed, tick_lock, objective_state,
                                    respawn_state, observed_seq=(
                                        respawn_seq if respawn_pending else None))
                                if args.patrol and reason == "arrived":
                                    delay = 0.25
                                next_objective_check = time.monotonic() + delay
                            else:
                                next_objective_check = time.monotonic() + 0.5
                    if pending is not None and pending.done():
                        collect_result("full", pending_epoch, pending)
                        pending = None
                        pending_epoch = None
                    if pending_hud is not None and pending_hud.done():
                        collect_result("hud", pending_hud_epoch, pending_hud)
                        pending_hud = None
                        pending_hud_epoch = None

                    # Give due HUD reads priority when both captures need the page.
                    if pending_hud is None and not args.no_vision and loop_now >= next_hud:
                        next_hud = loop_now + args.vision_every
                        grabbed = _grab_hud(page, True) if aim_log is not None else _grab_hud(page)
                        if grabbed is not None:
                            crop, info = grabbed
                            page_ms = float(info["at_ms"])
                            connection = info.get("connection", 0)
                            pending_hud_epoch = _capture_epoch(
                                bridge, page_ms, connection=connection)
                            if aim_log is not None and info.get("marker"):
                                from assist.feedback import _markers
                                center = cv2.imdecode(np.frombuffer(base64.b64decode(
                                    info["marker"]), np.uint8), cv2.IMREAD_COLOR)
                                if center is not None and center.shape in ((62, 62, 3), (318, 318, 3)):
                                    frame = np.zeros((720, 1276, 3), np.uint8)
                                    side = center.shape[0] // 2
                                    frame[360-side:360+side, 638-side:638+side] = center
                                    white, red = _markers(frame)
                                    aim_log.marker(pending_hud_epoch, page_ms, bool(white), bool(red))
                                    if info.get("gauge") and pending_hud_epoch is not None:
                                        from assist.hud import breath_level, green_center
                                        bar = cv2.imdecode(np.frombuffer(base64.b64decode(
                                            info["gauge"]), np.uint8), cv2.IMREAD_COLOR)
                                        if bar is not None and bar.shape == (267, 83, 3):
                                            frame[230:497, 1193:] = bar
                                            cross = green_center(frame)
                                            aim_log.gauges.append(dict(
                                                epoch=pending_hud_epoch, at_ms=round(page_ms, 2),
                                                down_ms=round(info["breathAt"]), level=breath_level(frame),
                                                reticle_px=([round(cross[0]-638, 2), round(cross[1]-360, 2)]
                                                            if cross else None)))
                            pending_hud = hud_pool.submit(_hud_job, crop, page_ms)
                            report["hud_captures"] += 1
                            if last_hud_capture is not None:
                                prev_connection, prev_ms = last_hud_capture
                                if connection == prev_connection and page_ms >= prev_ms:
                                    report["hud_interval_ms"].append(page_ms - prev_ms)
                            last_hud_capture = connection, page_ms
                            if (args.hud_debug_dir is not None and
                                    report["hud_captures"] <= 4):
                                args.hud_debug_dir.mkdir(
                                    parents=True, mode=0o700, exist_ok=True)
                                raw = base64.b64decode(info["data"])
                                dbg = (args.hud_debug_dir /
                                       f"hud_{report['hud_captures']}.png")
                                dbg.write_bytes(raw)
                                try:
                                    os.chmod(dbg, 0o600)
                                except OSError:
                                    pass
                            report["hud_draw_ms"].append(round(info["draw_ms"], 1))
                            report["hud_jpeg_ms"].append(round(info["jpeg_ms"], 1))
                            report["hud_wait_ms"].append(
                                round(info.get("wait_ms", 0), 1))

                    saved_dbg = None
                    if pending is None and with_marks and loop_now >= next_full:
                        next_full = loop_now + mark_every
                        frame_context = None, None, None

                        def capture_context(info):
                            nonlocal frame_context
                            with state_lock:
                                clock_snapshot = clock_state
                            frame_context = _capture_contexts(
                                bridge, float(info["at_ms"]), clock_snapshot,
                                connection=info.get("connection", 0), guided=guided)

                        grabbed = _grab(page, on_frame=capture_context)
                        if grabbed is not None:
                            im, info = grabbed
                            report["captures"] += 1
                            report["full_captures"] += 1
                            report["capture_retries"] += int(info.get("tries", 0))
                            if im.max() <= 6:
                                report["full_black"] += 1
                            if (args.hud_debug_dir is not None and
                                    (report["full_captures"] <= 4 or
                                     (report["full_captures"] % 2 == 0 and
                                      report["full_captures"] <= 400))):
                                args.hud_debug_dir.mkdir(
                                    parents=True, mode=0o700, exist_ok=True)
                                raw = base64.b64decode(info["data"])
                                if report["full_captures"] <= 4:
                                    name = f"full_{report['full_captures']}.jpg"
                                else:
                                    name = f"probe_{report['full_captures']}.jpg"
                                dbg = args.hud_debug_dir / name
                                dbg.write_bytes(raw)
                                try:
                                    os.chmod(dbg, 0o600)
                                except OSError:
                                    pass
                                saved_dbg = dbg
                            report["capture_draw_ms"].append(round(info["draw_ms"], 1))
                            report["capture_jpeg_ms"].append(round(info["jpeg_ms"], 1))
                            report["full_wait_ms"].append(round(info.get("wait_ms", 0), 1))
                            page_ms = float(info["at_ms"])
                            pending_epoch, mark_context, guided_context = frame_context
                            if saved_dbg is not None and guided_context is not None:
                                try:
                                    cam0, tg0 = guided_context
                                    meta_dbg = {
                                        "page_ms": page_ms,
                                        "camera": {"pos": list(cam0.pos), "yaw": cam0.yaw,
                                                   "pitch": cam0.pitch, "focal": cam0.focal,
                                                   "cx": cam0.cx, "cy": cam0.cy, "at": cam0.at},
                                        "targets": [{"uid": t.uid, "pos": list(t.pos),
                                                     "velocity": list(t.velocity), "team": t.team,
                                                     "hp": t.hp, "at": t.at} for t in tg0],
                                        "area": None if bridge.agent.feed.map_info is None else bridge.agent.feed.map_info.area,
                                    }
                                    saved_dbg.with_suffix(".json").write_text(json.dumps(meta_dbg))
                                except Exception:
                                    pass
                            if mark_context is None:
                                report["mark_context_skipped"] += 1
                            else:
                                report["mark_contexts"] += 1
                            capture_mono = time.monotonic()
                            allow_full_frame = not guided or capture_mono >= next_full_scan
                            if allow_full_frame:
                                next_full_scan = capture_mono + args.mark_every
                            if guided and guided_context is None:
                                guided_context = (None, ())
                            pending = pool.submit(
                                _vision_job, im, page_ms, True, mark_context,
                                guided_context=guided_context,
                                strict_protection=strict_protection,
                                max_targets=guided_max_targets,
                                allow_full_frame=allow_full_frame)

                    page.wait_for_timeout(20)

                report["play_seconds"] = round(time.monotonic() - observe_started, 3)
                progress.enter("finalize")
                stop_tick.set()
                if tick_thread is not None:
                    tick_thread.join()
                if pending_hud is not None:
                    collect_result("hud", pending_hud_epoch, pending_hud)
                if pending is not None:
                    collect_result("full", pending_epoch, pending)
                report["end_pos"] = local_pos()
                with bridge.lock:
                    now_s = _clock_at_page(bridge, clock_state.get("page_ms"),
                                           clock_state.get("connection"))
                    if now_s is not None:
                        combat_log.observe(feed, now_s, bridge.connection)
                    final_map = feed.map_info
                report["map_final"] = None if final_map is None else {
                    "area": final_map.area, "state": final_map.state,
                    "mode": final_map.mode, "use_teams": final_map.use_teams,
                    "game_time": round(final_map.game_time, 2),
                    "state_timer": round(final_map.state_timer, 2)}
                if report.get("start_pos") and report.get("end_pos"):
                    report["displacement"] = [
                        round(b - a, 3) for a, b in zip(report["start_pos"],
                                                       report["end_pos"])]
                try:
                    report["client"] = page.evaluate(
                        "() => window.__WB3DClient ? window.__WB3DClient.stats : null")
                except Exception:
                    report["client"] = None
                try:
                    report["pointer_lock_end"] = bool(page.evaluate(
                        "() => document.pointerLockElement === "
                        "document.querySelector('canvas#unity-canvas')"))
                except Exception:
                    report["pointer_lock_end"] = False
                log({"stage": "end", "client": report.get("client"),
                     "lock": report.get("pointer_lock_end")})
                report["last_vision"] = last_vision_meta
            except (Exception, KeyboardInterrupt):
                report["failure_phase"] = progress.phase
                raise
            finally:
                stop_tick.set()
                progress.enter("browser_cleanup")
                if page is not None:
                    try:
                        page.evaluate("() => window.__WB3DClient?.releaseInputs?.()")
                    except Exception:
                        pass
                cleanup(context.close, "browser")
    except (Exception, KeyboardInterrupt) as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        phase = report.setdefault("failure_phase", progress.phase)
        detail = error_detail(exc)
        report["error"] = f"{detail['type']}: {detail['message']}"
        report["error_detail"] = {**detail, "phase": phase, "traceback": _traceback_locations(exc)}
        report["status"] = "interrupted" if interrupted else "failed"
    finally:
        progress.enter("cleanup")
        stop_tick.set()
        if tick_thread is not None and tick_thread.is_alive():
            tick_thread.join()
        cleanup(partial(pool.shutdown, wait=True, cancel_futures=True), "vision_worker")
        cleanup(partial(hud_pool.shutdown, wait=True, cancel_futures=True), "hud_worker")
        if server is not None:
            if thread is not None and thread.is_alive():
                cleanup(server.shutdown, "bridge_shutdown")
            cleanup(server.server_close, "bridge_close")
        if thread is not None and thread.is_alive():
            thread.join()
        for name in claimed_servers:
            _release_server_pid(name)
        if profile_directory is not None:
            cleanup(profile_directory.cleanup, "temporary_profile")
    update_tactical_stats()
    report.update(combat_log.report())
    if aim_log is not None:
        report["aim_metrics"] = aim_log.report(report.get("client"))
    summary = bridge.summary()
    report["bridge"] = summary
    ag_summary = summary.get("agent") or {}
    if isinstance(agent, WeaponCheckAgent):
        report["weapon_check"] = agent.result(report.get("client"))
    report["net_kills"] = ag_summary.get("net_kills")
    report["kill_log"] = ag_summary.get("kill_log")
    report["runner_timing_ms"] = {name: _latency_stats(values)
                                  for name, values in runner_timing.items()}
    for key in ("capture_draw_ms", "capture_jpeg_ms", "hud_draw_ms",
                "hud_jpeg_ms", "hud_wait_ms", "hud_interval_ms", "full_wait_ms", "vision_total_ms",
                "vision_detect_ms"):
        values = report.get(key) or []
        if values or key == "hud_interval_ms":
            report[key] = _latency_stats(values)
    if report["error"] is None and (not report["valid_ticks"] or report.get("cleanup_errors")):
        cleanup_failed = bool(report.get("cleanup_errors"))
        phase = "cleanup" if cleanup_failed else "observe"
        message = "Run cleanup failed" if cleanup_failed else "Observation produced no valid ticks"
        report["error"] = message
        report["failure_phase"] = phase
        report["error_detail"] = {"type": "RuntimeError", "message": message, "phase": phase}
    if report["error"] is not None:
        status = "interrupted" if interrupted else "failed"
    elif (report["tick_errors"] or report["vision_errors"] or ag_summary.get("tick_errors")
          or report.get("play_end") in ("map_stale", "map_changed")):
        status = "degraded"
    else:
        status = "completed"
    if status == "completed" and report.get("weapon_check", {}).get("status", "passed") != "passed":
        status = "degraded"
    report["status"] = status
    progress.enter("completed" if status == "degraded" else status, emit=False)
    if out is not None:
        try:
            _write_report(out, report)
        except OSError as exc:
            detail = error_detail(exc)
            report["output_error"] = detail
            if report["error"] is None:
                report["error"] = f"Could not publish report: {detail['message']}"
                report["failure_phase"] = "publish_report"
                report["error_detail"] = {**detail, "phase": "publish_report"}
                report["status"] = "failed"
                progress.enter("failed", emit=False)
            progress.pulse()
        else:
            progress.pulse(checkpoint=False)
            progress.partial.unlink(missing_ok=True)
    else:
        progress.pulse(checkpoint=False)
    print(json.dumps({k: v for k, v in report.items() if k != "bridge"},
                     ensure_ascii=False))
    if interrupted:
        return 143 if report["error_detail"]["type"] == "_Terminated" else 130
    return 0 if report["error"] is None else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=30,
                        help="Observation window after the HUD is ready")
    parser.add_argument("--stop-at-results", action="store_true",
                        help="Stop at results, a map change or 5 seconds without a map update")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--require-account", action="store_true",
                        help="Wait for signed-in War Brokers UI before selecting a playlist")
    parser.add_argument("--account-name", help="Require a matching signed-in display name without changing it")
    parser.add_argument("--reuse-profile", action="store_true",
                        help="Allow an existing non-empty browser profile")
    parser.add_argument("--mode", choices=MODES, default="observe")
    parser.add_argument("--fire", action="store_true",
                        help="Allow the policy fire gate (off by default)")
    parser.add_argument("--manual-assist", action="store_true",
                        help="C toggles aim and fire. Player moves, reloads and selects weapons.")
    parser.add_argument("--fullscreen", action="store_true",
                        help="Open Chromium fullscreen at the monitor's native size")
    parser.add_argument("--render-width", type=int,
                        help="Limit the game's logical width in fullscreen while filling the monitor")
    parser.add_argument("--mute-audio", action="store_true",
                        help="Mute this game client without changing the saved volume")
    parser.add_argument("--auto-navigate", action="store_true",
                        help="Allow autonomous navigation (off by default)")
    parser.add_argument("--scan", action="store_true",
                        help="With --lock and without auto-navigation, look around "
                             "in 30-degree steps when idle (aim/move/fire only)")
    parser.add_argument("--patrol", action="store_true",
                        help="With --auto-navigate and --objective-distance, "
                             "select another reachable goal after arriving")
    parser.add_argument("--assume-unprotected", action="store_true",
                        help="Treat enemies as unprotected (unconfirmed hypothesis)")
    parser.add_argument("--unprotected-by-time", action="store_true",
                        help="Allow spawn protection to expire on the policy timer")
    parser.add_argument("--tactical", action=argparse.BooleanOptionalAction, default=None,
                        help="Use tactical objectives (automatic with navigation and no fixed goal)")
    parser.add_argument("--vision", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--marks", action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument("--guided", action=argparse.BooleanOptionalAction, default=True,
                        help="Verify enemies in projected crops when marks are enabled")
    parser.add_argument("--guided-every", type=float, default=0.25,
                        help="Seconds between guided full-frame captures")
    parser.add_argument("--guided-max-targets", type=int, default=6,
                        help="Maximum detector crops per guided frame")
    parser.add_argument("--guided-strict-protection", action="store_true",
                        help="Require affirmative visual evidence that an enemy is unprotected")
    parser.add_argument("--vision-every", type=float, default=0.8,
                        help="Seconds between fast HUD-crop reads")
    parser.add_argument("--mark-every", type=float, default=1.0,
                        help="Seconds between general full-frame detections")
    parser.add_argument("--hud-debug-dir", type=Path, default=None,
                        help="Private temp folder to dump the first HUD crops")
    parser.add_argument("--plan-age-ms", type=float, default=None,
                        help="Client lease for non-fire plans (default 400 fire, 1200 others)")
    parser.add_argument("--feed-window", type=float, default=None,
                        help="Track/view freshness window (default 2.0 observe, 1.5 move, 0.5 aim/fire)")
    parser.add_argument("--tick-hz", type=float, default=10.0)
    parser.add_argument("--route-jumps", choices=("off", "single", "auto"), default="auto",
                        help="Allow checked obstacle jumps, including feedback-gated double jumps in auto")
    parser.add_argument("--check-jumps", action="store_true",
                        help="Compare two stationary hops once during safe spawn protection")
    parser.add_argument("--lock", action="store_true",
                        help="Attempt pointer lock before observation")
    parser.add_argument("--hot-reload", action="store_true",
                        help="Reload stateless route helpers, report stateful changes for restart")
    parser.add_argument("--bench", action="store_true",
                        help="Measure alternative frame capture paths once")
    parser.add_argument("--weapon-check", action="store_true",
                        help="Check guest slots, ADS, one downward shot and reload")
    parser.add_argument("--equip-sniper", action=argparse.BooleanOptionalAction, default=None,
                        help="Equip Sniper Rifle instead of secondary SCAR or, in SPEED autoplay, Shotgun")
    parser.add_argument("--equip-knife", action="store_true",
                        help="Replace Fist in melee slot 4 with the standard Knife at spawn")
    parser.add_argument("--input-test", action="store_true",
                        help="Dispatch known synthetic mouse/key events and read back 0x81")
    parser.add_argument("--calib-dir", type=Path, default=None,
                        help="Private temp folder for calibration frames (input test)")
    parser.add_argument("--objective-distance", type=float, default=None,
                        help="Set an explicit goal N metres forward after locking")
    parser.add_argument("--verbose", action="store_true",
                        help="Print safe milestone lines to stderr")
    parser.add_argument("--ready-timeout", type=float, default=120.0)
    parser.add_argument("--game-url", default="https://warbrokers.io/")
    parser.add_argument("--playlist", choices=("classic", "speed"), default="classic",
                        help="Choose Classic 8v8 or Speed 4v4 on the game page")
    parser.add_argument("--server-name", help="Join the named server directly at startup")
    parser.add_argument("--server-area", type=int, help="Required area ID for server selection")
    parser.add_argument("--server-mode", type=int, default=0,
                        help="Game mode ID for server selection")
    parser.add_argument("--expect-match-mode", type=int,
                        help="Require this mode in the actual game state before starting")
    parser.add_argument("--server-location", type=str.upper, default="EUROPE",
                        help="Region for server selection")
    parser.add_argument("--min-players", type=int, default=4,
                        help="Minimum population for server selection")
    parser.add_argument("--server-auto", action="store_true",
                        help="Select a populated server with compiled map geometry")
    parser.add_argument("--lobby-hops", action="store_true",
                        help="Allow automatic server changes during the session")
    args = parser.parse_args(argv)
    if args.marks:
        parser.error("This distribution runs without the optional vision models")
    if args.account_name is not None:
        if not args.account_name.strip():
            parser.error("--account-name cannot be empty")
        args.account_name = args.account_name.strip()
        args.require_account = True
    if args.render_width is not None and (not args.fullscreen or args.render_width < 960):
        parser.error("--render-width requires --fullscreen and a width of at least 960 pixels")
    if args.manual_assist and (not args.fire or not args.lock or args.auto_navigate or args.scan
                              or args.input_test or args.weapon_check or args.check_jumps or args.tactical
                              or args.equip_sniper or args.equip_knife or args.lobby_hops
                              or args.objective_distance is not None):
        parser.error("--manual-assist needs --mode fire --fire --lock without other controls")
    if args.equip_knife and not (args.require_account and args.fire and args.lock and not args.weapon_check):
        parser.error("--equip-knife requires --require-account --mode fire --fire --lock without --weapon-check")
    if args.equip_sniper and not (args.require_account and args.fire and args.lock and not args.weapon_check):
        parser.error("--equip-sniper requires --require-account --mode fire --fire --lock without --weapon-check")
    if args.playlist == "speed" and (args.server_name or args.server_auto or args.lobby_hops
                                    or args.server_area is not None or args.server_location != "EUROPE"):
        parser.error("Speed 4v4 uses in-game matchmaking. Remove server selection and lobby hops.")
    if args.seconds <= 0 or not math.isfinite(args.ready_timeout) or args.ready_timeout <= 0:
        parser.error("seconds and ready-timeout must be positive")
    if args.weapon_check and (not args.fire or not args.lock or args.input_test or
                              args.auto_navigate or args.scan or args.hot_reload or
                              args.lobby_hops or args.objective_distance is not None):
        parser.error("--weapon-check needs --mode fire --fire --lock without other controls")
    if args.mode == "fire" and not args.fire:
        parser.error("--mode fire requires --fire")
    if args.check_jumps and not (args.auto_navigate and args.fire and args.lock
                                 and args.route_jumps == "auto" and args.objective_distance is None):
        parser.error("--check-jumps needs --auto-navigate --fire --lock and automatic jumps")
    if args.auto_navigate and args.mode == "observe":
        parser.error("auto-navigation needs --mode aim/move/fire to execute")
    if args.scan and args.mode == "observe":
        parser.error("--scan needs --mode aim/move/fire to execute")
    if args.scan and args.auto_navigate:
        parser.error("--scan and --auto-navigate are mutually exclusive")
    if args.scan and not args.lock:
        parser.error("--scan needs --lock")
    if args.patrol and not args.auto_navigate:
        parser.error("--patrol needs --auto-navigate")
    if args.patrol and args.objective_distance is None:
        parser.error("--patrol needs --objective-distance")
    if args.patrol and args.mode == "aim":
        parser.error("--patrol needs --mode move or fire")
    if args.fire and args.mode != "fire":
        parser.error("--fire needs --mode fire to execute")
    if (not 0.1 <= args.vision_every <= 10 or not 0.5 <= args.tick_hz <= 30
            or not 0.25 <= args.mark_every <= 30 or not 0.05 <= args.guided_every <= 30):
        parser.error("Invalid vision/tick/mark rate")
    if not 1 <= args.guided_max_targets <= 64:
        parser.error("guided-max-targets must be in [1, 64]")
    if (args.min_players < 0 or not 0 <= args.server_mode <= 63
            or (args.expect_match_mode is not None and not 0 <= args.expect_match_mode <= 127)
            or (args.server_area is not None and args.server_area < 0)):
        parser.error("Invalid server population, mode or area")
    if args.plan_age_ms is not None and not 100 <= args.plan_age_ms <= 5000:
        parser.error("plan-age-ms must be in [100, 5000]")
    if args.feed_window is not None and not 0.05 <= args.feed_window <= 5.0:
        parser.error("feed-window must be in [0.05, 5]")
    if args.objective_distance is not None and not 0.5 <= args.objective_distance <= 30:
        parser.error("objective-distance must be in [0.5, 30]")
    args.no_vision = not args.vision
    if args.no_vision:
        args.marks = False
    args.no_marks = not args.marks
    return run(args)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _on_terminate)
    sys.exit(main())
