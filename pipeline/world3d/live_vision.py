"""Vision/HUD worker for the live 3D agent.

Runs the existing read-only detectors on one native 1276x720 BGR frame and
returns JSON-safe facts on the page clock.  No names, URLs or raw pixels leave
this module.  Heavy imports are delayed until the first frame so unit tests
and observation-only sessions do not load models.
"""

from __future__ import annotations

from copy import copy
import re
import time

import cv2
import numpy as np


FRAME_SHAPE = (720, 1276, 3)
HUD_CROP = {"x": 560, "y": 588, "w": 160, "h": 68}
HUD_SHAPE = (HUD_CROP["h"], HUD_CROP["w"], 3)


def error_detail(exc):
    """Keep the cause actionable without putting request URLs in diagnostics."""
    message = str(exc).partition("\n")[0]
    message = re.sub(r"\b(?:https?|wss?)://[^\s'\"<>]+", "<url>", message)
    detail = {"type": type(exc).__name__, "message": message[:400]}
    if isinstance(exc, ImportError) and exc.name:
        detail["module"] = exc.name
    return detail


def _record_error(meta, exc, prefix=""):
    detail = error_detail(exc)
    meta["error"] = prefix + detail["type"]
    meta["error_detail"] = detail


def _reloading(ammo, capacity, zero_hp):
    """Infer reload state from the observed HUD counter.

    Recording review (AR, 30-round magazine, 1276x720): a normal empty-mag
    reload shows 0/30 for ~1.5-1.7 s (matching the public 1.61 s wiki value)
    before jumping to 30/30; respawn restock shows 0/30 for ~0.4-0.7 s and
    comes with the purple protected health bar.  Other weapons also show 0
    during their reload.  ``None`` remains unknown if the counter is
    unreadable or the player is dead, keeping the fire gate closed.
    """
    if zero_hp or ammo is None or capacity is None or capacity <= 0:
        return None
    return ammo == 0


def decode_jpeg(data):
    arr = np.frombuffer(data, np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None or im.shape != FRAME_SHAPE or im.dtype != np.uint8:
        raise ValueError("Expected a native 1276x720 frame")
    return im


def decode_hud_image(data):
    arr = np.frombuffer(data, np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None or im.shape != HUD_SHAPE or im.dtype != np.uint8:
        raise ValueError("Expected the native HUD crop")
    return im


def _retry_marker(im, view, players, tips, purple_labels):
    """Recheck one marked region when the first pass missed a strong head."""
    from assist.detect import join, predict
    from assist.markers import aligned_tip, veto_allies
    from vision import iou

    labels = {(x, y) for x, y, team in tips if team == "enemy"}
    labels.update(tip[:2] for _, tip in purple_labels if tip is not None)
    if len(labels) != 1:
        return players
    (x, y), = labels
    owners = [i for i, p in enumerate(players) if aligned_tip(p, x, y)]
    if len(owners) > 1:
        return players
    if owners:
        p = players[owners[0]]
        if (p.team in ("ally", "conflict") or p.life == "likely_dead"
                or p.torso or p.exposed or p.skyline
                or (p.head and p.life == "likely_alive" and p.score >= .75)):
            return players

    # Keep the whole tag and the body below it in an in-frame crop. Use a
    # single standard model pass even when the ordinary detector found no box.
    side = 256
    left = min(max(0, x - side // 2), im.shape[1] - side)
    top = min(max(0, y - 48), im.shape[0] - side)
    patch = im[top:top + side, left:left + side]
    det = predict(patch, "skins", 320, left, top)
    checked = veto_allies(im, join(im, view, det, rmb=True), tips=tips)
    matches = [p for p in checked if aligned_tip(p, x, y)]
    if len(matches) != 1:
        return players
    p = matches[0]
    if (p.team in ("ally", "conflict") or not p.head or p.life != "likely_alive"
            or p.score < .75 or p.torso or p.exposed or p.skyline):
        return players
    # Crop and full-frame body boxes may disagree on extent. A matching
    # head still identifies an existing detection and must not be added twice.
    overlaps = [
        i for i, other in enumerate(players)
        if iou(p.body, other.body) >= .42
        or (other.head and iou(p.head, other.head) >= .42)
    ]
    if overlaps != owners:
        return players
    if not owners:
        return [*players, p]
    return [p if i == owners[0] else other for i, other in enumerate(players)]


def _read_full_hud(im):
    meta = {"weapon": None, "sight": None, "hp": None, "ammo": None,
            "capacity": None, "zero_hp": False, "reloading": None,
            "marks": 0, "players": 0, "marks_skipped": None,
            "error": None, "detect_ms": 0.0, "total_ms": 0.0}
    facts = {"marks": []}
    try:
        from assist.damage import health
        from assist.feedback import inspect_frame
        from assist.hud import view
    except Exception as exc:  # pragma: no cover - depends on optional stack
        _record_error(meta, exc)
        return facts, meta, None
    if not isinstance(im, np.ndarray) or im.shape != FRAME_SHAPE:
        meta["error"] = "shape"
        return facts, meta, None
    v = None
    try:
        v = view(im)
        meta["weapon"], meta["sight"] = v.weapon, v.sight
        h = health(im)
        meta["hp"] = h
        ev = inspect_frame(im)
        meta["ammo"], meta["capacity"] = ev.ammo, ev.capacity
        meta["zero_hp"] = bool(ev.zero_hp)
        if ev.zero_hp:
            meta["hp"] = 0
            facts["local_hp"] = 0
        elif h is not None:
            facts["local_hp"] = int(h)
        if ev.ammo is not None:
            facts["local_ammo"] = int(ev.ammo)
        # Ammo 0 with a positive magazine is the observed reload HUD state;
        # unreadable counters or death stay unknown (None) and block fire.
        reloading = _reloading(ev.ammo, ev.capacity, ev.zero_hp)
        meta["reloading"] = reloading
        facts["reloading"] = reloading
        facts["focused"] = True
        if v.weapon:
            facts["weapon"] = v.weapon
        if v.sight:
            facts["sight"] = v.sight
    except Exception as exc:
        _record_error(meta, exc)
    return facts, meta, v


def analyze_image(im, page_ms, *, with_marks=True, strict_protection=False):
    """Analyze one BGR frame; never raises for detector-level failures."""
    started = time.perf_counter()
    facts, meta, v = _read_full_hud(im)
    if with_marks:
        _full_frame_marks(im, page_ms, v, facts, meta, strict_protection=strict_protection)
    meta["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return facts, meta


def _full_frame_marks(im, page_ms, v, facts, meta, *, strict_protection=False):
    """Detect visual marks using the HUD already read from this image."""
    if meta["error"] is not None:
        return
    if meta["zero_hp"]:
        meta["marks_skipped"] = "zero_hp"
        return
    if v is None or v.weapon in (None, "", "unknown"):
        # Lobby, post-match and covered frames can contain player-shaped UI.
        meta["marks_skipped"] = "weapon"
        return

    detect_started = time.perf_counter()
    meta["vision_path"] = "full_frame"
    try:
        from assist.detect import join, live_boxes
        from assist.markers import live_markers, protection_evidence, veto_allies
        from world3d.model import marks_from_players

        det = live_boxes(im, v, rmb=True)
        players = join(im, v, det, rmb=True)
        before = players
        tips, purple_labels = live_markers(im)
        players = veto_allies(im, players, tips=tips)
        meta["players_vetoed"] = sum(
            a.team != b.team for a, b in zip(before, players))
        try:
            players = _retry_marker(im, v, players, tips, purple_labels)
        except Exception as exc:
            # The optional crop must not discard the first-pass marks.
            meta["marker_retry_error"] = type(exc).__name__
            meta["marker_retry_error_detail"] = error_detail(exc)
        meta["players"] = len(players)
        evidence = protection_evidence(
            im, players, tips=tips, purple_labels=purple_labels)

        def as_enemy(player):
            row = copy(player)
            row.team = "enemy"
            return row

        # A single-owner bar and diamond supply a team vote after allied
        # evidence has been checked. Nearby purple alone is only a veto.
        players = [
            (as_enemy(player)
             if player.team == "unknown" and confirmed_enemy
             else player)
            for player, (_, confirmed_enemy) in zip(players, evidence, strict=True)
        ]
        marks = marks_from_players(
            players, page_ms / 1000.0, [protected for protected, _ in evidence])
        if strict_protection:
            marks = [m for m in marks if m.protected is not None]
        meta["marks"] = len(marks)
        meta["protected_marks"] = sum(m.protected is True for m in marks)
        meta["unprotected_marks"] = sum(m.protected is False for m in marks)
        stats = {}
        for p in players:
            if not p.head:
                key = "no_head"
            elif p.torso or p.exposed or p.skyline:
                key = "exposed" if p.exposed else (
                    "torso" if p.torso else "skyline")
            elif p.life != "likely_alive":
                key = "not_alive"
            elif p.score < .75:
                key = "low_score"
            elif p.team == "ally":
                key = "ally"
            elif p.team == "conflict":
                key = "conflict"
            else:
                key = "kept:" + str(p.team)
            stats[key] = stats.get(key, 0) + 1
        meta["mark_stats"] = stats
        facts["marks"] = [
            {"head": list(m.head), "team": m.team, "alive": bool(m.alive),
             "at_ms": page_ms, "protected": m.protected}
            for m in marks
        ]
    except Exception as exc:
        _record_error(meta, exc, "detect:")
    meta["detect_ms"] = round((time.perf_counter() - detect_started) * 1000, 1)


def analyze_guided(im, page_ms, camera, targets, *, strict_protection=False,
                   max_targets=8, input_size=320, allow_full_frame=False):
    """Read the HUD and verify projected targets on a frozen full frame."""
    started = time.perf_counter()
    facts, meta, v = _read_full_hud(im)
    meta.update(guided=True, mark_assoc=0, guided_stats={})
    green_scope = v is not None and v.sight == "green"
    if meta["zero_hp"]:
        meta["marks_skipped"] = "zero_hp"
    elif meta["error"] is None and (green_scope or (allow_full_frame and (camera is None or not targets))):
        meta["guided"] = False
        _full_frame_marks(im, page_ms, v, facts, meta, strict_protection=strict_protection)
    elif meta["error"] is None and (camera is None or not targets):
        meta["marks_skipped"] = "context"
    elif meta["error"] is None:
        detect_started = time.perf_counter()
        meta["vision_path"] = "guided"
        try:
            from .guided_vision import detect_guided

            marks, stats = detect_guided(
                im, camera, targets, strict_protection=strict_protection,
                max_targets=max_targets, input_size=input_size)
            # Projection uses the server clock. Wire facts use the original
            # page timestamp so the bridge can map it for the active stream.
            facts["marks"] = [
                {"head": list(m.head), "team": m.team, "alive": bool(m.alive),
                 "at_ms": page_ms, "protected": m.protected, "uid": m.uid}
                for m in marks
            ]
            meta.update(marks=len(marks), mark_assoc=len(marks), guided_stats=stats,
                        mark_stats=stats.get("reasons", {}),
                        protected_marks=sum(m.protected is True for m in marks),
                        unprotected_marks=sum(m.protected is False for m in marks))
        except Exception as exc:
            _record_error(meta, exc, "detect:")
        meta["detect_ms"] = round((time.perf_counter() - detect_started) * 1000, 1)
        if allow_full_frame and not facts["marks"] and meta["error"] is None:
            guided_ms = meta["detect_ms"]
            _full_frame_marks(im, page_ms, v, facts, meta, strict_protection=strict_protection)
            if meta["vision_path"] == "full_frame":
                meta.update(guided=False, vision_path="guided_then_full_frame")
                meta["detect_ms"] = round(guided_ms + meta["detect_ms"], 1)
    meta["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return facts, meta


def analyze_hud_crop(crop, page_ms):
    """Read HP/ammo/zero-HP from a small bottom-centre HUD crop.

    The crop is pasted into a black native frame so the existing detectors,
    which use native coordinates, can read it without capturing the scene.
    Weapon identity and enemy marks are deliberately left to the full-frame
    worker; this path only supplies fresh local counters.
    """
    started = time.perf_counter()
    meta = {"hp": None, "ammo": None, "capacity": None, "zero_hp": False,
            "reloading": None, "error": None, "total_ms": 0.0}
    facts = {"reloading": None, "focused": True}
    if (not isinstance(crop, np.ndarray) or crop.shape != HUD_SHAPE
            or crop.dtype != np.uint8):
        meta["error"] = "shape"
        meta["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return facts, meta
    try:
        from assist.damage import health
        from assist.feedback import inspect_frame

        frame = np.zeros(FRAME_SHAPE, np.uint8)
        x, y, w, h = (HUD_CROP[k] for k in ("x", "y", "w", "h"))
        frame[y:y + h, x:x + w] = crop
        hp = health(frame)
        ev = inspect_frame(frame)
        meta["ammo"], meta["capacity"] = ev.ammo, ev.capacity
        meta["zero_hp"] = bool(ev.zero_hp)
        if ev.zero_hp:
            meta["hp"] = 0
            facts["local_hp"] = 0
        else:
            meta["hp"] = hp
            if hp is not None:
                facts["local_hp"] = int(hp)
        if ev.ammo is not None:
            facts["local_ammo"] = int(ev.ammo)
        reloading = _reloading(ev.ammo, ev.capacity, ev.zero_hp)
        meta["reloading"] = reloading
        facts["reloading"] = reloading
    except Exception as exc:
        _record_error(meta, exc)
    meta["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return facts, meta


def analyze_jpeg(data, page_ms, *, with_marks=True):
    started = time.perf_counter()
    im = decode_jpeg(data)
    facts, meta = analyze_image(im, page_ms, with_marks=with_marks)
    meta["decode_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return facts, meta
