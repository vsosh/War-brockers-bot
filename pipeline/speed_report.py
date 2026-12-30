"""Publish local, anonymous SPEED match summaries without touching the browser."""
import argparse
from collections import defaultdict
import math
from datetime import datetime
import html
import json
from pathlib import Path
import time

from compare_world_aim import _summarize
from world3d.server_browser import area_map_names
from world3d.weapon_control import OPENING_RIFLES


def stationary_windows(trace):
    """Count observed seconds of movement commands with little displacement."""
    windows = defaultdict(list)
    for r in trace:
        windows[int((r["t"] - trace[0]["t"]) // 1000)].append(r)
    stationary = total = 0
    for rows in windows.values():
        if any(r["reason"] == "dead" for r in rows):
            continue
        moving = [r for r in rows if r["action"] == "navigate" and r["keys"] and r["pos"]
                  and r["va"] is not None and 0 <= r["va"] < .35]
        if len(moving) < 4 or moving[-1]["t"] - moving[0]["t"] < 550:
            continue
        total += 1
        stationary += all(math.dist(r["pos"], moving[0]["pos"]) < .45 for r in moving)
    return stationary, total


def by_motion(ticks, shots=None):
    if not any(k.startswith("samples_") for k in ticks):
        return {}
    return {kind: dict(samples=ticks.get("samples_"+kind,0),
                       aligned=ticks.get("aligned_"+kind,0),
                       plans=ticks.get("fire_"+kind+"_target",0),
                       presses=(sum(s.get("motion")==kind for s in shots)
                                if shots is not None else None))
            for kind in ("still", "moving", "vertical")}


def aim_zones(ticks, shots=None):
    return {zone: dict(plans=ticks.get("aimed_" + zone, 0),
                       presses=None if shots is None else sum(s.get("aim_zone") == zone for s in shots))
            for zone in ("head", "crouched", "fallback")} if any(
                k.startswith("aimed_") for k in ticks) else {}


def aim_details(ticks, shots=None, inputs=None):
    motion, zones = by_motion(ticks, shots), aim_zones(ticks, shots)
    if shots is None and inputs and inputs.get("breakdown"):
        for field, groups in (("motion",motion), ("aim_zone",zones)):
            counts = inputs["breakdown"].get(field) or {}
            for name, row in groups.items():
                row["presses"] = counts.get(name,0)
    return dict(by_motion=motion, aim_zones=zones)


def automatic_details(ticks, counters):
    return dict(long_holds=counters.get("long_holds"), renewals=counters.get("renewals"),
                continued=counters.get("continued"), timeouts=counters.get("timeouts"),
                reload_plans=ticks.get("reload_plans", 0), reload_presses=counters.get("reload_presses"),
                reload_refills=ticks.get("reload_refills", 0), partial_refills=ticks.get("reload_partial_refills", 0),
                reload_confirmed=counters.get("reload_confirmed"), partial_confirmed=counters.get("partial_confirmed"),
                near_samples=ticks.get("near_samples", 0), near_scoped=ticks.get("near_scoped", 0),
                near_view_samples=ticks.get("near_view_samples"), near_zoomed=ticks.get("near_zoomed"),
                near_iron=ticks.get("near_iron"),
                knife_strikes=ticks.get("knife_strikes", 0),
                close_samples=ticks.get("close_samples", 0), close_fire=ticks.get("close_fire", 0),
                close_scoped=ticks.get("close_scoped", 0), reload_jumps=ticks.get("reload_jumps", 0))


def rifle_ranges(shots):
    """Bucket only actual AR button-down events, never hold renewals."""
    groups = {name:dict(presses=0, ads=0, hip=0, holds=0, longest_ms=0)
              for name in ("До 6 м", "6–16 м", "Свыше 16 до 20 м", "20–50 м", "Свыше 50 м")}
    for s in shots:
        d = s.get("distance")
        if (s.get("input_ms") is None or s.get("weapon") != "ar_rifle"
                or d is None or not math.isfinite(d) or d < 0):
            continue
        label = ("До 6 м" if d < 6 else "6–16 м" if d <= 16 else "Свыше 16 до 20 м" if d < 20
                 else "20–50 м" if d <= 50 else "Свыше 50 м")
        row = groups[label]
        row["presses"] += 1
        row["ads"] += s.get("ads") is True
        row["hip"] += s.get("ads") is False
        if s.get("sustain") and s.get("held_ms") is not None:
            row["holds"] += s["held_ms"] >= s["cooldown_ms"]
            row["longest_ms"] = max(row["longest_ms"], s["held_ms"])
    return groups if any(g["presses"] for g in groups.values()) else {}


def live_sniper(ticks, inputs, slots):
    by_weapon = (inputs.get("breakdown") or {}).get("weapon")
    return dict(available=any(w in OPENING_RIFLES for w in slots) if slots else None,
                plans=ticks.get("sniper_fire_plans", 0),
                steady=inputs.get("steady"), breath_skips=inputs.get("breath_skips"),
                presses=None if by_weapon is None else sum(by_weapon.get(name, 0)
                                                           for name in OPENING_RIFLES.values()),
                rounds=ticks.get("sniper_rounds", 0))


def sniper_details(aim, events, trace, kill_log=None):
    """Pair physical slot keys and trigger presses with fresh server samples."""
    plans = [s for s in aim.get("shots", ()) if s.get("weapon") in OPENING_RIFLES.values()]
    magazine = aim.get("magazine", ())
    presses = [s for s in plans if s.get("input_ms") is not None]
    # Match plan and kill on the monotonic clock. Cut the observation off
    # before the next delivered shot, even if an AR fires at the same target.
    credited = set()
    if kill_log is not None:
        for s in presses:
            if s.get("at") is None or s.get("target") is None:
                continue
            start = s["at"] + max(0., s["input_ms"]-s.get("at_ms", s["input_ms"]))/1000.
            stop = min([start+1.] + [q["at"] for q in aim.get("shots", ())
                                     if q.get("input_ms") is not None and q.get("at", 0) > s["at"]])
            if any(k.get("mine") and k.get("victim") == s["target"]
                   and start <= k["at"] < stop for k in kill_log):
                credited.add(s["seq"])
    stats = dict(plans=len(plans), presses=len(presses) if events is not None else None,
                 credited=len(credited) if kill_log is not None and events is not None else None,
                 breath_skips=sum(e["action"] == "breath_skip" for e in events) if events is not None else None,
                 steady=sum((s.get("breath_ms") or 0) >= 80 and s.get("movement") == []
                            and s.get("ads") is True for s in presses)
                        if any("requested_breath" in s for s in plans) else None,
                 scoped=sum(s.get("ads") is True for s in presses) if events is not None else None,
                 rounds=sum(m["before"] - m["after"] for m in magazine if m["weapon"] in OPENING_RIFLES),
                 attempts=[])
    if not events or not any(r.get("reason") == "sniper_draw" for r in trace):
        return stats
    by_seq = {r["seq"]: r for r in trace if r.get("seq") is not None}
    shots = {s["seq"]: s for s in aim.get("shots", ()) if s.get("input_ms") is not None}
    keys = [e for e in events if e["action"].startswith("Digit") or e["action"] == "fire"]

    def spent(shot, code):
        # Delayed magazine reports can arrive after the deadline for
        # starting the follow-up. Give each press its own observation window.
        stop = shot["input_ms"] + 600
        for event in keys:
            if event["at"] <= shot["input_ms"]:
                continue
            if event["at"] > stop:
                break
            if (event["action"] != "fire"
                    or shots.get(event["seq"], {}).get("target") != shot.get("target")):
                stop = event["at"]
                break
        return any(m["epoch"] == shot["epoch"] and m["weapon"] == code
                   and shot["input_ms"] < m["at_ms"] <= stop
                   and m["before"] > m["after"] for m in magazine)

    for i, key in enumerate(keys):
        draw = by_seq.get(key["seq"], {})
        if (draw.get("reason") != "sniper_draw" or key["action"] != f'Digit{draw.get("slot")}'
                or draw.get("generation") is None or draw.get("weapon") is None):
            continue
        generation = draw["generation"]
        row = dict(seq=key["seq"], distance=draw.get("distance"), equipped=False, ready=False,
                   draw_ms=key["at"], shot_ms=None, return_ms=None,
                   return_reason=None, ar_equipped=False, sniper_spent=False, ar_spent=False,
                   scoped=False, same_target_ms=None, later_same_target_ms=None, retargeted=False)
        stats["attempts"].append(row)
        opening = back = None
        stop = key["at"] + 4500
        for event in keys[i+1:]:
            frame = by_seq.get(event["seq"], {})
            if frame.get("generation") != generation or event["at"] > stop:
                break
            if event["action"] != "fire":
                if (back is not None or not frame.get("reason", "").startswith("sniper_")
                        or frame["reason"] == "sniper_draw"
                        or event["action"] != f'Digit{frame.get("slot")}'):
                    stop = event["at"]
                    break
                back = event
                row["return_reason"] = frame["reason"]
                row["return_ms"] = event["at"] - key["at"]
                stop = opening["input_ms"] + 5000 if opening else back["at"] + 2000
                continue
            shot = shots.get(event["seq"])
            if not shot or not shot.get("epoch") or shot["epoch"][-1] != generation:
                break
            code = frame.get("weapon")
            if not back and code in OPENING_RIFLES and shot["weapon"] == OPENING_RIFLES[code]:
                opening = shot
                row.update(shot_seq=event["seq"], distance=opening.get("distance"),
                           breath_ms=opening.get("breath_ms"),
                           credited=event["seq"] in credited if kill_log is not None else None,
                           shot_ms=event["at"] - key["at"],
                           scoped=opening.get("ads") is True, sniper_spent=spent(opening, code))
            elif back:
                if (opening and row["return_reason"] == "sniper_followup" and code == 0
                        and shot["weapon"] == "ar_rifle" and opening["epoch"] == shot["epoch"]
                        and opening.get("target") is not None and shot.get("target") is not None):
                    delta = shot["input_ms"] - opening["input_ms"]
                    if opening["target"] != shot["target"]:
                        row["retargeted"] = True
                    elif 0 < delta <= 2500:
                        row.update(same_target_ms=round(delta), ar_spent=spent(shot, 0))
                    elif 2500 < delta <= 5000:
                        # Keep late shots separate. A reused player ID after
                        # a gap in tracking is not evidence of a follow-up.
                        tracking = [r for r in trace if back["at"] < r["t"] < event["at"]]
                        times = [back["at"], *(r["t"] for r in tracking), event["at"]]
                        if (all(r.get("target") == opening["target"] and r.get("generation") == generation
                                for r in tracking) and max(b-a for a, b in zip(times, times[1:])) <= 350):
                            row.update(later_same_target_ms=round(delta), ar_spent=spent(shot, 0))
                stop = event["at"] + 20
                break
        for frame in trace:
            if frame.get("generation") != generation or not key["at"] < frame["t"] <= stop:
                continue
            if not back or frame["t"] <= back["at"]:
                if frame.get("weapon") in OPENING_RIFLES:
                    row["equipped"] = True
                    row["ready"] |= bool(frame.get("ammo"))
            elif frame.get("weapon") == 0:
                row["ar_equipped"] = True
    return stats


def reload_details(aim):
    rows = []
    for r in aim.get("reloads", ()):
        if (r.get("input_ms") is None or "refill_ms" not in r or "started_ms" not in r
                or r["input_ms"] > r["started_ms"] + 1):
            continue
        rows.append(dict(before=r["before"], after=r["after"],
                         seconds=round((r["refill_ms"] - r["input_ms"]) / 1000, 2)))
    return rows


def stream_stats(decoder, nav, waiting, requests, respawns):
    decoder = decoder or {}
    diag = decoder.get("diagnostics", {})
    return dict(version=decoder.get("version"), version_mismatch=diag.get("version_mismatch", 0),
                ambiguous_drops=diag.get("ambiguous_frame_dropped", 0),
                await_server=waiting, spawn_requests=requests, respawns=respawns,
                ladders={key[7:]: value for key, value in nav.items() if key.startswith("ladder_")},
                jump_starts=nav.get("jump_start", 0), jump_landings=nav.get("jump_landed", 0),
                second_jump_plans=nav.get("jump_second", 0), boosts=nav.get("jump_boost_confirmed", 0),
                jump_failures=nav.get("jump_failed", 0), jump_interrupts=nav.get("jump_interrupted", 0),
                faster_walks=nav.get("jump_walk_faster", 0),
                deferred=nav.get("pursuit_deferred", 0), no_forward=nav.get("no_free_forward_keys", 0))


def observed_deaths(data):
    """Prefer server state. Count at most one dead plan per life in old captures."""
    if data.get("local_deaths") is not None:
        return data["local_deaths"]
    deaths = 0
    down = False
    for event in data.get("lifecycle", ()):
        if event.get("kind") == "world_reset":
            down = False
        elif event.get("reason") == "dead" and not down:
            deaths += 1
            down = True
    return deaths


def confirmed_account(data):
    """Report only the type of check, without retaining any account name."""
    if data.get("account_header_confirmed") is True:
        return "Вход и имя" if data.get("account_name_confirmed") is True else "Вход"
    return None


def finished(path, data):
    report = _summarize(path, data)
    aim = data.get("aim_metrics") or {}
    shots = [s for s in aim.get("shots", ()) if s.get("input_ms") is not None]
    moving = [s for s in shots if s.get("movement")]
    measured = [s for s in moving if s.get("speed_xz") is not None]
    compared = [s for s in shots if s.get("keys") is not None and s.get("movement") is not None]
    agent = (data.get("bridge") or {}).get("agent") or {}
    nav = agent.get("nav_debug") or {}
    controls = report["controls"] or {}
    still, walking = stationary_windows(data.get("trace") or [])
    ticks = aim.get("ticks", {})
    latest = data.get("live_inputs") or (data.get("match_progress") or {}).get("inputs") or {}
    events = (data.get("client") or {}).get("jumpEvents")
    jump_seqs = {r.get("seq") for r in (data.get("trace") or ())
                 if r.get("jump") and r.get("action") == "navigate" and r.get("seq") is not None
                 and r.get("reason") in ("jump_start", "jump_second")}
    partial = report["inputs"] is None
    state = report["play_end"] or data.get("status")
    if data.get("status") == "failed":
        state = ("closed" if (data.get("error_detail") or {}).get("type") == "TargetClosedError"
                 else "failed")
    return dict(game=int(path.stem.split("-")[1]), state=state, account=confirmed_account(data),
                status=data.get("status"),
                **stream_stats(agent.get("decoder"), nav, data.get("plan_reasons", {}).get("await_server", 0),
                               data.get("respawn_clicks"), len(data.get("respawn_latencies_s") or ())),
                **aim_details(ticks, None if partial else shots, latest),
                **automatic_details(ticks, latest if partial else aim),
                sniper=sniper_details(aim, (data.get("client") or {}).get("weaponEvents"),
                                       data.get("trace") or (), data.get("kill_log")),
                jump_presses=None if events is None else sum(e.get("seq") in jump_seqs for e in events),
                refills=reload_details(aim),
                rifle_ranges=rifle_ranges(shots) if not partial and aim.get("long_holds") is not None else {},
                cancelled=nav.get("pursuit_cancelled"),
                map=report["map_start"], seconds=report["play_seconds"],
                kills=report["kill_events"], score_gain=report["local_kill_increases"],
                mine=len(report["credited_victims"]),
                deaths=observed_deaths(data),
                aligned=ticks.get("aligned_samples"), cooling=ticks.get("aligned_cooling", 0),
                blocked=ticks.get("held_obstructed"),
                missed_ray=ticks.get("quantized_miss", 0), plans=report["fire_plans"],
                presses=latest.get("presses") if partial else report["inputs"],
                partial_inputs=partial, rounds=report["observed_rounds"],
                skips=latest.get("skips") if partial else report["cooldown_skips"],
                early=None if partial else report["early"],
                min_interval=report["min_repeat_ms"], moving=None if partial else len(moving),
                measured=None if partial else len(measured),
                moving_fast=None if partial else sum(s["speed_xz"] > 1 for s in measured),
                mismatches=sum(sorted("Key"+k.upper() for k in s["keys"]) != sorted(s["movement"])
                               for s in compared) if compared else None,
                unlocked=controls.get("unlocked_pct"),
                unlocked_fire=(latest.get("unlocked_fire") if partial else
                               controls["by_action"].get("fire", {}).get("unlocked", 0)
                               if "by_action" in controls else None),
                stationary=still, navigation_windows=walking,
                stalled_pct=round(100*still/walking, 1) if walking else None,
                static=report["static_pct"], escapes=nav.get("stuck_escape", 0),
                route_errors=nav.get("route_error", 0), errors=data.get("tick_errors"),
                recoveries=sum(e.get("resolved") in ("menu","reclick_js","refocus_js","full_relock_js")
                               for e in (data.get("yaw_recoveries") or ())),
                unresolved=report["unresolved_yaw"])


def current(path, data):
    match = data.get("match") or {}
    inputs = match.get("inputs") or {}
    aim = match.get("aim_motion") or {}
    return dict(game=int(path.stem.split("-")[1]), state=data.get("phase", "starting"),
                account=confirmed_account(data),
                **stream_stats(match.get("decoder"), match.get("nav") or {}, match.get("await_server"),
                               match.get("spawn_requests"), match.get("respawns")),
                map=area_map_names().get(match.get("area")), remaining=match.get("remaining_s"),
                **aim_details(aim, inputs=inputs),
                sniper=live_sniper(aim, inputs, match.get("slots")),
                **automatic_details(aim, inputs), rounds=match.get("rounds"),
                ammo=match.get("ammo"), capacity=match.get("capacity"), reloading=match.get("reloading"),
                cancelled=(match.get("nav") or {}).get("pursuit_cancelled"),
                aligned=aim.get("aligned_samples"), cooling=aim.get("aligned_cooling", 0),
                missed_ray=aim.get("quantized_miss", 0), blocked=aim.get("held_obstructed", 0),
                kills=match.get("kills"), deaths=match.get("deaths"), plans=match.get("fire_plans"),
                presses=inputs.get("presses"), skips=inputs.get("skips"),
                unlocked_fire=inputs.get("unlocked_fire"), errors=data.get("tick_errors"),
                escapes=(match.get("nav") or {}).get("stuck_escape", 0))


def collect(root, cache):
    rows = []
    for path in sorted(root.glob("game-*.json")):
        try:
            stamp = path.stat().st_mtime_ns
            if path in cache and cache[path][0] == stamp:
                rows.append(cache[path][1])
                continue
            data = json.loads(path.read_text())
            if data.get("status") or data.get("play_end"):
                row = finished(path, data)
                cache[path] = stamp, row
            else:
                partial = path.with_suffix(".json.partial")
                row = current(path, json.loads(partial.read_text()) if partial.exists() else {})
            rows.append(row)
        except (OSError, json.JSONDecodeError):
            continue  # An atomic final report may have replaced the partial in this poll.
    return rows


def completed_totals(rows):
    completed = [r for r in rows if r["state"] == "results"]
    kills = sum(r.get("kills") or 0 for r in completed)
    deaths = sum(r.get("deaths") or 0 for r in completed)
    return dict(matches=len(completed), kills=kills, deaths=deaths,
                kd=round(kills/deaths, 2) if deaths else None)


def descent_rows(rows):
    """Keep unknown entry and cancellation counts distinct from observed zeroes."""
    for game in rows:
        nav = game.get("ladders", {})
        if nav.get("descent_start"):
            yield (game["game"], game["map"], nav["descent_start"], nav.get("descent_entry"),
                   nav.get("descent_fall", 0), nav.get("descended", 0), nav.get("descent_interrupted"))


def render(rows, stamp):
    totals = completed_totals(rows)
    columns = dict(game="№", map="Карта", state="Этап", account="Подтверждено", remaining="Осталось, с", kills="Устранения",
                   score_gain="Прирост счётчика", deaths="Смерти", plans="Планы", presses="Нажатия", long_holds="Удержания⁵",
                   rounds="Расход⁶", reload_presses="Клавиша R", partial_confirmed="Дозарядки⁷", moving="С WASD",
                   moving_fast="С WASD и >1 м/с", skips="Отсечено КД", early="Ранние",
                   unlocked_fire="Огонь отклонён¹", static="Камера², %", stalled_pct="Стоит³, %", escapes="Обходы",
                   deferred="Погонь отложено", await_server="Ждёт данные⁴", version_mismatch="Сбои версии")
    def cell(value):
        return html.escape(str(value)) if value is not None else "—"
    header = ''.join(f'<th>{v}</th>' for v in columns.values())
    def value(r,k):
        if k == "presses" and r.get("partial_inputs") and r.get(k) is not None:
            return "≥" + cell(r[k])
        return cell(r.get(k))
    body = ''.join('<tr>'+''.join(f'<td>{value(r,k)}</td>' for k in columns)+'</tr>'
                   for r in reversed(rows))
    latest = next((r for r in reversed(rows) if r.get("by_motion") or r.get("aligned")), None)
    detail = ""
    if latest:
        detail = (f'<p>Запуск №{cell(latest["game"])} · Цель в допуске {cell(latest["aligned"] or 0)} тактов · '
                  f'Планы огня {cell(latest["plans"])} · Ожидание КД {cell(latest["cooling"])} · '
                  f'Расчётный промах {cell(latest["missed_ray"])} · Преграда {cell(latest["blocked"])}</p>')
        rifle = latest.get("sniper") or {}
        if rifle.get("available") or rifle.get("plans") or rifle.get("attempts"):
            detail += (f'<p>Снайперская винтовка · Команды огня {cell(rifle["plans"])}'
                       f' · Нажатия {cell(rifle["presses"])} · Расход по магазину {cell(rifle["rounds"])}'
                       f' · С Shift без WASD {cell(rifle.get("steady"))}</p>')
        if latest.get("jump_starts") or latest.get("faster_walks"):
            detail += (f'<p>Прыжки на маршруте · Попытки {cell(latest["jump_starts"])}'
                       f' · Нажатия пробела {cell(latest.get("jump_presses"))}'
                       f' · Вторые команды {cell(latest["second_jump_plans"])}'
                       f' · Повторные подъёмы {cell(latest["boosts"])}'
                       f' · Приземления в цели {cell(latest["jump_landings"])}'
                       f' · Неудачи {cell(latest["jump_failures"])}'
                       f' · Прерывания {cell(latest["jump_interrupts"])}'
                       f' · Быстрее пешком {cell(latest["faster_walks"])}</p>')
    if latest and latest.get("by_motion"):
        if latest.get("reload_presses") is not None:
            if latest.get("capacity"):
                detail += (f'<p>Магазин · {cell(latest["ammo"])} / {cell(latest["capacity"])}'
                           + (' · идёт перезарядка' if latest.get("reloading") else '') + '</p>')
            detail += (f'<p>Команды перезарядки · {latest["reload_plans"]} · Нажатия R · {latest["reload_presses"]}'
                       f' · Пополнения по серверу · {latest["reload_refills"]}'
                       f' · До опустошения магазина · {latest["partial_refills"]}</p>'
                       f'<p>До 16 м · Замеры цели · {latest["near_samples"]}'
                       f' · Запросы приближения · {latest["near_scoped"]} · Команды удара ножом · {latest["knife_strikes"]}</p>')
            if latest.get("near_view_samples"):
                detail += (f'<p>Фактическое приближение до 16 м · {latest["near_zoomed"]} из '
                           f'{latest["near_view_samples"]} свежих замеров камеры</p>')
        if latest.get("long_holds") is not None:
            detail += (f'<p>Удержания дольше интервала AR · {cell(latest["long_holds"])}'
                       f' · Продления {cell(latest["renewals"])} · Остановлены таймером {cell(latest["timeouts"])}'
                       f' · Расход по магазину {cell(latest.get("rounds"))}</p>'
                       f'<p>Ближе 6 м · {latest["close_samples"]} тактов с целью'
                       f' · {latest["close_fire"]} команд огня · {latest["close_scoped"]} тактов с приближением'
                       f' · {latest["reload_jumps"]} команд прыжка при перезарядке</p>')
        zones = latest.get("aim_zones")
        if zones:
            detail += '<p>Точка прицеливания (планы / нажатия)'
            for key, label in (("head","Голова"),("crouched","Присевшая цель"),("fallback","Запасная точка")):
                detail += f' · {label} {cell(zones[key]["plans"])} / {cell(zones[key]["presses"])}'
            detail += '. Серверные попадания в голову не измеряются.</p>'
        detail += f'<p>Отменено преследований · {cell(latest.get("cancelled"))}</p>'
        detail += '<table><tr><th>Цель</th><th>Замеры</th><th>В допуске</th><th>Доля, %</th><th>Планы огня</th><th>Нажатия</th></tr>'
        for kind, title in (("still","Почти неподвижна"), ("moving","Движется по горизонтали"),
                            ("vertical","Подъём или падение")):
            item = latest["by_motion"][kind]
            pct = round(100*item["aligned"]/item["samples"], 1) if item["samples"] else None
            detail += '<tr><td>'+title+'</td>'+''.join(
                f'<td>{cell(v)}</td>' for v in (item["samples"],item["aligned"],pct,item["plans"],item["presses"]))+'</tr>'
        detail += '</table><p>Вертикальное движение свыше 1,2 м/с включает прыжки, падения и перепады высоты.</p>'
    climbs = [r for r in rows if r.get("ladders", {}).get("start")]
    if climbs:
        detail += ('<h2>Вертикальные лестницы</h2>'
                   '<table><tr><th>Партия</th><th>Карта</th><th>Подходы</th><th>У входа</th>'
                   '<th>Команды подъёма</th><th>Набор высоты</th><th>Выходы наверх</th>'
                   '<th>Остановки без прогресса</th><th>Прерывания подъёма и спуска</th></tr>')
        for game in climbs[-6:][::-1]:
            fields = [game["game"], game["map"]] + [game["ladders"].get(k, 0) for k in
                      ("start", "at_base", "engage", "rise", "landed", "stalled", "interrupted")]
            detail += '<tr>' + ''.join(f'<td>{cell(v)}</td>' for v in fields) + '</tr>'
        detail += ('</table><p>Набор высоты требует промежуточного замера сервера выше входа на 0,7 м. '
                   'Выход засчитывается после устойчивого положения на верхней площадке.</p>')
    descents = list(descent_rows(rows))
    if descents:
        detail += ('<h2>Спуски через проёмы</h2>'
                   '<table><tr><th>Партия</th><th>Карта</th><th>Подходы</th><th>Шаги с края</th>'
                   '<th>Снижения</th><th>Приземления</th><th>Прерывания спуска</th></tr>')
        for fields in reversed(descents[-6:]):
            detail += '<tr>' + ''.join(f'<td>{cell(v)}</td>' for v in fields) + '</tr>'
        detail += ('</table><p>Подход может прерваться при встрече с противником. '
                   'Приземление требует снижения и устойчивой опоры по данным сервера.</p>')
    scoped = [r for r in rows if r["state"] == "results" and (r.get("sniper") or {}).get("attempts")]
    if scoped:
        detail += ('<h2>Снайперская винтовка и переход на автомат</h2>'
                   '<table><tr><th>Партия</th><th>Карта</th><th>Винтовка выбрана / запросы</th>'
                   '<th>С оптикой / нажатия</th><th>С Shift без WASD</th><th>Расход⁶</th>'
                   '<th>Устранения за 1 с</th><th>Возвраты на AR</th>'
                   '<th>AR до 2,5 с</th><th>AR позже</th><th>Расход из обоих по одной цели</th></tr>')
        for game in scoped[-6:][::-1]:
            rifle = game["sniper"]
            tries = rifle["attempts"]
            same = [a for a in tries if a["same_target_ms"] is not None]
            late = [a for a in tries if a["later_same_target_ms"] is not None]
            fields = (game["game"], game["map"], f'{sum(a["equipped"] for a in tries)} / {len(tries)}',
                      f'{rifle["scoped"]} / {rifle["presses"]}', rifle.get("steady"), rifle["rounds"],
                      rifle.get("credited"),
                      sum(a["ar_equipped"] for a in tries), len(same), len(late),
                      sum(a["sniper_spent"] and a["ar_spent"] for a in same + late))
            detail += '<tr>' + ''.join(f'<td>{cell(v)}</td>' for v in fields) + '</tr>'
        detail += ('</table><p>Запросы учитываются по нажатиям клавиш смены слота. Выбор оружия подтверждает сервер. '
                   'Для той же цели учитывается первое нажатие AR в той же жизни до 2,5 с после выстрела '
                   'винтовки. Отдельно показаны более поздние нажатия до 5 с при непрерывном сопровождении. '
                   'Shift учитывается при удержании от 80 мс с оптикой без WASD. '
                   'Устранения учитываются по журналу за первую секунду по выбранной цели до следующего '
                   'нажатия огня. Оружие устранения в журнале не указано. '
                   'Расход подтверждает стрельбу, но не попадание.</p>')
        last = scoped[-1]
        reason = dict(sniper_lost="Цель потеряна", sniper_close="Ближний бой", sniper_empty="Пустой магазин",
                      sniper_timeout="Время вышло", sniper_cleared="Цель выбыла", sniper_followup="После выстрела")
        detail += (f'<details open><summary>Смена оружия в партии №{cell(last["game"])}</summary>'
                   '<table><tr><th>Попытка</th><th>Дальность, м</th><th>До выстрела, мс</th>'
                   '<th>Shift до огня, мс</th><th>Причина возврата</th><th>До клавиши AR, мс</th><th>Между выстрелами, мс</th></tr>')
        for n, a in enumerate(last["sniper"]["attempts"], 1):
            follow = a["same_target_ms"] or a["later_same_target_ms"]
            fields = (n, a["distance"], a["shot_ms"], a.get("breath_ms"), reason.get(a["return_reason"]),
                      a["return_ms"], "Другая цель" if a["retargeted"] else follow)
            detail += '<tr>' + ''.join(f'<td>{cell(v)}</td>' for v in fields) + '</tr>'
        detail += ('</table><p>Время до выстрела и до клавиши AR отсчитывается от выбора винтовки. Последний интервал '
                   'измерен между нажатиями огня по той же цели. Дальность дана при выстреле или, '
                   'если его не было, при выборе слота.</p></details>')
    loaded = next((r for r in reversed(rows) if r["state"] == "results" and r.get("refills")), None)
    if loaded:
        detail += f'<h2>Подтверждённые перезарядки · партия №{cell(loaded["game"])}</h2><p>'
        detail += ' · '.join(f'{r["before"]} → {r["after"]} за {r["seconds"]:.2f} с'.replace('.', ',')
                             for r in loaded["refills"])
        detail += '</p><p>Время от нажатия R до наблюдаемого пополнения включает задержку сервера.</p>'
    ended = next((r for r in reversed(rows) if r["state"] == "results" and r.get("rifle_ranges")), None)
    if ended:
        detail += (f'<h2>AR · {cell(ended["map"])} · партия №{cell(ended["game"])}</h2>'
                   '<table><tr><th>Дальность</th><th>Нажатия</th><th>Без приближения</th>'
                   '<th>С прицелом</th><th>Удержания⁵</th><th>Максимум, мс</th></tr>')
        for label, item in ended["rifle_ranges"].items():
            detail += '<tr><td>'+cell(label)+'</td>'+''.join(
                f'<td>{cell(v)}</td>' for v in (item["presses"],item["hip"],item["ads"],
                                                item["holds"],item["longest_ms"] or None))+'</tr>'
        detail += ('</table><p>Дальность до расчётной точки в момент первой команды. '
                   'Прицел учитывается по состоянию правой кнопки. Максимум относится к автоматическому огню.</p>')
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta http-equiv="refresh" content="5">
<title>SPEED 4×4 · статистика</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{margin:3%;font:16px system-ui;color:#e5edf8;background:#101826}}
section{{overflow-x:auto}}strong{{color:#81daca}}td:nth-child(2){{white-space:nowrap}}
table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{text-align:right;padding:.7em;border-bottom:1px solid #384152}}
th{{color:#81daca;font-size:.85em}}tr:first-child td{{background:#20354e}}p{{color:#bdcada}}</style>
<h1>SPEED 4×4</h1><p>Обновлено {stamp} · Свежие подключения сверху · observe означает игру · results означает конец партии</p>
<strong>До экрана результатов · {totals['matches']} игр · {totals['kills']} устранений · {totals['deaths']} смертей · K/D {cell(totals['kd'])}</strong>
<p>Итоги по журналу событий завершённых подключений. Прерванные и текущая игра исключены.
Прирост серверного счётчика с момента входа показан отдельно. При пропуске события числа могут различаться.
Смерть учитывается один раз за жизнь по состоянию игрока на сервере. В старых записях используется первое решение dead до возрождения.</p>
<section>{detail}</section><section><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></section>
<p>¹ Браузер отклонил команды огня без захвата мыши до нажатия кнопки. ² Доля секунд с неподвижной камерой при активных командах поворота.
³ Доля секунд с командами ходьбы и смещением менее 45 см. Обходы показывают число попыток выбраться из застревания.
⁴ Число тактов с приостановленным управлением из-за устаревших данных. При map_stale возможен повторный вход в тот же матч.</p>
<p>⁵ Одно нажатие с удержанием от 124 мс. Продление сохраняет нажатие, пока видна та же цель и проверена линия огня.
⁶ Сумма наблюдаемых уменьшений запаса в магазине. Нулевые значения при смене оружия и перезарядке исключены, последний патрон может не учитываться.
⁷ После игры учитываются нажатия R при непустом магазине с последующим таймером перезарядки и ростом запаса в той же жизни и с тем же оружием.</p>
<p>Закрытие окна отмечено как closed. Знак ≥ показывает последнее доступное число нажатий при отсутствии итоговых событий.
Скорость оценена на момент решения, клавиши записаны при нажатии. Нажатия и расход патронов не показывают число попаданий.
В текущей игре показан счётчик устранений, после завершения — число событий в журнале. Счётчики обновляются в разное время. Прочерк означает отсутствие данных.</p></html>"""


def publish(root, rows):
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    for name, text in (("summary.json", json.dumps(dict(updated=stamp, completed=completed_totals(rows), games=rows), indent=2)),
                       ("index.html", render(rows, stamp))):
        tmp = root / (name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(root / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    root = Path("out/speed-live")
    root.mkdir(exist_ok=True, parents=True)
    cache = {}
    while True:
        publish(root, collect(root, cache))
        if not args.watch:
            break
        time.sleep(5)
