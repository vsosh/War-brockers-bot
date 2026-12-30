"""Summarize live-run reports without treating input, ammo or HUD as damage."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from world3d.server_browser import area_map_names


def isolated_drops(metrics, window=500):
    """Report only non-overlapping windows. Coincidence does not prove causation."""
    shots = [s for s in metrics.get("shots", ()) if s.get("input_ms") is not None]
    for i, shot in enumerate(shots):
        t = shot["input_ms"]
        if any(other["epoch"] == shot["epoch"] and abs(other["input_ms"] - t) <= window
               for other in shots[max(0, i - 1):i + 2] if other is not shot):
            continue
        drops = [d for d in metrics.get("magazine", ())
                 if d["epoch"] == shot["epoch"] and 0 < d["at_ms"] - t <= window]
        yield dict(seq=shot["seq"], weapon=shot["weapon"], target=shot["target"],
                   changes=[[d["before"], d["after"]] for d in drops],
                   elapsed_ms=[round(d["at_ms"] - t, 2) for d in drops])


def control_totals(rows):
    if rows is None:
        return None
    received = sum(r["received"] for r in rows.values())
    unlocked = sum(r["unlocked"] for r in rows.values())
    return dict(received=received, unlocked=unlocked,
                unlocked_pct=percent(unlocked, received), by_action=rows)


def percent(count, total):
    return round(100 * count / total, 2) if total else None


def camera_timeline(trace):
    """Sampled one-second windows with strong turn demand and fresh camera data.

    Includes plans that never reached the mouse. A static view is a symptom,
    not proof of pointer loss. Never extrapolate beyond the retained trace.
    """
    bins = defaultdict(list)
    origin = None
    for row in trace:
        if row.get("t") is None:
            continue
        if origin is None:
            origin = row["t"]
        bins[int((row["t"] - origin) // 1000)].append(row)
    for second, rows in bins.items():
        if any(row.get("reason") == "dead" for row in rows):
            yield second, "dead"
            continue
        if any(row.get("reason") in ("results", "world_reset") for row in rows):
            continue
        valid = [row for row in rows if row.get("yaw") is not None
                 and row.get("va") is not None and 0 <= row["va"] <= .35]
        if (len(valid) < 4 or valid[-1]["t"] - valid[0]["t"] < 500 or
                sum(abs(row.get("dx") or 0) >= 10 for row in valid) < 3):
            continue
        yaw = valid[0]["yaw"]
        static = all(abs((row["yaw"] - yaw + 180) % 360 - 180) <= .2 for row in valid)
        yield second, "static" if static else "moving"


def turn_windows(trace):
    counts = Counter(kind for _, kind in camera_timeline(trace))
    static = counts["static"]
    attempts = static + counts["moving"]
    return dict(turn_windows=attempts, static_windows=static,
                static_pct=percent(static, attempts),
                last_sample_tick=trace[-1].get("n") if trace else None)


def summarize(path):
    return _summarize(path, json.loads(path.read_text(encoding="utf-8")))


def _summarize(path, report):
    client = report.get("client") or {}
    metrics = report.get("aim_metrics") or {}
    ticks = metrics.get("ticks", {})
    recent = [row["age"] for row in client.get("recent", ()) if row.get("age") is not None]
    pairs = metrics.get("repeat_input_ms", {})
    first = next((e for e in report.get("lifecycle", ())
                  if e["kind"] == "map" and e.get("state") == 2), {})
    area = first.get("area", (report.get("map_ready") or {}).get("area"))
    reasons = report.get("plan_reasons", {})
    plans = report.get("plans", {})
    latency = report.get("respawn_latencies_s", [])
    trace = report.get("trace", ())
    first_dead = next((r.get("t") for r in trace if r.get("reason") == "dead"), None)
    nav = ((report.get("bridge") or {}).get("agent") or {}).get("nav_debug")
    entity_t = next((r["t"] for r in reversed(trace) if r.get("src") in ("entity", "both")
                     and r.get("t") is not None), None)
    history = report.get("local_kills_history", ())
    return dict(
        **turn_windows(trace),
        last_entity_sample_s=(round((entity_t - trace[0]["t"]) / 1000, 2)
                              if entity_t is not None and trace[0].get("t") is not None else None),
        inputs_after_first_death=(sum(s["input_ms"] >= first_dead for s in metrics.get("shots", ())
                                      if s.get("input_ms") is not None)
                                  if first_dead is not None else None),
        server=(report.get("server_target") or {}).get("server_name"),
        playlist=report.get("playlist_selected"),
        account_header_confirmed=report.get("account_header_confirmed"),
        map_start=area_map_names().get(area), remaining_start_s=first.get("game_time"),
        play_seconds=report.get("play_seconds"), play_end=report.get("play_end"),
        tick_errors=report.get("tick_errors"),
        controls=control_totals(client.get("controlByAction")),
        navigate=plans.get("navigate", 0), escape=reasons.get("stuck_escape", 0),
        no_free_forward_keys=nav.get("no_free_forward_keys", 0) if nav is not None else None,
        path_found=nav.get("smooth_path_ok", 0) if nav is not None else None,
        path_failed=nav.get("smooth_path_none", 0) if nav is not None else None,
        dead_ticks=reasons.get("dead", 0), stale_view=reasons.get("stale_view", 0),
        respawns=len(latency), respawn_median_s=median(latency) if latency else None,
        menu_attempts=len(report.get("menu_relocks", ())),
        menu_recoveries=sum(r.get("resolved") == "menu" for r in report.get("yaw_recoveries", ())),
        unresolved_yaw=sum(r.get("resolved") == "unresolved" for r in report.get("yaw_recoveries", ())),
        delivery_median_ms=metrics.get("delivery_ms", {}).get("median"),
        local_kill_increases=(sum(max(0, e["kills"] - e["previous"]) for e in history
                                  if e.get("previous") is not None) if history else None),
        kill_events=report.get("net_kills"),
        file=path.name, status=report.get("status"), area=(report.get("map_final") or {}).get("area"),
        source=(report.get("run_metadata") or {}).get("source_sha256"),
        ticks=report.get("ticks"), skipped_lock=client.get("skippedLock"),
        plans_received=client.get("plans"), recent_age_samples=len(recent),
        recent_age_median_ms=median(recent) if recent else None,
        engagements=ticks.get("engagements", 0) if metrics else None,
        aligned=ticks.get("aligned_engagements", 0) if metrics else None,
        aim_samples=ticks.get("aim_samples", 0) if metrics else None,
        median_error_deg=metrics.get("aim_error_deg", {}).get("median"),
        fire_plans=report.get("plans", {}).get("fire", 0) if report.get("ticks") else None,
        inputs=client.get("fireEvents"), delivered=metrics.get("delivered"),
        held_ms=[s["held_ms"] for s in metrics.get("shots", ()) if s.get("held_ms") is not None],
        observed_rounds=metrics.get("observed_rounds"),
        marker_onsets=metrics.get("marker_onsets_after_input"),
        isolated_inputs_500ms=list(isolated_drops(metrics)),
        credited_victims=[e["victim"] for e in report.get("kill_log", ()) if e.get("mine")],
        pairs=pairs.get("n"), min_repeat_ms=pairs.get("min"),
        early=metrics.get("early_inputs"), cooldown_skips=metrics.get("cooldown_skips"),
    )


def series(paths):
    """Pool raw observations. Single-match runs must have reached results."""
    paths = list(paths)
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Duplicate input report")
    rows = []
    totals = Counter()
    control = {}
    held, delivery, respawns = [], [], []
    excluded = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        row = _summarize(path, report)
        rows.append(row)
        settings = (report.get("run_metadata") or {}).get("settings") or {}
        if (row["status"] != "completed" or not row["play_seconds"]
                or (settings.get("stop_at_results") and row["play_end"] != "results")
                or any(row[k] is None for k in ("controls", "engagements", "tick_errors",
                    "ticks", "inputs", "fire_plans", "pairs", "early", "observed_rounds",
                    "cooldown_skips", "marker_onsets"))):
            excluded.append(row["file"])
            continue
        totals["sessions"] += 1
        totals["results"] += int(row["play_end"] == "results")
        for key in ("turn_windows", "static_windows", "play_seconds", "ticks", "tick_errors", "navigate", "escape",
                    "dead_ticks", "stale_view", "respawns", "unresolved_yaw", "menu_attempts", "menu_recoveries",
                    "engagements", "aligned", "aim_samples", "fire_plans", "inputs",
                    "observed_rounds", "pairs", "early", "cooldown_skips", "marker_onsets"):
            totals[key] += row[key]
        for key in ("local_kill_increases", "kill_events", "no_free_forward_keys",
                    "path_found", "path_failed"):
            if row[key] is not None:
                totals[key] += row[key]
                totals[key + "_reports"] += 1
        for action, counters in row["controls"]["by_action"].items():
            control.setdefault(action, Counter()).update(counters)
        held.extend(row["held_ms"])
        delivery.extend(s["input_ms"] - s["at_ms"] for s in report["aim_metrics"].get("shots", ())
                        if s.get("input_ms") is not None)
        respawns.extend(report.get("respawn_latencies_s", ()))
    pooled = dict(totals)
    if totals["sessions"]:
        pooled.update(
            play_seconds=round(totals["play_seconds"], 3),
            controls=control_totals(control),
            static_pct=percent(totals["static_windows"], totals["turn_windows"]),
            aligned_pct=percent(totals["aligned"], totals["engagements"]),
            path_failed_pct=percent(totals["path_failed"], totals["path_failed"] + totals["path_found"]),
            escape_pct=percent(totals["escape"], totals["navigate"]),
            dead_pct=percent(totals["dead_ticks"], totals["ticks"]),
            inputs_per_minute=round(totals["inputs"] * 60 / totals["play_seconds"], 2),
            held_median_ms=median(held) if held else None,
            delivery_median_ms=round(median(delivery), 2) if delivery else None,
            respawn_median_s=median(respawns) if respawns else None,
        )
    return dict(totals=pooled, excluded=excluded, reports=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--series", action="store_true", help="Pool completed instrumented runs")
    args = parser.parse_args()
    output = series(args.reports) if args.series else [summarize(path) for path in args.reports]
    print(json.dumps(output, indent=2))
