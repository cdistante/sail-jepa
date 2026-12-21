"""Incremental, read-only audit of all-route closed-loop interventions.

Run from the simulation project root with python -m scripts.report_sail_peer_all17.
Use --force for a fresh verification, including the SHA-256 digest of every compact
trace. Only numerical arrays are loaded. The report never reads model weights.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from statistics import mean
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path("runs/sail-peer-all17-20261215")
SNAPSHOTS = Path("runs/sail-jepa-final-20261210/missions")
FAMILIES = ("physical", "jepa", "supervised")
LABELS = dict(physical="Physical NMPC", jepa="SAIL-JEPA refit", supervised="Supervised refit")
CONTRASTS = (("jepa", "physical"), ("supervised", "physical"), ("jepa", "supervised"))
NATIVE = ("native_peak_roll_deg", "native_rms_roll_deg", "native_above_10_s", "native_excess_deg_s")
ROLL = ("rms_roll_deg", "peak_abs_roll_deg", "above_10_s", "excess_deg_s", *NATIVE)
KEY = ("cohort", "day", "variant", "route")
FULL = ("zero", "jepa_seed42", "supervised_seed42", "jepa_seed43",
        "supervised_seed43", "jepa_seed44", "supervised_seed44")
DT, RADIUS = 5., 40.


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, content):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False, newline="") as stream:
        stream.write(content)
    Path(stream.name).replace(path)


def export(path, rows, empty_columns=KEY):
    columns = list(dict.fromkeys(k for row in rows for k in row)) or list(empty_columns)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write(path, stream.getvalue())


def family(arm):
    return "physical" if arm == "zero" else arm.split("_seed")[0]


def roll_metrics(t, y, until=None):
    """Integrate signed, piecewise-linear heel exactly, splitting both threshold crossings."""
    if until is not None and until < t[-1]:
        k = np.searchsorted(t, until, side="right")
        check(k > 0, "Negative common duration")
        if t[k - 1] < until:
            y = np.r_[y[:k], np.interp(until, t[k-1:k+1], y[k-1:k+1])]
            t = np.r_[t[:k], until]
        else:
            t, y = t[:k], y[:k]
    duration = float(t[-1])
    if duration == 0:
        return dict(rms_roll_deg=None, peak_abs_roll_deg=float(abs(y[0])), above_10_s=0., excess_deg_s=0.)
    dt = np.diff(t)
    lo, hi = y[:-1], y[1:]
    rms = math.sqrt(float(np.sum(dt * (lo*lo + lo*hi + hi*hi))) / (3*duration))
    seconds = excess = 0.
    for sign in (-1, 1):
        a, b = sign * lo - 10., sign * hi - 10.
        low, high = np.minimum(a, b), np.maximum(a, b)
        full = (low >= 0) & (high > 0)
        cross = (low < 0) & (high > 0)
        part = dt[cross] * high[cross] / (high[cross] - low[cross])
        seconds += float(dt[full].sum() + part.sum())
        excess += .5 * float(np.sum(dt[full] * (low[full] + high[full])) + np.sum(part * high[cross]))
    return dict(rms_roll_deg=rms, peak_abs_roll_deg=float(np.max(np.abs(y))),
                above_10_s=seconds, excess_deg_s=excess)


def window(trace, t, y, until):
    values = roll_metrics(t, y, until)
    values.update(dict.fromkeys(NATIVE))
    k = np.searchsorted(t, until, side="right") - 1
    if k and t[k]-t[k-1] < DT-1e-8:
        k -= 1
    if "native_peak_roll_deg" in trace:
        native = trace["native_peak_roll_deg"].astype(float)
        check(native.shape == (len(t)-1,), "Native peak vector has wrong size")
        if k:
            check(np.all(np.isfinite(native[:k])) and np.all(native[:k] >= np.abs(y[1:k+1])-1e-6),
                  "Native peak below cycle endpoint or non-finite")
            values["native_peak_roll_deg"] = max(abs(float(y[0])), float(np.max(native[:k])))
    if "native_roll_integrals" in trace:
        integrals = trace["native_roll_integrals"].astype(float)
        check(integrals.shape == (len(t)-1, 3), "Native integral shape differs")
        check(np.all(np.isfinite(integrals)) and np.all(integrals >= -1e-9)
              and np.all(integrals[:, 1] <= np.diff(t)+1e-7), "Invalid native integrals")
        if k:
            energy, above, excess = map(float, np.sum(integrals[:k], axis=0))
            values.update(native_rms_roll_deg=math.sqrt(max(0., energy)/float(t[k])),
                          native_above_10_s=above, native_excess_deg_s=excess)
            peak = values["native_peak_roll_deg"]
            if peak is not None:
                check(values["native_rms_roll_deg"] <= peak+1e-6 and
                      excess <= max(0., peak-10.)*above + 1e-6, "Native peak inconsistent with integrals")
    return values


def gpx(path, digest):
    check(sha(path) == digest, f"GPX digest mismatch in {path}")
    tree = ET.parse(path)
    marks = tree.findall(".//{*}rtept") or tree.findall(".//{*}trkpt")
    coordinates = np.array([(float(m.get("lat")), float(m.get("lon"))) for m in marks])
    scale = 111320. * np.array([1., np.cos(np.radians(coordinates[0, 0]))])
    return (coordinates - coordinates[0]) * scale, [m.findtext("{*}name") for m in marks]


def audit(path, case, arm, route_spec, marks, plan, plan_digest):
    item = json.loads((path / "result.json").read_text())
    protocol = json.loads((path / "protocol.json").read_text())
    check(sha(path/"protocol.json") == item["episode_protocol_sha256"], "Episode protocol changed")
    check(protocol["case"] == case and protocol["test_arm"] == arm and
          protocol["plan_sha256"] == item["plan_sha256"] == plan_digest and
          protocol["sensor_seed"] == item["sensor_seed"] == plan["sensor_seed"] and
          protocol["route_sha256"] == route_spec["sha256"] and protocol["model"] == plan["models"][arm],
          "Episode differs from the frozen design")
    check(protocol["mean_only"] == (arm != "zero") and protocol["zero_learned_cost"] == (arm == "zero")
          and not protocol["trim"] and not protocol["ais"] and protocol["ipopt_active_max_iter"] == 20,
          "Controller configuration changed")
    archive = path / "compact.npz"
    check(sha(archive) == item["compact_sha256"], "Compact trace digest mismatch")
    check((item["route"], item["variant"], item["test_arm"]) ==
          (case["route"], case["variant"], arm), "Wrong mission identifier")
    check(str(item["start_utc"]).rstrip("Z") == case["day"]+"T00:00:00", "Wrong launch UTC")
    check(item["route_sha256"] == route_spec["sha256"], "Wrong route digest")
    check(item["route_time_cap_s"] == case["cap_s"], "Wrong route time cap")
    points, names = marks
    check(item["target_waypoints"] == len(points)-1 == route_spec["targets"], "Wrong target count")
    check(len(item["waypoint_names"]) == len(names) and all(
        a == b for a, b in zip(names, item["waypoint_names"]) if a), "GPX waypoint names differ")
    with np.load(archive, allow_pickle=False) as trace:
        t, y, xy, commands, grid = (np.asarray(trace[k], dtype=float) for k in
            ("times_s", "roll_deg", "xy_m", "commands_deg", "points_m"))
        states, active, iterations = trace["states"], trace["active"], trace["iterations"]
        depths = trace["min_depth_m"]
    n = len(t)
    check(states.shape == (n, 14) and np.isfinite(states).all()
          and np.allclose(states[:, :2], xy, atol=1e-8, rtol=0)
          and np.allclose(np.rad2deg(states[:, 3]), y, atol=1e-8, rtol=0),
          "Position/roll do not match the saved states")
    if not len(active):
        active = active.astype(bool)
    check(active.dtype.kind == "b" and active.shape == iterations.shape == (n-1,) and not active[:15].any()
          and int(active.sum()) == item["forecast_active_decisions"] and np.all(iterations[active] <= 20),
          "Invalid forecast eligibility or solver effort")
    check(depths.shape == (n-1,) and np.all(np.isfinite(depths)) and
          (item["terminal"] == "shallow_water" or np.all(depths >= 2.)), "Unexpected depth crossing")
    check(n > 0 and t.shape == y.shape == (n,) and xy.shape == (n, 2)
          and commands.shape == (n-1, 2), "Misaligned samples")
    check(all(np.isfinite(a).all() for a in (t, y, xy, commands)), "Nonfinite control or trace")
    check(grid.shape == points.shape and np.allclose(points, grid, atol=1e-8, rtol=0), "Wrong GPX geometry")
    check(np.linalg.norm(xy[0] - points[0]) <= 1e-8 and t[0] == 0, "Wrong initial state")
    terminal = item["terminal"]
    dt = np.diff(t)
    stop = terminal == "shallow_water"
    check(np.all(np.abs((dt[:-1] if stop else dt) - DT) <= 1e-8)
          and np.all((dt > 0) & (dt <= DT+1e-8)), "Invalid decision intervals")
    check(abs(t[-1] - item["elapsed_s"]) <= 1e-8 and t[-1] <= case["cap_s"] + 1e-8, "Invalid elapsed time")
    check(item.get("decisions", n-1) == n-1, "Missing decision samples")
    check(terminal in ("completed", "controller_failure", "guidance_failure", "shallow_water",
                       "environment_unavailable", "plant_failure", "archive_censored", "route_time_cap"),
          "Unexpected terminal status")
    if terminal in ("archive_censored", "route_time_cap"):
        check(abs(t[-1]-case["cap_s"]) <= 1e-8, "Premature cap")
        check(bool(case["archive_limited"]) == (terminal == "archive_censored"), "Wrong censoring status")
    if terminal == "environment_unavailable":
        check(t[-1] < case["cap_s"], "Check archive censoring at the cap")
    check(np.all(np.abs(commands) <= 15.00001), "Actuator limit exceeded")
    check(np.all(np.abs(np.diff(np.r_[0., commands[:, 0]])) <= 7.50001), "Rudder slew exceeded")
    check(np.all(np.abs(commands[:, 1] - np.rad2deg(states[:-1, 13])) <= 5.00001), "Flap slew exceeded")
    prefix = commands[:15]
    if "prefix" in item:
        logged = np.asarray(item["prefix"]).reshape(-1, 2)
        check(prefix.shape == logged.shape and np.allclose(prefix, logged, atol=1e-8, rtol=0),
              "Command prefix disagrees with trace")
    # At most one ordered waypoint is advanced per safe, complete interval.
    end = n-int(stop)
    start, times, distances = 1, [], []
    for goal in points[1:]:
        distance2 = np.sum((xy[start:end] - goal)**2, axis=1)
        hits = np.flatnonzero(distance2 <= RADIUS**2)
        if not len(hits):
            break
        first = int(hits[0])
        times.append(float(t[start+first]))
        distances.append(math.sqrt(distance2[first]))
        start += first+1
    check(len(times) == item["reached_waypoints"] == len(item["arrival_s"]) and
          np.allclose(times, item["arrival_s"], atol=1e-8, rtol=0), "Ordered arrivals disagree")
    check((terminal == "completed") == (len(times) == len(points)-1), "Inconsistent completion")
    if terminal == "completed":
        check(t[-1] == times[-1], "Trace continues past the final arrival")
    with np.load(archive, allow_pickle=False) as trace:
        full = window(trace, t, y, t[-1])
    if not stop and n > 1:
        check(full["native_peak_roll_deg"] is not None and
              abs(item["peak_native_roll_deg"]-full["native_peak_roll_deg"]) < 1e-7,
              "Peak native roll mismatch")
    if "peak_sampled_roll_deg" in item:
        check(abs(item["peak_sampled_roll_deg"]-full["peak_abs_roll_deg"]) < 1e-7, "Peak roll mismatch")
    return dict(terminal=terminal, elapsed_s=float(t[-1]), minimum_executed_depth_m=item["minimum_executed_depth_m"],
                target_waypoints=len(points)-1, reached_waypoints=len(times), arrival_s=times, distance_m=distances,
                names=item["waypoint_names"][1:], compact_sha256=item["compact_sha256"], prefix=prefix.tolist(),
                initial_roll_deg=float(y[0]), state_prefix=states[:16].tolist(), reused=item["reused"], windows={str(float(t[-1])): full})


def common_roll(record, until, folder):
    cache = record["windows"]
    key = str(float(until))
    if key not in cache:
        with np.load(folder / "compact.npz", allow_pickle=False) as trace:
            cache[key] = window(trace, trace["times_s"].astype(float), trace["roll_deg"].astype(float), until)
    return cache[key]


def group_for_seed(seed):
    return ("zero", f"jepa_seed{seed}", f"supervised_seed{seed}")


def paired(case, panel, group, records, folders, roll_rows):
    """One common clock and completion set for every arm in this comparison."""
    series = [np.array(records[a]["prefix"]).reshape(-1, 2) for a in group]
    prefix = min(map(len, series))
    check(all(np.allclose(seq[:prefix], series[0][:prefix], atol=1e-8, rtol=0) for seq in series),
          "Commands differ during the first 75 s")
    check(max(records[a]["initial_roll_deg"] for a in group)-min(records[a]["initial_roll_deg"] for a in group)
          <= 1e-8, "Initial roll differs")
    check(all(np.allclose(np.asarray(records[a]["state_prefix"])[:prefix+1],
                          np.asarray(records[group[0]]["state_prefix"])[:prefix+1],
                          atol=1e-8, rtol=0) for a in group), "States differ before the first eligible forecast")
    duration = min(records[a]["elapsed_s"] for a in group)
    joint = all(records[a]["terminal"] == "completed" for a in group)
    key = {k: case[k] for k in KEY}
    row = dict(**key, panel=panel, cap_s=case["cap_s"], archive_limited=case["archive_limited"],
               common_s=duration, native_common_s=DT*int(duration/DT), joint_completion=joint, target_waypoints=records["zero"]["target_waypoints"])
    by_family = defaultdict(list)
    for arm in group:
        record = records[arm]
        values = common_roll(record, duration, folders[arm])
        by_family[family(arm)].append((record, values))
        roll_rows.append(dict(**key, panel=panel, arm=arm, common_s=duration, native_common_s=row["native_common_s"], **values))
    for model, entries in by_family.items():
        attr = dict(runs=len(entries), completed=sum(e["terminal"] == "completed" for e, v in entries),
                    censored=sum(e["terminal"] == "archive_censored" for e, v in entries),
                    waypoint_arrivals=sum(e["reached_waypoints"] for e, v in entries),
                    travel_s=mean(e["elapsed_s"] for e, v in entries) if joint else None)
        for metric in ROLL:
            values = [v[metric] for _, v in entries]
            if duration <= 0 or None in values:
                attr[metric] = None
            elif metric in ("peak_abs_roll_deg", "native_peak_roll_deg"):
                attr[metric] = max(values)
            elif metric in ("rms_roll_deg", "native_rms_roll_deg"):
                attr[metric] = math.sqrt(mean(x*x for x in values))
            else:
                attr[metric] = mean(values)
        row.update({f"{model}_{k}": value for k, value in attr.items()})
    for left, right in CONTRASTS:
        stem = f"{left}_minus_{right}_"
        for metric in ("travel_s", *ROLL):
            a, b = row[f"{left}_{metric}"], row[f"{right}_{metric}"]
            row[stem+metric] = a-b if a is not None and b is not None else None
        row[stem+"travel_pct"] = (100 * row[stem+"travel_s"]/row[right+"_travel_s"]) if joint else None
    return row


def route_mean(rows, f):
    """Average scenarios within routes, then routes. Do not silently duplicate the physical arm."""
    series = defaultdict(list)
    for r in rows:
        series[r["route"]].append(f(r))
    return mean(mean(x) for x in series.values()) if series else None


def aggregate(rows):
    together = [r for r in rows if r["joint_completion"]]
    clocks = [r for r in rows if r["common_s"] > 0]
    duration = sum(r["common_s"] for r in clocks)
    native = [r for r in clocks if r["native_common_s"] and
              all(r[a+"_"+k] is not None for a in FAMILIES for k in NATIVE)]
    native_s = sum(r["native_common_s"] for r in native)
    native_ok = native_s > 0 and len(native) == sum(r["native_common_s"] > 0 for r in clocks)
    models, differences = {}, {}
    for model in FAMILIES:
        prefix = model+"_"
        trials = sum(r[prefix+"runs"] for r in rows)
        targets = sum(r["target_waypoints"]*r[prefix+"runs"] for r in rows)
        success = sum(r[prefix+"completed"] for r in rows)
        arrivals = sum(r[prefix+"waypoint_arrivals"] for r in rows)
        censored = sum(r[prefix+"censored"] for r in rows)
        models[model] = dict(
            runs=trials, completed=success, archive_censored=censored, other_incomplete=trials-success-censored,
            reached_waypoints=arrivals, target_waypoints=targets,
            equal_route_arrival_pct=route_mean(rows, lambda r:
                100*r[prefix+"waypoint_arrivals"]/(r[prefix+"runs"]*r["target_waypoints"])),
            pooled_time_s=sum(r[prefix+"travel_s"] for r in together) if together else None,
            equal_route_time_s=route_mean(together, lambda r: r[prefix+"travel_s"]),
            peak_abs_roll_deg=max((r[prefix+"peak_abs_roll_deg"] for r in clocks), default=None),
            native_peak_roll_deg=max((r[prefix+"native_peak_roll_deg"] for r in native), default=None)
                if native_ok else None,
            native_rms_roll_deg=math.sqrt(sum(r["native_common_s"]*r[prefix+"native_rms_roll_deg"]**2
                                              for r in native)/native_s) if native_ok else None,
            native_above_10_s=sum(r[prefix+"native_above_10_s"] for r in native) if native_ok else None,
            native_excess_deg_s=sum(r[prefix+"native_excess_deg_s"] for r in native) if native_ok else None,
            equal_route_native_rms_deg=route_mean(native, lambda r: r[prefix+"native_rms_roll_deg"]) if native_ok else None,
            equal_route_native_above_pct=route_mean(native, lambda r:
                100*r[prefix+"native_above_10_s"]/r["native_common_s"]) if native_ok else None,
            rms_roll_deg=math.sqrt(sum(r["common_s"]*r[prefix+"rms_roll_deg"]**2 for r in clocks)/duration)
                if duration else None,
            above_10_s=sum(r[prefix+"above_10_s"] for r in clocks) if duration else None,
            excess_deg_s=sum(r[prefix+"excess_deg_s"] for r in clocks) if duration else None,
            equal_route_rms_deg=route_mean(clocks, lambda r: r[prefix+"rms_roll_deg"]),
            equal_route_above_pct=route_mean(clocks, lambda r: 100*r[prefix+"above_10_s"]/r["common_s"]))
    for left, right in CONTRASTS:
        prefix = f"{left}_minus_{right}"
        times = [r[prefix+"_travel_s"] for r in together]
        differences[prefix] = dict(
            faster=sum(x < -1e-8 for x in times), tied=sum(abs(x) <= 1e-8 for x in times),
            slower=sum(x > 1e-8 for x in times),
            pooled_time_pct=100*sum(times)/models[right]["pooled_time_s"] if times else None,
            equal_route_time_pct=route_mean(together, lambda r: r[prefix+"_travel_pct"]),
            equal_route_native_rms_deg=route_mean(native, lambda r: r[prefix+"_native_rms_roll_deg"]) if native_ok else None,
            equal_route_native_above_pp=route_mean(native, lambda r:
                100*r[prefix+"_native_above_10_s"]/r["native_common_s"]) if native_ok else None,
            equal_route_rms_deg=route_mean(clocks, lambda r: r[prefix+"_rms_roll_deg"]),
            equal_route_above_pp=route_mean(clocks, lambda r: 100*r[prefix+"_above_10_s"]/r["common_s"]))
    return dict(paired_cases=len(rows), paired_routes=len({r["route"] for r in rows}),
                joint_completions=len(together), joint_routes=len({r["route"] for r in together}),
                common_s=duration, native_common_s=native_s, roll_cases=len(clocks), native_roll_cases=len(native),
                models=models, contrasts=differences)


def fmt(number, divisor=1, digits=2):
    return "—" if number is None else f"{number/divisor:,.{digits}f}"


def brief(study, route_rows):
    status = "Verified" if study["complete"] else "Provisional"
    lines = ["# Closed-loop sailboat control on the route suite", "",
             f'**{status}** · {study["verified_episodes"]:,}/{study["expected_episodes"]:,} verified terminal runs'
             f' · {study["pending_episodes"]:,} pending · {len(study["audit_errors"])} audit issues.',
             "", f'Updated {study["updated_utc"]}. A terminal run may have stopped before its last target. '
             'Only verified comparisons enter the tables. The seed 42 panel is a subset of the full experiment.',
             "", "## Matched outcomes", ""]
    for cohort, panels in study["cohorts"].items():
        if cohort == "full_window":
            title = "Full weather window · 19 November 2026"
            note = "This departure overlaps the training archive. It permits the full route-specific time caps."
        else:
            title = "Held-out weather dates"
            note = ("Weather-limited runs are right-censored if they reach the archive boundary. "
                    "Their observed waypoint counts are retained. Completing before the boundary counts as an arrival.")
        lines.extend([f"### {title}", "", note, ""])
        for panel, info in panels.items():
            n = info["paired_cases"]
            label = "Priority comparison, seed 42" if panel == "seed42" else "Three seeds per learned controller"
            lines += [f'#### {label}', "",
                      f'{n}/{info["planned_cases"]} paired scenarios covering {info["paired_routes"]}/{info["planned_routes"]} routes. '
                      f'{info["joint_completions"]} joint completions on {info["joint_routes"]} routes. '
                      f'Roll covers {fmt(info["common_s"], 3600)} shared hours per controller. '
                      f'Native roll coverage is {info["native_roll_cases"]}/{info["roll_cases"]} common windows.', ""]
            if n == 0:
                lines += ["Results are withheld until a full comparison has passed the audit.", ""]
                continue
            lines += ["| Controller | Finished / runs | Archive stops | Waypoints | Pooled time (h) | 5 s RMS (°) | 5 s peak (°) | 5 s above 10° (s) | 5 s excess (°·s) |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for model, x in info["models"].items():
                lines.append(f'| {LABELS[model]} | {x["completed"]}/{x["runs"]} | {x["archive_censored"]} | '
                             f'{x["reached_waypoints"]}/{x["target_waypoints"]} | {fmt(x["pooled_time_s"],3600,3)} | '
                             f'{fmt(x["rms_roll_deg"],1,3)} | {fmt(x["peak_abs_roll_deg"])} | '
                             f'{fmt(x["above_10_s"],1,1)} | {fmt(x["excess_deg_s"],1,1)} |')
            lines += ["", "| Controller | 0.05 s RMS (°) | Native peak (°) | Native above 10° (s) | Native excess (°·s) |",
                      "|---|---:|---:|---:|---:|"]
            for model, x in info["models"].items():
                lines.append(f'| {LABELS[model]} | {fmt(x["native_rms_roll_deg"],1,3)} | {fmt(x["native_peak_roll_deg"])} | '
                             f'{fmt(x["native_above_10_s"],1,1)} | {fmt(x["native_excess_deg_s"],1,1)} |')
            lines += ["", "| First minus second | Faster / tied / slower | Pooled time (%) | Equal-route time (%) | Equal-route native RMS (°) | Equal-route native exposure (pp) |",
                      "|---|---:|---:|---:|---:|---:|"]
            for left, right in CONTRASTS:
                x = info["contrasts"][f"{left}_minus_{right}"]
                lines.append(f'| {LABELS[left]} − {LABELS[right]} | {x["faster"]}/{x["tied"]}/{x["slower"]} | '
                             f'{fmt(x["pooled_time_pct"])} | {fmt(x["equal_route_time_pct"])} | '
                             f'{fmt(x["equal_route_native_rms_deg"],1,3)} | {fmt(x["equal_route_native_above_pp"],1,3)} |')
            lines.append("")
            # Each horizontal triplet has the same order, in both full and incomplete panels.
            completed_routes = defaultdict(dict)
            for x in route_rows:
                if x["cohort"] == cohort and x["panel"] == panel and x["paired_cases"]:
                    completed_routes[x["route"]][x["family"]] = x
            lines += ["Within each cell the order is **physical / JEPA / supervised**. "
                      "Times average only the scenarios completed by the whole panel. Roll uses common windows.",
                      "", "| Route | Paired / planned | Jointly finished | Waypoints | Mean time (h) | Native RMS (°) | Native peak (°) |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for route, group in completed_routes.items():
                ref = group["physical"]
                waypoint_counts = " · ".join(f'{v["reached_waypoints"]}/{v["target_waypoints"]}'
                                             for v in group.values())
                cells = [" / ".join(fmt(group[m][name], scale, places) for m in FAMILIES)
                         for name, scale, places in (("equal_route_time_s", 3600, 3),
                                                     ("native_rms_roll_deg", 1, 3), ("native_peak_roll_deg", 1, 2))]
                lines.append(f'| {Path(route).stem} | {ref["paired_cases"]}/{ref["planned_cases"]} | '
                             f'{ref["joint_completions"]} | {waypoint_counts} | ' + " | ".join(cells) + " |")
            lines.append("")
    lines += ["## Results by launch and condition", "",
              "Only seven-arm groups enter this table. Time is the mean over jointly completed routes. "
              "Waypoints and archive stops include all verified outcomes in those groups. "
              "The 19 November group is a separate full-window reference.", "",
              "| Launch | Condition | Matched / joint routes | Controller | Completed | Archive stops | Waypoints | Mean h | RMS (°) | Peak (°) | >10° (min) |",
              "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cell in study["launch_conditions"]:
        for model, x in cell["models"].items():
            lines.append(f'| {cell["day"]} | {cell["variant"]} | {cell["paired_cases"]} / {cell["joint_completions"]} | '
                         f'{LABELS[model]} | {x["completed"]}/{x["runs"]} | {x["archive_censored"]} | '
                         f'{x["reached_waypoints"]}/{x["target_waypoints"]} | {fmt(x["equal_route_time_s"],3600,3)} | '
                         f'{fmt(x["native_rms_roll_deg"],1,3)} | {fmt(x["native_peak_roll_deg"])} | {fmt(x["native_above_10_s"],60,2)} |')
    lines += ["", "## Interpretation", "",
              "Each scenario fixes route, launch, atmospheric and marine archive, perturbation, guidance and solver. "
              "Both networks use the forecast mean. The physical arm uses the same optimization after zeroing "
              "the fitted correction. Physical heel trim and AIS are disabled. The reference runs once per scenario.",
              "", "Completion and waypoint counts are raw totals for every arm in the panel. Travel time requires "
              "completion by every member of that panel. Each learned family contributes the mean over its seeds "
              "per scenario. Pooled time sums these means. Equal-route changes average scenario-level changes "
              "within each represented route and give each route the same weight. Negative values favor the first "
              "controller for time, RMS and exposure. Dates and seeds share inputs and are not independent voyages.",
              "", "Roll uses the shortest elapsed duration in each panel and includes incomplete missions. Signed "
              "5 s samples are linearly interpolated. The pooled RMS integrates squared roll, averages over seeds "
              "and weights scenarios by duration. Exposure measures absolute roll above 10°. Excess integrates "
              "the amount above that threshold. Peaks are maxima across windows and seeds. Native metrics integrate 0.05 s samples and require "
              "complete 5 s intervals with native data in every participating trace. Missing values appear as dashes.",
              "", "## Audit files", "",
              "See [coverage](coverage.csv), [verified episodes](episodes.csv), [ordered waypoint visits](waypoints.csv), "
              "[matched scenarios](paired.csv), [seed comparisons](paired-seeds.csv), [route summaries](routes.csv), "
              "[shared roll windows](roll.csv) and [summary data](report.json). Positions are checked against the "
              "frozen GPX in order, within 40 m at safe endpoints. Audits verify compact trace hashes and the "
              "common command prefix before the first eligible forecast."]
    if study["audit_errors"]:
        lines += ["", "## Audit exclusions", ""]
        lines += [f'- {entry["route"]}, {entry["day"]}, {entry["variant"]}, {entry["arm"]} — {entry["reason"]}'
                  for entry in study["audit_errors"][:25]]
    return "\n".join(lines)+"\n"


def report(root=ROOT, *, force=False):
    """Update portable tables. Completed cases are freshly audited on the final pass."""
    root = Path(root)
    plan = json.loads((root / "plan.json").read_text())
    cases, routes = plan["cases"], plan["routes"]
    check(plan["dt_s"] == DT and plan["radius_m"] == RADIUS and plan["trim"] is False
          and plan["ais"] is False and plan["forecast_dispersion_for_refits"] is False
          and plan["probe"]["optimizer"]["max_iter"] == 20, "Unexpected experimental design")
    ids = [(c["day"], c["variant"], c["route"], a) for c in cases for a in c["arms"]]
    check(len(ids) == len(set(ids)) == plan["expected"], "Duplicate or missing planned episode")
    cachepath = root / ".report-cache.json"
    version = sha(root / "plan.json") + sha(Path(__file__))
    previous, cached = {}, {}
    if not force and cachepath.exists():
        previous = json.loads(cachepath.read_text())
        if previous.get("version") == version:
            cached = previous["records"]
    coverage, episodes, visits, comparisons, seed_pairs, windows, by_route, issues = ([] for _ in range(8))
    new_cache, panels, planned = {}, defaultdict(list), defaultdict(list)
    by_cohort = defaultdict(dict)

    @lru_cache(maxsize=None)
    def marks(variant, route):
        return gpx(SNAPSHOTS / variant / "route_snapshot" / route, routes[route]["sha256"])

    for case in cases:
        key = {k: case[k] for k in KEY}
        route, day, variant = case["route"], case["day"], case["variant"]
        base = root / "episodes" / day / variant / Path(route).stem
        folders = {arm: base / arm for arm in case["arms"]}
        records = {}
        for arm, folder in folders.items():
            status = dict(**key, arm=arm, cap_s=case["cap_s"], archive_limited=case["archive_limited"],
                          status="pending", terminal=None, elapsed_s=None, reached_waypoints=None,
                          target_waypoints=routes[route]["targets"], reason=None)
            coverage.append(status)
            file, trace = folder / "result.json", folder / "compact.npz"
            if not file.exists():
                progress = folder / "progress.json"
                if progress.exists():
                    try:
                        latest = json.loads(progress.read_text())
                        status.update(status="partial", elapsed_s=latest.get("simulated_seconds", latest.get("elapsed_s")),
                                      reached_waypoints=latest.get("reached_waypoints"))
                    except (OSError, ValueError):
                        pass
                continue
            try:
                signature = []
                for p in (file, trace, folder / "protocol.json"):
                    st = p.stat()
                    signature.extend([st.st_size, st.st_mtime_ns, st.st_ctime_ns])
                token = str(folder.relative_to(root))
                data = cached.get(token)
                frozen = marks(variant, route)
                if data is None or data["signature"] != signature:
                    data = audit(folder, case, arm, routes[route], frozen, plan, version[:64])
                    data["signature"] = signature
                records[arm] = new_cache[token] = data
            except Exception as exc:
                message = f"{type(exc).__name__} {exc}"
                status.update(status="audit_error", reason=message)
                issues.append(dict(**key, arm=arm, reason=message))
                continue
            status.update(status="verified", terminal=data["terminal"], elapsed_s=data["elapsed_s"],
                          reached_waypoints=data["reached_waypoints"])
            full = data["windows"][str(float(data["elapsed_s"]))]
            episodes.append(dict(**status, family=family(arm), minimum_depth_m=data["minimum_executed_depth_m"],
                                 **full, reused=data["reused"], compact_sha256=data["compact_sha256"]))
            for i, name in enumerate(data["names"]):
                reached = i < len(data["arrival_s"])
                t = data["arrival_s"][i] if reached else None
                stamp = (datetime.fromisoformat(day)+timedelta(seconds=t)).isoformat()+"Z" if reached else None
                visits.append(dict(**key, arm=arm, terminal=data["terminal"], waypoint_index=i+1,
                                   name=name, reached=reached, arrival_s=t, arrival_utc=stamp,
                                   leg_s=t-(data["arrival_s"][i-1] if i else 0) if reached else None,
                                   arrival_range_m=data["distance_m"][i] if reached else None))

        groups = [("seed42", group_for_seed(42)), ("all_seeds", FULL),
                  ("seed43", group_for_seed(43)), ("seed44", group_for_seed(44))]
        for panel, group in groups:
            if not set(group) <= folders.keys():
                continue
            primary = panel in ("seed42", "all_seeds")
            panel_id = (case["cohort"], panel)
            if primary:
                planned[panel_id].append(case)
            if not set(group) <= records.keys():
                continue
            try:
                row = paired(case, panel, group, records, folders, windows)
            except Exception as exc:
                issues.append(dict(**key, arm=panel, reason=f"{type(exc).__name__} {exc}"))
                continue
            if primary:
                comparisons.append(row)
                panels[panel_id].append(row)
            if panel != "all_seeds":
                seed_pairs.append(row)

    pending = sum(r["status"] in ("pending", "partial") for r in coverage)
    complete = not pending and not issues and len(episodes) == len(coverage)
    if complete and cached and not previous.get("complete"):
        return report(root, force=True)
    for (cohort, panel), expected in planned.items():
        rows = panels[cohort, panel]
        active = sorted({case["route"] for case in expected})
        suite = aggregate(rows)
        suite.update(planned_cases=len(expected), planned_routes=len(active),
                     by_variant={v: aggregate([r for r in rows if r["variant"] == v])
                                 for v in sorted({c["variant"] for c in expected})})
        by_cohort[cohort][panel] = suite
        for route in active:
            stat = aggregate([r for r in rows if r["route"] == route])
            for model, result in stat["models"].items():
                by_route.append(dict(cohort=cohort, panel=panel, route=route, family=model,
                                     planned_cases=sum(c["route"] == route for c in expected),
                                     paired_cases=stat["paired_cases"], joint_completions=stat["joint_completions"],
                                     common_s=stat["common_s"], native_common_s=stat["native_common_s"], **result))

    launch_conditions = []
    for day, variant in dict.fromkeys((c["day"], c["variant"]) for c in cases):
        subset = [r for r in comparisons if r["panel"] == "all_seeds"
                  and r["day"] == day and r["variant"] == variant]
        launch_conditions.append(dict(day=day, variant=variant, **aggregate(subset)))
    check(sum(v["paired_cases"] for v in launch_conditions) ==
          sum(panel["all_seeds"]["paired_cases"] for panel in by_cohort.values()), "Incomplete date strata")
    data = dict(updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                launch_conditions=launch_conditions,
                plan_sha256=version[:64], audit_sha256=version[64:], complete=complete,
                expected_episodes=len(coverage), verified_episodes=len(episodes),
                pending_episodes=pending, expected_scenarios=len(cases), audit_errors=issues,
                statuses=dict(Counter(r["status"] for r in coverage)),
                terminal_counts=dict(Counter(r["terminal"] for r in episodes)), cohorts=dict(by_cohort))
    write(cachepath, json.dumps(dict(version=version, complete=complete, records=new_cache), allow_nan=False))
    for file, rows in (("coverage", coverage), ("episodes", episodes), ("waypoints", visits),
                       ("paired", comparisons), ("paired-seeds", seed_pairs),
                       ("routes", by_route), ("roll", windows)):
        export(root / (file+".csv"), rows)
    write(root / "report.md", brief(data, by_route))
    write(root / "report.json", json.dumps(data, indent=2, allow_nan=False)+"\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--force", action="store_true", help="Ignore previously verified trace fingerprints")
    args = parser.parse_args()
    output = report(args.root, force=args.force)
    if not output["audit_errors"] and (args.root / "plan.json").exists():
        renderer = Path(__file__).with_name("render_sail_peer_all17.py")
        try:
            subprocess.run([sys.executable,
                            str(renderer), str(args.root)], check=True, timeout=90)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"PDF refresh failed. Numerical results are available in report.md. {error}", file=sys.stderr)
    print(f'{output["verified_episodes"]}/{output["expected_episodes"]} verified terminal runs, '
          f'{output["pending_episodes"]} pending, {len(output["audit_errors"])} audit issues. See {args.root}/report.md')
    if output["audit_errors"]:
        print(json.dumps(output["audit_errors"][:5], indent=2))
        raise SystemExit(1)
