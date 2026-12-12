"""Verify finalized SAIL-JEPA missions and generate an English paired report."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import html
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from scripts.benchmark_greybox_routes import write_json
from world._geo import METRES_PER_DEGREE_LATITUDE


ROOT = Path("runs/sail-jepa-star-variation-20261209/multiday")
REFERENCE = Path("runs/jepa-dynamics-weather-20261208/missions")
SAIL_ARM = "sail_jepa"
REFERENCE_ARM = "dynamics_calibrated"
MIN_DEPTH_M = 2.0
CONTROL_LIMIT_DEG = 15.0
SLEW_DEG = np.array([7.5, 5.0])
CONDITIONS = ("dt_s", "radius_m", "start_utc", "plant", "guidance", "safety", "environment_files_sha256")
HISTORICAL_STUDIES = {
    "guidance": Path("runs/guidance-recovery-20261206/comparison_final.json"),
    "original_compact": Path("runs/jepa-methods-20261207/comparison.json"),
    "guarded_compact": Path("runs/jepa-routes-20261208/comparison.json"),
}
LABELS = {
    "mpc_grid": "Grid MPC", "nmpc_nominal": "Nominal NMPC", "nmpc_kan": "KAN NMPC",
    "jepa_frozen": "Frozen AdaJEPA backbone", "adajepa_online": "Online AdaJEPA",
    "kan_jepa_frozen": "KAN + frozen JEPA", "kan_adajepa_online": "KAN + online AdaJEPA",
    "flat_jepa": "Flat JEPA", "h_jepa": "H-JEPA", "levjepa": "LeVJEPA", "lewam": "LeWAM",
    "dynamics_calibrated": "Calibrated NMPC", "frozen_sail_jepa": "Frozen SAIL-JEPA",
    "sail_jepa": "Multiday SAIL-JEPA",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def validate_protocol(folder):
    path = folder / "protocol.json"
    protocol = read_json(path)
    require(bool(protocol.get("routes")), f"No routes in {path}")
    checked = {}
    for group in ("sources", "compiled", "models", "environment_files_sha256"):
        manifest = protocol.get(group, {})
        for name, digest in manifest.items():
            require(sha(name) == digest, f"Modified {group} file: {name}")
        checked[group] = len(manifest)
    if "model" in protocol:
        model = protocol["model"]
        require(sha(model["path"]) == model["sha256"], "Model checkpoint digest mismatch")
        checked["models"] += 1
    return protocol, sha(path), checked


def read_gpx(folder, route, digest):
    path = folder / "route_snapshot" / route
    require(sha(path) == digest, f"Route snapshot digest mismatch: {route}")
    document = ET.parse(path)
    marks = document.findall(".//{*}rtept")
    if not marks:
        marks = document.findall(".//{*}trkpt")
    coordinates = np.array([(float(mark.attrib["lat"]), float(mark.attrib["lon"])) for mark in marks])
    require(len(coordinates) >= 2, f"Expected ordered GPX endpoints: {path}")
    origin = coordinates[0]
    scale = METRES_PER_DEGREE_LATITUDE * np.array([1.0, np.cos(np.radians(origin[0]))])
    return origin, (coordinates - origin) * scale


@dataclass
class Audit:
    summary: dict
    events: list
    initial: dict
    track: np.ndarray
    points: np.ndarray


def audit_case(path, folder, protocol, protocol_sha, route, arm):
    with gzip.open(path, "rt") as stream:
        record = json.load(stream)
    summary = record["summary"]
    require(summary["route"] == route and summary["arm"] == arm, "Wrong mission identity")
    require(summary["protocol_sha256"] == protocol_sha, "Mission protocol digest mismatch")
    require(summary["route_sha256"] == protocol["routes"][route], "Mission route digest mismatch")
    origin, points = read_gpx(folder, route, protocol["routes"][route])
    np.testing.assert_array_equal(record["origin"], origin)
    np.testing.assert_allclose(record["points"], points, atol=1e-8, rtol=0)

    trace = record["trace"]
    diagnostics = record["diagnostics"]
    states = np.array([row["state"] for row in trace], dtype=float)
    times = np.array([row["time_s"] for row in trace], dtype=float)
    commands = np.array([row["command_deg"] for row in trace], dtype=float)
    require(states.shape == (len(trace), 14) and commands.shape == (len(trace), 2), "Wrong trace dimensions")
    require(len(diagnostics) == summary["decisions"] == len(trace) - 1, "Wrong decision count")
    require(np.isfinite(states).all() and np.isfinite(commands).all() and np.isfinite(times).all(), "Nonfinite trace")
    require(times[0] == 0 and abs(times[-1] - summary["elapsed_s"]) <= 1e-7, "Wrong trace timestamps")
    require(np.linalg.norm(states[0, :2] - points[0]) <= 1e-8, "Boat starts outside the GPX departure")
    dt = float(protocol.get("dt_s", 5))
    require(np.all((np.diff(times) > 0) & (np.diff(times) <= dt + 1e-7)), "Invalid control interval")
    require(np.max(np.abs(commands)) <= CONTROL_LIMIT_DEG + 1e-5, "Command exceeds actuator limit")
    previous_rudder = np.r_[0.0, commands[:-2, 0]][:len(diagnostics)]
    previous_controls = np.column_stack((previous_rudder, np.degrees(states[:-1, 13])))
    require(np.all(np.abs(commands[:-1] - previous_controls) <= SLEW_DEG + 1e-5), "Command exceeds slew limit")

    radius = float(protocol.get("radius_m", 40))
    require(radius == 40, "The all-route comparison requires the 40 m arrival radius")
    # A shallow-water termination is checked before target acquisition.
    final = len(times) - int(summary["terminal"] == "shallow_water")
    cursor, events = 1, []
    for index, waypoint in enumerate(points[1:], 1):
        distances = np.linalg.norm(states[cursor:final, :2] - waypoint, axis=1)
        hits = np.flatnonzero(distances <= radius + 1e-8)
        if not len(hits):
            break
        offset = int(hits[0])
        row = cursor + offset
        events.append(dict(waypoint_index=index, time_s=float(times[row]),
                           distance_m=float(distances[offset]), trace_index=row))
        cursor = row + 1
    require(summary["target_waypoints"] == len(points) - 1, "Wrong target count")
    logged = record["waypoint_events"]
    require(summary["reached_waypoints"] == len(events) == len(logged), "Wrong number of ordered arrivals")
    for event, original in zip(events, logged):
        require(event["waypoint_index"] == original["waypoint_index"], "Out-of-order waypoint event")
        require(abs(event["time_s"] - original["time_s"]) <= 1e-8, "Wrong first waypoint arrival time")
        require(abs(event["distance_m"] - original["distance_m"]) <= 1e-7, "Wrong waypoint distance")
        np.testing.assert_array_equal(states[event["trace_index"]], original["state"])
    arrival_rows = [event["trace_index"] for event in events]
    expected_legs = np.searchsorted(arrival_rows, np.arange(len(diagnostics)), side="right")
    np.testing.assert_array_equal([row["leg"] for row in trace[:-1]], expected_legs)
    completed = summary["terminal"] == "completed"
    require(completed == (len(events) == len(points) - 1), "Terminal status disagrees with actual arrivals")
    require(not completed or events[-1]["trace_index"] == len(trace) - 1, "Execution continued after final target")
    depth = summary["minimum_executed_depth_m"]
    require(np.isfinite(depth), "Missing/nonfinite minimum depth")
    require(depth >= MIN_DEPTH_M or summary["terminal"] == "shallow_water", "Unreported shallow-water crossing")
    if summary["terminal"] == "shallow_water":
        require(depth < MIN_DEPTH_M, "Shallow-water status with no recorded shallow trajectory")
    if arm == SAIL_ARM:
        recorded_depths = np.array([row["minimum_substep_depth_m"] for row in trace[:-1]], dtype=float)
        require(np.isfinite(recorded_depths).all(), "A recorded substep depth is nonfinite")
        require(depth <= recorded_depths.min(initial=np.inf) + 1e-8, "Summary misses a lower substep depth")
        if np.any(recorded_depths < MIN_DEPTH_M):
            require(summary["terminal"] == "shallow_water" and recorded_depths[-1] < MIN_DEPTH_M
                    and np.all(recorded_depths[:-1] >= MIN_DEPTH_M), "Boat continued after a shallow substep")

    counts = Counter(entry.get("source") for entry in diagnostics if entry.get("source"))
    fallback = Counter(entry["fallback_reason"] for entry in diagnostics if entry.get("fallback_reason"))
    tactics = sum(bool(entry.get("tactical_applied")) for entry in diagnostics)
    latent_changes = sum(bool(entry.get("same_grid_latent_choice_differs")) for entry in diagnostics)
    for key, actual in (
        ("tactical_applied_decisions", tactics),
        ("same_grid_latent_choice_differs", latent_changes),
        ("learned_decisions", counts["sail_jepa_mpc"]),
    ):
        if key in summary:
            require(summary[key] == actual, f"{key} disagrees with decision log")
    initial = {key: trace[0][key] for key in ("forcing_utc", "wind", "wave", "current")}
    initial["state"] = states[0].tolist()
    initial["start_utc"] = summary["start_utc"]
    initial["archive"] = summary["archive"]
    end_index = len(states) - 1
    plot_indices = np.unique(np.concatenate((
        np.arange(0, len(states), max(1, len(states) // 5000)),
        np.array([event["trace_index"] for event in events], dtype=int),
        np.array([end_index]),
    )))
    enriched = dict(summary, trace_path=str(path), trace_sha256=sha(path), audit_passed=True,
                    decision_sources=dict(counts), audited_fallback_reasons=dict(fallback),
                    tactical_applied_decisions=tactics, same_grid_latent_choice_differs=latent_changes,
                    execution_path_length_m=float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()),
                    physical_trajectory_sha256=hashlib.sha256(
                        np.column_stack((times, states, commands)).astype("<f8").tobytes()
                    ).hexdigest())
    return Audit(enriched, events, initial, states[plot_indices, :2], points)


def reference_trace_hashes(reference):
    comparison = read_json(reference.parent / "comparison.json")
    return {entry["route"]: entry["trace_sha256"] for entry in comparison["episodes"]
            if entry["arm"] == REFERENCE_ARM}


def matching_initial_conditions(left, right):
    np.testing.assert_allclose(left["state"], right["state"], rtol=0, atol=1e-12, err_msg="Paired initial state differs")
    forcing_keys = set(left) - {"state"}
    require(forcing_keys == set(right) - {"state"} and all(left[key] == right[key] for key in forcing_keys),
            "Paired initial forcing differs")


def aggregate(rows, expected_routes):
    valid = [row for row in rows if row.get("audit_passed")]
    learned = [row["sail_jepa"] for row in valid if row.get("sail_jepa")]
    frozen = [row["frozen_sail_jepa"] for row in valid if row.get("frozen_sail_jepa")]
    pairs = [row for row in valid if row["elapsed_change_pct"] is not None]
    baseline_total = sum(row["calibrated_nmpc"]["elapsed_s"] for row in pairs)
    learned_total = sum(row["sail_jepa"]["elapsed_s"] for row in pairs)
    frozen_pairs = [row for row in valid if row.get("frozen_elapsed_change_pct") is not None]
    frozen_total = sum(row["frozen_sail_jepa"]["elapsed_s"] for row in frozen_pairs)
    learned_in_frozen_pairs = sum(row["sail_jepa"]["elapsed_s"] for row in frozen_pairs)
    comparison_complete = len(learned) == len(frozen) == expected_routes and len(valid) == expected_routes
    return dict(
        complete=comparison_complete,
        expected_routes=expected_routes,
        audited_new_missions=len(learned),
        completed_new_missions=sum(case["terminal"] == "completed" for case in learned),
        verified_new_arrivals=sum(case["reached_waypoints"] for case in learned),
        required_targets=sum(row["required_targets"] for row in rows),
        required_targets_in_audited_new_missions=sum(case["target_waypoints"] for case in learned),
        paired_completed_routes=len(pairs),
        paired_calibrated_hours=baseline_total / 3600,
        paired_sail_jepa_hours=learned_total / 3600,
        paired_elapsed_change_pct=100 * (learned_total / baseline_total - 1) if baseline_total else None,
        faster_routes=sum(row["elapsed_change_pct"] < -1e-9 for row in pairs),
        tied_routes=sum(abs(row["elapsed_change_pct"]) <= 1e-9 for row in pairs),
        slower_routes=sum(row["elapsed_change_pct"] > 1e-9 for row in pairs),
        audited_frozen_missions=len(frozen),
        completed_frozen_missions=sum(case["terminal"] == "completed" for case in frozen),
        verified_frozen_arrivals=sum(case["reached_waypoints"] for case in frozen),
        frozen_paired_completed_routes=len(frozen_pairs),
        frozen_paired_total_change_pct=100 * (learned_in_frozen_pairs / frozen_total - 1) if frozen_total else None,
        frozen_faster_routes=sum(row["frozen_elapsed_change_pct"] < -1e-9 for row in frozen_pairs),
        frozen_tied_routes=sum(abs(row["frozen_elapsed_change_pct"]) <= 1e-9 for row in frozen_pairs),
        frozen_slower_routes=sum(row["frozen_elapsed_change_pct"] > 1e-9 for row in frozen_pairs),
        learned_decisions=sum(case["decision_sources"].get("sail_jepa_mpc", 0) for case in learned),
        decisions=sum(case["decisions"] for case in learned),
        tactical_applied_decisions=sum(case["tactical_applied_decisions"] for case in learned),
        same_grid_latent_choice_differs=sum(case["same_grid_latent_choice_differs"] for case in learned),
        outcome_counts=dict(Counter(case["terminal"] for case in learned)),
        audit_errors=sum("audit_error" in row for row in rows),
    )


def plot_results(root, rows, plot_cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = root / "figures"
    destination.mkdir(exist_ok=True)
    figure_links = []
    completed_pairs = [row for row in rows if row.get("elapsed_change_pct") is not None]
    if completed_pairs:
        fig, axis = plt.subplots(figsize=(11, max(3.2, 0.38 * len(completed_pairs) + 1.8)))
        changes = [row["elapsed_change_pct"] for row in completed_pairs]
        axis.barh([Path(row["route"]).stem for row in completed_pairs], changes,
                  color=["#137e76" if change <= 0 else "#bd5648" for change in changes])
        axis.axvline(0, color="#263b4f", linewidth=1)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.25)
        axis.set_xlabel("Change in simulated travel time vs calibrated NMPC (%)")
        axis.set_title("Routes completed by both controllers")
        fig.tight_layout()
        path = destination / "route_time_change.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        figure_links.append(path)

    frozen_pairs = [row for row in rows if row.get("frozen_elapsed_change_pct") is not None]
    if frozen_pairs:
        fig, axis = plt.subplots(figsize=(11, max(3.2, 0.38 * len(frozen_pairs) + 1.8)))
        changes = [row["frozen_elapsed_change_pct"] for row in frozen_pairs]
        axis.barh([Path(row["route"]).stem for row in frozen_pairs], changes,
                  color=["#137e76" if change <= 0 else "#bd5648" for change in changes])
        axis.axvline(0, color="#263b4f", linewidth=1)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.25)
        axis.set_xlabel("Change in simulated travel time vs frozen SAIL-JEPA (%)")
        axis.set_title("Training checkpoint comparison on routes completed by both models")
        fig.tight_layout()
        path = destination / "frozen_time_change.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        figure_links.append(path)

    focus = [route for route in plot_cases if any(part in route.lower() for part in ("offshore", "costiera", "corfu"))]
    if focus:
        fig, axes = plt.subplots(len(focus), 1, figsize=(11, 2.9 * len(focus)), squeeze=False)
        for axis, route in zip(axes[:, 0], focus):
            for label, color, audit in plot_cases[route]:
                times = [0.0, *(event["time_s"] / 3600 for event in audit.events), audit.summary["elapsed_s"] / 3600]
                counts = [0, *range(1, len(audit.events) + 1), len(audit.events)]
                axis.step(times, counts, where="post", label=label, color=color)
            targets = plot_cases[route][0][2].summary["target_waypoints"]
            axis.set_yticks(range(0, targets + 1, 2 if targets > 8 else 1))
            axis.set_title(Path(route).stem)
            axis.set_xlabel("Simulated hours")
            axis.set_ylabel("Ordered arrivals")
            axis.grid(alpha=0.25)
            axis.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        path = destination / "waypoint_progress.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        figure_links.append(path)

    for route, cases in plot_cases.items():
        if not any(label == "Multiday SAIL-JEPA" for label, _, _ in cases):
            continue
        fig, axis = plt.subplots(figsize=(7, 5))
        for label, color, audit in cases:
            axis.plot(audit.track[:, 1] / 1000, audit.track[:, 0] / 1000, color=color, label=label)
        points = cases[0][2].points / 1000
        axis.plot(points[:, 1], points[:, 0], "k:o", markersize=3, label="GPX")
        for index, (north, east) in enumerate(points):
            axis.annotate(str(index), (east, north), xytext=(3, 3), textcoords="offset points", fontsize=7)
        axis.set_aspect("equal", adjustable="datalim")
        axis.set_xlabel("East (km)")
        axis.set_ylabel("North (km)")
        learned = next(audit for label, _, audit in cases if label == "Multiday SAIL-JEPA").summary
        axis.set_title(f"{Path(route).stem} · {learned['reached_waypoints']}/{learned['target_waypoints']} targets")
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
        fig.tight_layout()
        path = destination / f"{Path(route).stem}_tracks.png"
        fig.savefig(path, dpi=125)
        plt.close(fig)
        figure_links.append(path)
    return figure_links


def link(root, path, label):
    href = html.escape(os.path.relpath(path, root), quote=True)
    return f'<a href="{href}">{html.escape(label)}</a>'


def cells_html(values, tag="td"):
    return "".join(f"<{tag}>{html.escape(str(value))}</{tag}>" for value in values)


def matrix_case(summary, differences=(), provenance=None):
    keys = ("terminal", "elapsed_s", "target_waypoints", "reached_waypoints", "minimum_executed_depth_m",
            "error", "trace_path", "trace_sha256", "protocol_sha256", "archive", "start_utc", "route_sha256")
    return dict({key: summary.get(key) for key in keys},
                points_of_protocol_difference=list(differences), provenance=provenance)


def historical_matrix(rows, reference_protocol):
    route_rows = {row["route"]: row for row in rows}
    expected_cases = len(rows)
    protocols, cases, labels, archived_sources = {}, {}, {}, {}
    for study, path in HISTORICAL_STUDIES.items():
        archived_sources[str(path)] = sha(path)
        metadata = read_json(path)
        registry_based = study == "guidance"
        if not registry_based:
            manifest = read_json(path.parent / "final_deliverables.json")
            require(manifest["artifacts_sha256"][str(path)] == archived_sources[str(path)], f"Changed historical registry: {path}")
        source_rows = metadata["registry" if registry_based else "new_episodes"]
        for item in source_rows:
            summary = dict(item["summary"], trace_path=item["trace_path"], trace_sha256=item["trace_sha256"]) if registry_based else item
            route, arm = summary["route"], summary["arm"]
            if route not in route_rows:
                continue
            require(registry_based or summary["audit_passed"], f"Historical trace previously failed audit: {route}, {arm}")
            protocol_path = Path(item["protocol_path"]) if registry_based else path.parent / "missions/protocol.json"
            if protocol_path not in protocols:
                protocols[protocol_path] = read_json(protocol_path), sha(protocol_path)
            protocol, digest = protocols[protocol_path]
            require(digest == summary["protocol_sha256"], f"Changed historical protocol: {protocol_path}")
            baseline = route_rows[route].get("calibrated_nmpc")
            if baseline:
                for field in ("route_sha256", "archive", "start_utc", "target_waypoints", "route_time_cap_s"):
                    require(baseline[field] == summary[field], f"Different historical route replay: {route} {arm} {field}")
            require(sha(summary["trace_path"]) == summary["trace_sha256"], f"Changed historical trace: {route}, {arm}")
            differences = [name for name in CONDITIONS if reference_protocol.get(name) != protocol.get(name)]
            method = f"{study}/{arm}"
            suffix = {"guidance": "guidance study", "original_compact": "original integration",
                      "guarded_compact": "guarded integration"}[study]
            case = matrix_case(summary, differences, item.get("provenance", study))
            case["historical_protocol_path"] = str(protocol_path)
            cases.setdefault(method, {})[route] = case
            labels[method] = f"{LABELS[arm]} · {suffix}"
    for arm, field in (
        ("dynamics_calibrated", "calibrated_nmpc"),
        ("frozen_sail_jepa", "frozen_sail_jepa"),
        ("sail_jepa", "sail_jepa"),
    ):
        cases[arm] = {row["route"]: matrix_case(row[field], provenance="new replay" if arm != REFERENCE_ARM else "archived full replay")
                      for row in rows if row.get(field)}
        labels[arm] = LABELS[arm]
    required_targets = sum(row["required_targets"] for row in rows)
    aggregates = {}
    for method, by_route in cases.items():
        if "/" in method:
            require(len(by_route) == expected_cases, f"Incomplete historical results for {method}")
        complete = [case for case in by_route.values() if case["terminal"] == "completed"]
        aggregates[method] = dict(
            finalized=len(by_route), planned=expected_cases, completed=len(complete),
            arrivals=sum(case["reached_waypoints"] for case in by_route.values()), required_targets=required_targets,
            total_hours_all_routes=sum(case["elapsed_s"] for case in complete) / 3600 if len(complete) == expected_cases else None,
            condition_differences=dict(Counter(name for case in by_route.values() for name in case["points_of_protocol_difference"])),
        )
    supplemental = supplemental_cases(route_rows)
    return dict(cases=cases, labels=labels, aggregates=aggregates, registry_sha256=archived_sources,
                supplemental_cases=supplemental)


def supplemental_cases(route_rows):
    results = []
    pilots = Path("runs/sail-jepa-20261209/variance_regularized")
    for folder in ("matched_small_route", "matched_opencpn_route"):
        path = pilots / folder / "comparison.json"
        study = read_json(path)
        route = study["route"]
        if route not in route_rows:
            continue
        baseline = route_rows[route].get("calibrated_nmpc")
        for field in ("route_sha256", "start_utc", "archive"):
            pilot_field = {"start_utc": "launch_utc", "archive": "weather_archive"}.get(field, field)
            require(not baseline or baseline[field] == study[pilot_field], f"Pilot route conditions differ: {path}")
        for row in study["results"]:
            trace = path.parent / row["trace"]
            require(sha(trace) == row["trace_sha256"], f"Changed pilot trace: {trace}")
            results.append(dict(row, route=route, source=str(path), provenance="Prior SAIL-JEPA pilot",
                                route_time_cap_s=study["mission_cap_s"]))

    path = Path("runs/jepa-routes-20261208/legacy_integration/comparison.json")
    for row in read_json(path)["episodes"]:
        route = row["route"]
        if route not in route_rows:
            continue
        trace = path.parent / f"{Path(route).stem}_{row['arm']}.json.gz"
        verification = read_json(path.parent / "verification.json")
        verified = next(item for item in verification["cases"] if item["arm"] == row["arm"] and item["route"] == route)
        require(sha(trace) == verified["trace_sha256"] and verified["checked_arrivals"] == row["reached_waypoints"],
                f"Changed legacy ablation trace: {trace}")
        results.append(dict(row, trace_sha256=verified["trace_sha256"], source=str(path),
                            provenance="Costiera-only integration ablation"))
    return results


def matrix_section(matrix, rows):
    methods = list(matrix["cases"])
    aggregates = []
    for method, numbers in matrix["aggregates"].items():
        hours = numbers["total_hours_all_routes"]
        differences = numbers["condition_differences"]
        conditions = (", ".join(f"{key} ({count} routes)" for key, count in differences.items())
                      if differences else "Common replay conditions")
        cells = (matrix["labels"][method], f"{numbers['finalized']}/{numbers['planned']}",
                 f"{numbers['completed']}/{numbers['planned']}", f"{numbers['arrivals']}/{numbers['required_targets']}",
                 f"{hours:.2f}" if hours is not None else "—", conditions)
        aggregates.append("<tr>" + cells_html(cells) + "</tr>")
    route_records = []
    for row in rows:
        route = row["route"]
        cells = [f'<th scope="row">{html.escape(Path(route).stem)}</th>']
        for method in methods:
            case = matrix["cases"][method].get(route)
            label = "Pending"
            css_class = "pending"
            tooltip = ""
            if case:
                arrivals = f"{case['reached_waypoints']}/{case['target_waypoints']} targets"
                if case["terminal"] == "completed":
                    label = f"{case['elapsed_s'] / 3600:.2f} h · {arrivals}"
                    css_class = "completed"
                else:
                    label = case["terminal"].replace("_", " ") + f" · {arrivals}"
                    css_class = "failure"
                    tooltip = case["error"] or ""
                if case["points_of_protocol_difference"]:
                    label += " †"
                    tooltip += " Historical protocol differs in " + ", ".join(case["points_of_protocol_difference"])
            cells.append(f'<td class="{css_class}" title="{html.escape(tooltip, quote=True)}">{html.escape(label)}</td>')
        route_records.append("<tr>" + "".join(cells) + "</tr>")
    supplemental = []
    pilot_labels = {"calibrated_nmpc": "Calibrated NMPC", "matched_fossen_grid": "Matched Fossen grid", "sail_jepa": "SAIL-JEPA"}
    for row in matrix["supplemental_cases"]:
        arrivals = f"{row['reached_waypoints']}/{row['target_waypoints']}"
        values = (row["provenance"], Path(row["route"]).stem, pilot_labels.get(row["arm"], LABELS.get(row["arm"], row["arm"])),
                  row["terminal"].replace("_", " "), arrivals, f"{row['elapsed_s'] / 3600:.2f}", f"{row['route_time_cap_s'] / 3600:.2f}")
        supplemental.append("<tr>" + cells_html(values) + "</tr>")
    additional = ""
    if supplemental:
        additional = f"""<h3>Earlier route-specific trials</h3>
<p>These pilots and the Costiera integration ablation cover a route subset under their own solver or mission protocol.</p>
<div class="table"><table><thead><tr>{cells_html(
        ("Trial", "GPX route", "Method", "Outcome", "Targets", "Elapsed h", "Limit h"), "th")}</tr></thead>
<tbody>{''.join(supplemental)}</tbody></table></div>"""
    return f"""<h2>All controller configurations tested on these routes</h2>
<p>Archived runs keep their original controller and guidance configuration. A dagger marks a historical guidance configuration
recorded differently from the current protocol. Total time is shown only when every route in the study completed.
The times describe the whole controller configurations. The two SAIL-JEPA replay sets share one controller and differ in their checkpoint.</p>
<div class="table"><table><thead><tr>{cells_html(
        ("Controller and study", "Finalized", "Completed", "Waypoint arrivals", "All-route time h", "Protocol conditions"), "th")}</tr></thead>
<tbody>{''.join(aggregates)}</tbody></table></div>
<p>Each route cell shows simulated mission duration and ordered arrivals, or the terminal failure and arrivals reached.
Archived traces were checked against their registered hashes. New and archived calibrated NMPC traces received a fresh arrival audit.</p>
<div class="table matrix"><table><thead><tr>{cells_html(
        ("GPX route", *(matrix["labels"][m] for m in methods)), "th")}</tr></thead>
<tbody>{''.join(route_records)}</tbody></table></div>
{additional}"""


def physics_section(root, model_hash):
    results_path = root / "heldout_physics.json"
    if not results_path.exists():
        return ""
    results = read_json(results_path)
    selected = results["selected"]
    selection = read_json(root / "checkpoint_selection.json")
    require(selection["selected"] == selected and selection["model_sha256"] == model_hash,
            "Held-out physics results and mission checkpoint differ")
    manifest = read_json(root / "data/manifest.json")
    split_count = ", ".join(f"{key} {manifest['splits'][key]['pairs']} pairs"
                            for key in ("train", "validation", "test"))
    weather_dates = results.get("weather_archive_dates")
    if weather_dates:
        dates = ". ".join(f"{split.capitalize()} UTC dates are {', '.join(weather_dates[split])}"
                          for split in ("train", "validation", "test"))
        forcing = (f"<p>{html.escape(dates)}. The archive supplies wind, waves and currents at their valid times and locations. "
                   "The vessel states, wave phase and action interventions come from the Fossen simulator. "
                   "The mission replay compares controllers at the common archive launch. The date holdouts apply to the offline forecast test.</p>")
    else:
        forcing = ""
    experiment = dict(
        frozen="Starting checkpoint",
        archive_only="Archived weather only",
        augmented="Weather augmentation",
        augmented_action_contrast="Weather and action contrast",
        training_horizon_mean="Training horizon mean",
        current_state_persistence="Current-state persistence",
        calibrated_fossen_fixed_present_weather="Calibrated Fossen, present weather held",
    )
    rows = []
    for domain, forecasts in results["domains"].items():
        for key, label in experiment.items():
            if key not in forecasts:
                continue
            scores = forecasts[key]
            measurements = scores if isinstance(scores, list) else scores["anchored"]
            endpoint = next((row for row in measurements if row["horizon_seconds"] == 30), None)
            if endpoint is None:
                continue
            decoded = None if isinstance(scores, list) else next(
                (row for row in scores["decoded"] if row["horizon_seconds"] == 30), None
            )
            contrast = results["paired_action_effect"].get(key, []) if domain in ("synthetic", "heldout_dates") else []
            contrast_end = next((row for row in contrast if row["horizon_seconds"] == 30), None)
            label += " (selected)" if key == selected else ""
            row = (domain.replace("_", " ").capitalize(), label, endpoint["windows"], f"{endpoint['position_m']:.3f}",
                   f"{endpoint['heave_m']:.3f}", f"{endpoint['pitch_deg']:.3f}", f"{decoded['pitch_deg']:.3f}" if decoded else "—",
                   f"{contrast_end['position_m']:.3f}" if contrast_end else "—")
            rows.append("<tr>" + cells_html(row) + "</tr>")
        if domain in ("synthetic", "heldout_dates"):
            null = next((row for row in results["paired_action_effect"]["no_action_conditioning"]
                         if row["horizon_seconds"] == 30), None)
            if null:
                row = (domain.replace("_", " ").capitalize(), "Zero predicted difference between actions",
                       null["windows"], "—", "—", "—", "—", f"{null['position_m']:.3f}")
                rows.append("<tr>" + cells_html(row) + "</tr>")
    phase = results["phase_sampling"]
    headers = ("Test domain", "Forecast", "Windows or pairs", "Position RMSE m", "Heave RMSE m",
               "Pitch RMSE °", "Direct decoded pitch RMSE °", "Paired action effect position RMSE m")
    dated_rows = []
    for day, by_arm in results.get("heldout_date_metrics", {}).items():
        for key in experiment:
            if key not in by_arm:
                continue
            scores = by_arm[key]
            measurements = scores if isinstance(scores, list) else scores["anchored"]
            endpoint = next((row for row in measurements if row["horizon_seconds"] == 30), None)
            if endpoint:
                dated_rows.append("<tr>" + cells_html(
                    (day, experiment[key], endpoint["windows"], f"{endpoint['position_m']:.3f}",
                     f"{endpoint['heave_m']:.3f}", f"{endpoint['pitch_deg']:.3f}")
                ) + "</tr>")
    dated_table = ""
    if dated_rows:
        dated_table = f'<h3>Forecasts by held-out weather date</h3><div class="table"><table><thead><tr>{cells_html(
            ("UTC date", "Forecast", "Windows", "Position RMSE m", "Heave RMSE m", "Pitch RMSE °"), "th")}</tr></thead><tbody>{"".join(dated_rows)}</tbody></table></div>'
    return f"""<h2>Held-out 30 s physics forecasts</h2>
<p>Validation selected {html.escape(experiment.get(selected, selected))} at step {selection['selected_step']}.
The Fossen simulation data cover all 16 star legs and contain {split_count}. Each pair starts from the same
causal history and weather sequence and takes two distinct action sequences.
The weather trials are short local windows. The archived star trajectories supply long-horizon tactical labels.</p>
{forcing}
<p>Learned forecasts use measured-state anchoring except in the direct decoded pitch column. The action column scores the difference
between outcomes under the two commands. The calibrated Fossen comparator receives the simulator's initial wave state.
The archived route test and the star's held-out weather tests cover separate windows.</p>
<div class="table"><table><thead><tr>{cells_html(headers, "th")}</tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p>The sensor cadence is {phase['sensor_seconds']:.0f} s and the Nyquist limit is {phase['nyquist_hz']:.1f} Hz.
{100 * phase['test_fraction_central_periods_below_nyquist_limit']:.1f}% of the star test's central wave periods
are shorter than {phase['minimum_unaliased_period_s']:.0f} s. The resulting phase ambiguity limits short-term wave motion prediction.</p>
{dated_table}"""


def write_report(root, verification, figures, reference, matrix):
    totals = verification["aggregate"]
    rows = verification["routes"]
    execution_path = root / "execution_verification.json"
    if not execution_path.exists():
        execution_path = root.parent / "execution_verification.json"
    execution_text = ""
    if execution_path.exists():
        execution = read_json(execution_path)
        matches = [case for case in execution["reference_cases"] if case["route"] in {row["route"] for row in rows}]
        if matches:
            exact = sum(case["exact"] for case in matches)
            maximum_position = max(case["position_max_abs_m"] for case in matches)
            maximum_command = max(case["command_max_abs_deg"] for case in matches)
            resume = "The checkpoint replay matched the uninterrupted smoke trajectory exactly." if execution["resume_exact"] else ""
            execution_text = (f"<p>Fresh {execution['reference_prefix_seconds']} s replay prefixes matched the archived "
                              f"baseline on {len(matches)} routes. {exact} were bitwise identical. The largest initial "
                              f"path coordinate difference was {maximum_position:.3g} m and the largest command "
                              f"difference was {maximum_command:.3g}°. {resume}</p>")

    def format_hours(case):
        return f"{case['elapsed_s'] / 3600:.2f}" if case else "—"

    def format_targets(case):
        return f"{case['reached_waypoints']}/{case['target_waypoints']}" if case else "—"

    body = []
    for row in rows:
        learned, frozen, baseline = (row.get(name) for name in ("sail_jepa", "frozen_sail_jepa", "calibrated_nmpc"))
        change = row.get("elapsed_change_pct")
        status = learned["terminal"].replace("_", " ") if learned else "Pending"
        if "audit_error" in row:
            status = "Audit error: " + row["audit_error"]
        elif learned and learned.get("error"):
            status += " — " + learned["error"]
        elif "last_reported_progress" in row:
            progress = row["last_reported_progress"]
            status += f" · reported {progress['reached_waypoints']}/{progress['target_waypoints']} targets at "
            status += f"{progress['simulated_seconds'] / 3600:.2f} h"
        training_change = row.get("frozen_elapsed_change_pct")
        cells = [Path(row["route"]).stem, status, format_targets(learned), format_targets(frozen), format_targets(baseline),
                 format_hours(learned), format_hours(frozen), format_hours(baseline),
                 f"{training_change:+.2f}%" if training_change is not None else "—", f"{change:+.2f}%" if change is not None else "—",
                 f"{learned['minimum_executed_depth_m']:.1f}" if learned else "—"]
        body.append("<tr>" + cells_html(cells) + "</tr>")
    image_tags = []
    for path in figures:
        label = path.stem.replace("_", " ")
        href = html.escape(os.path.relpath(path, root), quote=True)
        image_tags.append(f'<figure><img src="{href}" alt="{html.escape(label)}" loading="lazy">'
                          f'<figcaption>{html.escape(label)}</figcaption></figure>')
    attachments = [(root / "verification.json", "Independent audit and per-target results"),
                   (root / "controller_comparison.json", "Per-route results across tested configurations"),
                   (root / "missions/protocol.json", "New-run protocol"),
                   (reference / "protocol.json", "Archived calibrated NMPC protocol")]
    if (root / "frozen_navigation/missions/protocol.json").exists():
        attachments.append((root / "frozen_navigation/missions/protocol.json", "Frozen checkpoint replay protocol"))
    for historical in HISTORICAL_STUDIES.values():
        attachments.append((historical, historical.parent.name))
    if execution_text:
        attachments.append((execution_path, "Replay parity and exact resume checks"))
    for name in ("protocol.json", "heldout_physics.json", "checkpoint_selection.json", "data/manifest.json", "data/audit.json", "REPRODUCE.txt"):
        path = root / name
        if path.exists():
            attachments.append((path, name))
    links = " · ".join(link(root, path, label) for path, label in attachments)
    status_text = "All route records audited" if totals["complete"] else "Provisional comparison"
    pair_count = totals["paired_completed_routes"]
    total_change = totals["paired_elapsed_change_pct"]
    travel = (f"Over the {pair_count} matched routes completed by both controllers, the change in total "
              f"travel time is {total_change:+.2f}%. SAIL-JEPA is faster on {totals['faster_routes']}, "
              f"tied on {totals['tied_routes']}, and slower on {totals['slower_routes']}."
              if total_change is not None else "Travel time comparison is pending matched completed routes.")
    training_change = totals["frozen_paired_total_change_pct"]
    training_comparison = (
        f"Compared with the frozen checkpoint on {totals['frozen_paired_completed_routes']} jointly completed routes, "
        f"multiday training changes total travel time by {training_change:+.2f}%. Multiday is faster on "
        f"{totals['frozen_faster_routes']}, tied on {totals['frozen_tied_routes']}, and slower on {totals['frozen_slower_routes']}."
        if training_change is not None else "Training-effect comparison is pending jointly completed checkpoint pairs."
    )
    outside_star = [row for row in rows
                    if row.get("frozen_elapsed_change_pct") is not None
                    and Path(row["route"]).stem != "offshore_train_spokes"]
    outside_star_text = ""
    if len(outside_star) == totals["expected_routes"] - 1:
        old_seconds = sum(row["frozen_sail_jepa"]["elapsed_s"] for row in outside_star)
        new_seconds = sum(row["sail_jepa"]["elapsed_s"] for row in outside_star)
        outside_star_text = (
            f"<p>Across the {len(outside_star)} routes outside the fine-tuning star, total time changed "
            f"{100 * (new_seconds / old_seconds - 1):+.2f}% versus the frozen checkpoint. The full mission suite "
            "includes the training star for continuity with the previous studies. Some other routes were seen "
            "by the inherited checkpoint. The geographic replay and the offline held-out dates answer different questions.</p>"
        )
    report = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>SAIL-JEPA route verification</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1180px;margin:2.5rem auto;padding:0 1.2rem;color:#203849}}
table{{border-collapse:collapse;width:100%;font-size:.875rem}} th,td{{border-bottom:1px solid #d5e0e5;padding:.5rem;text-align:left}}
th{{background:#e8f3f5}} h1,h2{{line-height:1.2}} a{{color:#076f68}} img{{width:100%;height:auto}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,370px),1fr));gap:1rem}}
figure{{margin:.5rem 0}} figcaption{{font-size:.82rem}} .table{{overflow:auto}} .status{{padding:1rem;border-left:4px solid #137e76;background:#eef7f6}}
.matrix table{{white-space:nowrap}} .matrix tbody th{{position:sticky;left:0}}
.matrix td.completed{{background:#eef7f6}} .matrix td.failure{{background:#f9eae8}} .matrix td.pending{{color:#677784}}
</style>
<h1>SAIL-JEPA trained with varied weather on the offshore star</h1>
<p class="status"><strong>{status_text}.</strong> SAIL-JEPA completed {totals['completed_new_missions']} of
{totals['expected_routes']} planned routes so far. The audit verified {totals['verified_new_arrivals']} of
{totals['required_targets']} planned waypoint targets. The frozen checkpoint completed {totals['completed_frozen_missions']} routes and
reached {totals['verified_frozen_arrivals']} targets. {travel}</p>
<h2>Same-route comparison</h2>
<p>New SAIL-JEPA runs are compared with the archived calibrated NMPC runs on the same GPX routes, starting state and weather replay.
SAIL-JEPA generates 30 s candidate trajectories with calibrated Fossen dynamics and scores their controls with a tactical reference and
latent terms. The archived calibrated NMPC uses a 20 s IPOPT solve. The comparison measures this combined controller change. The latent
counter records how often the latent terms choose a different command from the physically scored grid with the tactical reference held fixed.</p>
{execution_text}
<p>{training_comparison}</p>
{outside_star_text}
<p>The checkpoint pair measures the effect of replacing the frozen checkpoint with the multiday fine-tuned checkpoint.
The archive-only fine-tuning arm is part of the offline forecast comparison.</p>
<p>The learned controller supplied {totals['learned_decisions']:,} of {totals['decisions']:,} audited commands.
The tactical reference influenced {totals['tactical_applied_decisions']:,} decisions.
The within-cycle latent score changed {totals['same_grid_latent_choice_differs']:,} grid selections.
Travel time differences use completed pairs only.</p>
<div class="table"><table><thead><tr><th>GPX route</th><th>Multiday outcome</th><th>Multiday targets</th><th>Frozen targets</th>
<th>NMPC targets</th><th>Multiday h</th><th>Frozen h</th><th>NMPC h</th><th>Time vs frozen</th><th>Time vs NMPC</th><th>Min depth m</th></tr></thead>
<tbody>{''.join(body)}</tbody></table></div>
{matrix_section(matrix, rows)}
{physics_section(root, verification['mission_model_sha256'])}
<h2>Executed trajectories and waypoint progress</h2>
<p>Waypoint counts use the first ordered 5 s actual-state arrival within 40 m. Chart depths are the minimum substep values recorded by the simulator.
The benchmark uses archived marine forcing and an empty AIS feed. The SAIL-JEPA AIS encoder can accept contacts from a populated feed.</p>
{''.join(tag for path, tag in zip(figures, image_tags) if not path.stem.endswith('_tracks'))}
<div class="gallery">{''.join(tag for path, tag in zip(figures, image_tags) if path.stem.endswith('_tracks'))}</div>
<p>{links}</p>
</html>"""
    target = root / "report_en.html"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(report, encoding="utf-8")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=ROOT)
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    folder = args.study_dir / "missions"
    protocol, digest, checked = validate_protocol(folder)
    reference, reference_digest, reference_checked = validate_protocol(args.reference_dir)
    require(protocol["reference_protocol"]["sha256"] == reference_digest, "Archived reference protocol digest mismatch")
    for key in (*CONDITIONS, "compiled"):
        require(protocol[key] == reference[key], f"Archived reference differs on {key}")
    frozen_folder = args.study_dir / "frozen_navigation/missions"
    frozen_protocol, frozen_digest, frozen_checked = None, None, {}
    if (frozen_folder / "protocol.json").exists():
        frozen_protocol, frozen_digest, frozen_checked = validate_protocol(frozen_folder)
        same = {key: value for key, value in protocol.items() if key != "model"}
        same_frozen = {key: value for key, value in frozen_protocol.items() if key != "model"}
        require(same == same_frozen, "Frozen and multiday controllers differ beyond model checkpoint")
        require(protocol["model"]["sha256"] != frozen_protocol["model"]["sha256"], "Checkpoint arms are duplicates")
    frozen_reference_hashes = reference_trace_hashes(args.reference_dir)
    routes = protocol["routes"]
    require(len({Path(route).stem for route in routes}) == len(routes), "Route stems are ambiguous")
    require(set(routes) <= set(reference["routes"]), "Some routes have no archived baseline")
    rows, plot_cases = [], {}
    for route, route_digest in sorted(routes.items()):
        _, points = read_gpx(folder, route, route_digest)
        row = dict(route=route, required_targets=len(points) - 1, elapsed_change_pct=None, frozen_elapsed_change_pct=None)
        row["audit_passed"] = False
        name = Path(route).stem
        learned_path = folder / f"{name}_{SAIL_ARM}.json.gz"
        baseline_path = args.reference_dir / f"{name}_{REFERENCE_ARM}.json.gz"
        try:
            require(reference["routes"][route] == route_digest, "Baseline GPX differs")
            baseline = audit_case(baseline_path, args.reference_dir, reference, reference_digest, route, REFERENCE_ARM)
            require(baseline.summary["trace_sha256"] == frozen_reference_hashes[route], "Historical trace digest mismatch")
            declared_baseline = protocol["baseline"][route]
            require(baseline.summary["trace_sha256"] == declared_baseline["sha256"], "Historical trace differs from run protocol")
            require(baseline.summary["elapsed_s"] == declared_baseline["elapsed_s"], "Historical travel time differs from run protocol")
            row["calibrated_nmpc"] = baseline.summary
            row["calibrated_nmpc_events"] = baseline.events
            cases = [("Calibrated NMPC, archived", "#627587", baseline)]
            frozen_path = frozen_folder / f"{name}_{SAIL_ARM}.json.gz"
            if frozen_protocol and frozen_path.exists():
                frozen = audit_case(frozen_path, frozen_folder, frozen_protocol, frozen_digest, route, SAIL_ARM)
                matching_initial_conditions(frozen.initial, baseline.initial)
                if frozen_protocol.get("maximum_seconds") is None:
                    require(frozen.summary["route_time_cap_s"] == baseline.summary["route_time_cap_s"],
                            "Frozen checkpoint route duration limit differs")
                row["frozen_sail_jepa"] = frozen.summary
                row["frozen_sail_jepa_events"] = frozen.events
                cases.append(("Frozen SAIL-JEPA", "#a76b3d", frozen))
            elif (status_path := frozen_folder / f"{name}_{SAIL_ARM}.progress.json").exists():
                row["last_reported_frozen_progress"] = read_json(status_path)
            if learned_path.exists():
                learned = audit_case(learned_path, folder, protocol, digest, route, SAIL_ARM)
                matching_initial_conditions(learned.initial, baseline.initial)
                if protocol.get("maximum_seconds") is None:
                    require(learned.summary["route_time_cap_s"] == baseline.summary["route_time_cap_s"],
                            "Paired route duration limits differ")
                row["sail_jepa"] = learned.summary
                row["sail_jepa_events"] = learned.events
                cases.append(("Multiday SAIL-JEPA", "#10897e", learned))
                if learned.summary["terminal"] == baseline.summary["terminal"] == "completed":
                    seconds = baseline.summary["elapsed_s"]
                    row["elapsed_change_pct"] = 100 * (learned.summary["elapsed_s"] / seconds - 1)
                frozen_summary = row.get("frozen_sail_jepa")
                if frozen_summary and learned.summary["terminal"] == frozen_summary["terminal"] == "completed":
                    row["frozen_elapsed_change_pct"] = 100 * (learned.summary["elapsed_s"] / frozen_summary["elapsed_s"] - 1)
            else:
                status_path = folder / f"{name}_{SAIL_ARM}.progress.json"
                if status_path.exists():
                    row["last_reported_progress"] = read_json(status_path)
            plot_cases[route] = cases
            row["audit_passed"] = True
        except (ValueError, AssertionError, KeyError, OSError) as exc:
            row["audit_error"] = str(exc)
        rows.append(row)

    totals = aggregate(rows, len(routes))
    verification = dict(
        aggregate=totals, routes=rows, protocol_sha256=digest, historical_protocol_sha256=reference_digest,
        frozen_protocol_sha256=frozen_digest,
        mission_model_sha256=protocol["model"]["sha256"],
        frozen_model_sha256=frozen_protocol["model"]["sha256"] if frozen_protocol else None,
        frozen_file_hash_counts={"new": checked, "frozen": frozen_checked, "historical": reference_checked},
        all_requested_targets_reached=totals["complete"] and totals["verified_new_arrivals"] == totals["required_targets"],
        frozen_all_requested_targets_reached=totals["complete"] and totals["verified_frozen_arrivals"] == totals["required_targets"],
        depth_method="Runner reports minimum GEBCO depth from executed plant substeps",
        audit_criteria=["Independent GPX parsing and route hash", "First ordered 40 m arrival from actual states",
                        "Finite 14-state trajectory and command bounds", "Rudder slew and applied flap slew",
                        "Depth/outcome consistency", "Model, source, environment and historical trace hashes",
                        "Paired initial state agreement to 1e-12 and exact initial weather"],
    )
    write_json(args.study_dir / "verification.json", verification)
    matrix = historical_matrix(rows, reference)
    write_json(args.study_dir / "controller_comparison.json", matrix)
    figures = [] if args.no_figures else plot_results(args.study_dir, rows, plot_cases)
    write_report(args.study_dir, verification, figures, args.reference_dir, matrix)
    print(json.dumps(totals, indent=2))
    if totals["audit_errors"]:
        for row in rows:
            if "audit_error" in row:
                print(f"{row['route']}: {row['audit_error']}")
        raise SystemExit(1)
    if not totals["complete"] and not args.allow_partial:
        raise SystemExit("Some finalized mission records are still pending. Use --allow-partial for a running batch.")


if __name__ == "__main__":
    main()
