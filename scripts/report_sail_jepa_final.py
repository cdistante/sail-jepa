"""Audit the final SAIL-JEPA robustness matrix and compare frozen references."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path

import numpy as np

from scripts.benchmark_greybox_routes import write_json
from scripts.report_sail_jepa_mismatch import (
    audit_mismatch, decision_metrics, load_trace, navigation_metrics, table,
)
from scripts.report_sail_jepa_star_variation import (
    link, matching_initial_conditions, read_gpx, read_json, require, sha, validate_protocol,
)


ROOT = Path("runs/sail-jepa-final-20261210")
CALIBRATED = "calibrated_nmpc"
FINAL = "sail_jepa"
OLD_LEARNED = "previous_sail_jepa"
LABELS = {CALIBRATED: "Calibrated NMPC", FINAL: "Final SAIL-JEPA NMPC", OLD_LEARNED: "Previous SAIL-JEPA NMPC"}
SHARED_PROTOCOL_FIELDS = (
    "variant", "mismatch", "sensor_seed", "dt_s", "radius_m", "minimum_depth_m", "start_utc",
    "maximum_seconds", "plant", "guidance", "safety", "environment_files_sha256", "compiled",
)


def identify(case):
    return case["variant"], case["route"], case["arm"]


def sorted_routes(rows):
    return sorted(rows, key=lambda row: (Path(row["route"]).stem.casefold(), row["arm"]))


def audit_actual_arrivals(record, folder, protocol, protocol_sha, case):
    """Reconstruct arrivals directly from executed state and independently parsed GPX."""
    summary, trace, diagnostics = record["summary"], record["trace"], record["diagnostics"]
    require((summary["variant"], summary["route"], summary["arm"]) == identify(case), "Wrong mission identifier")
    require(summary["protocol_sha256"] == protocol_sha, "Trace protocol digest differs")
    route = case["route"]
    require(summary["route_sha256"] == protocol["routes"][route], "Trace route digest differs")
    origin, points = read_gpx(folder, route, protocol["routes"][route])
    np.testing.assert_array_equal(record["origin"], origin)
    np.testing.assert_allclose(record["points"], points, atol=1e-8, rtol=0)
    require(summary["target_waypoints"] == len(points) - 1, "Wrong waypoint count")
    require(len(diagnostics) + 1 == len(trace) and len(diagnostics) == summary["decisions"],
            "The case is missing executed control intervals")

    states = np.array([row["state"] for row in trace], dtype=float)
    times = np.array([row["time_s"] for row in trace], dtype=float)
    commands = np.array([row["command_deg"] for row in trace], dtype=float)
    require(states.shape == (len(trace), 14) and commands.shape == (len(trace), 2), "Wrong trace dimensions")
    require(np.isfinite(states).all() and np.isfinite(commands).all() and np.isfinite(times).all(), "Nonfinite control or trace")
    require(times[0] == 0 and abs(times[-1] - summary["elapsed_s"]) <= 1e-8, "Invalid elapsed times")
    require(np.linalg.norm(states[0, :2] - points[0]) <= 1e-8, "The boat started outside the GPX departure")
    intervals = np.diff(times)
    period = protocol["dt_s"]
    require(np.all((intervals > 0) & (intervals <= period + 1e-7)), "Invalid control interval")
    np.testing.assert_allclose(intervals[:-1], period, atol=1e-8, rtol=0)
    if summary["terminal"] != "shallow_water":
        np.testing.assert_allclose(intervals, period, atol=1e-8, rtol=0)
    require(np.max(np.abs(commands)) <= 15 + 1e-5, "Command exceeds actuator limit")
    old_rudder = np.r_[0.0, commands[:-2, 0]][:len(diagnostics)]
    previous_controls = np.column_stack((old_rudder, np.degrees(states[:-1, 13])))
    require(np.all(abs(commands[:-1] - previous_controls) <= np.array([7.5, 5]) + 1e-5),
            "Command exceeds slew limit")
    if case.get("origin") == "final":
        guards = ("coastal_recovery", "coverage_recovery", "coverage_model_recovery", "clearance_recovery")
        for point, diagnostic in zip(trace[:-1], diagnostics):
            guidance = point["guidance"]
            require(not guidance.get("adaptive_guide_active"), "Unexpected adaptive tack action in the final run")
            if diagnostic.get("forecast_active"):
                require(diagnostic.get("ipopt_iteration_budget") == 20 and diagnostic["iterations"] <= 20,
                        "Forecast decision exceeded the selected IPOPT iteration budget")
            if diagnostic.get("heel_trim_applied"):
                require(not any(guidance.get(flag) for flag in guards), "Physical trim changed a recovery command")

    # A shallow-water termination is checked before target acquisition.
    final = len(trace) - int(summary["terminal"] == "shallow_water")
    radius = protocol["radius_m"]
    require(radius == 40, "The common arrival radius is 40 m")
    cursor, arrivals = 1, []
    for index, point in enumerate(points[1:], 1):
        distances = np.linalg.norm(states[cursor:final, :2] - point, axis=1)
        hits = np.flatnonzero(distances <= radius + 1e-8)
        if not len(hits):
            break
        offset = int(hits[0])
        row = cursor + offset
        arrivals.append(dict(waypoint_index=index, trace_index=row, time_s=float(times[row]),
                             distance_m=float(distances[offset])))
        cursor = row + 1
    require(len(arrivals) == len(record["waypoint_events"]) == summary["reached_waypoints"],
            "Reported arrival count differs from first sequential GPS arrival")
    for expected, logged in zip(arrivals, record["waypoint_events"]):
        require(expected["waypoint_index"] == logged["waypoint_index"] and abs(expected["time_s"] - logged["time_s"]) <= 1e-8,
                "Logged arrival is out of order or differs from the first observed arrival")
        require(abs(expected["distance_m"] - logged["distance_m"]) <= 1e-7, "Wrong arrival radius measurement")
        np.testing.assert_array_equal(states[expected["trace_index"]], logged["state"])
    expected_legs = np.searchsorted([event["trace_index"] for event in arrivals], np.arange(len(diagnostics)), side="right")
    np.testing.assert_array_equal([row["leg"] for row in trace[:-1]], expected_legs)
    reached_all = len(arrivals) == len(points) - 1
    require((summary["terminal"] == "completed") == reached_all, "Terminal outcome disagrees with audited arrivals")
    if reached_all:
        require(arrivals[-1]["trace_index"] == len(trace) - 1, "Execution continued after reaching the final waypoint")
    depth = summary["minimum_executed_depth_m"]
    require(np.isfinite(depth) and (depth >= protocol["minimum_depth_m"] or summary["terminal"] == "shallow_water"),
            "Unreported shallow-water crossing")
    if summary["terminal"] == "shallow_water":
        require(depth < protocol["minimum_depth_m"], "Shallow-water status with no recorded shallow trajectory")
    initial = {key: trace[0][key] for key in ("forcing_utc", "wind", "wave", "current")}
    initial.update(state=trace[0]["state"], start_utc=summary["start_utc"], archive=summary["archive"])
    return arrivals, initial


def trim_and_solver_metrics(record):
    trace, diagnostics = record["trace"], record["diagnostics"]
    summary = record["summary"]
    raw_returns = Counter()
    raw_iteration_limits = 0
    truncated, effective_grid = 0, 0
    trim, trigger_count = [], 0
    for point, diagnostic in zip(trace[:-1], diagnostics):
        status = diagnostic.get("ipopt_return_status") or diagnostic.get("status", "unreported")
        raw_returns[str(status)] += 1
        raw_iteration_limits += status == "Maximum_Iterations_Exceeded"
        accepted = bool(diagnostic.get("truncated_trial_accepted"))
        fallback = bool(diagnostic.get("fallback") or diagnostic.get("fallback_reason"))
        if accepted:
            require(not fallback and status == "Maximum_Iterations_Exceeded" and diagnostic.get("ipopt_candidate_accepted"),
                    "Invalid accepted truncated IPOPT decision")
            require(diagnostic["trial_grid_cost_delta"] <= 0, "Accepted truncated IPOPT decision exceeded grid cost")
        truncated += accepted
        effective_grid += fallback
        data = diagnostic.get("heel_trim")
        if not data:
            continue
        trigger_count += bool(data["heel_trim_triggered"])
        if not data["heel_trim_applied"]:
            continue
        last_cmd = np.array(point["command_deg"], dtype=float)
        other = np.array(data["original_command_deg"], dtype=float)
        lower, upper = np.asarray(data["command_bounds_deg"])
        require(np.all(last_cmd >= lower - 1e-8) and np.all(last_cmd <= upper + 1e-8), "Trim left the actuator or forecast box")
        require(abs(last_cmd[0] - other[0]) <= 1e-8, "Physical heel trim changed rudder")
        require(data["final_peak_heel_deg"] < data["base_peak_heel_deg"] and
                data["final_heel_excess_deg_sq"] < data["base_heel_excess_deg_sq"], "Trim failed to reduce predicted heel")
        require(data["final_progress_m"] >= data["base_progress_m"] - data["progress_loss_budget_m"] - 1e-8,
                "Trim exceeded projected progress budget")
        if "post_trim_cost" in diagnostic:
            lower_fit, upper_fit = np.asarray(diagnostic["fit_grid_bounds_deg"])
            center = 0.5 * (lower_fit + upper_fit)
            width = np.where(np.radians(upper_fit - lower_fit) > 2e-12, 0.5 * (upper_fit - lower_fit), np.degrees(1.0))
            rudder, flap = (last_cmd - center) / width
            features = np.array([1., rudder, flap, rudder ** 2, rudder * flap, flap ** 2])
            forecast_cost = float(features @ np.asarray(diagnostic["forecast_coefficients"]))
            np.testing.assert_allclose(diagnostic["normalized_command"], [rudder, flap], atol=1e-8, rtol=0)
            require(abs(forecast_cost - diagnostic["forecast_cost"]) <= 1e-8, "Post-trim forecast cost differs from executed flap")
            require(abs(diagnostic["cost"] - diagnostic["post_trim_cost"]) <= 1e-8 and
                    abs(diagnostic["cost"] - diagnostic["physical_cost"] - forecast_cost) <= 1e-8,
                    "Post-trim augmented objective does not reconcile")
            require(abs(diagnostic["physical_cost"] - data["final_physical_cost"]) <= 1e-6,
                    "Post-trim sequential and compiled physical costs disagree")
        trim.append((data["final_peak_heel_deg"] - data["base_peak_heel_deg"],
                     data["final_progress_m"] - data["base_progress_m"],
                     data["final_physical_cost"] - data["base_physical_cost"],
                     abs(last_cmd[1]) - abs(other[1])))
    require(effective_grid == summary["fallback_count"], "Effective fallback count disagrees with the trace")
    heel = np.abs(np.degrees(np.array([point["state"][3] for point in trace])))
    times = np.array([point["time_s"] for point in trace], dtype=float)
    dt = np.diff(times)
    excess = np.maximum(0.5 * (heel[:-1] + heel[1:]) - 10.0, 0.0)
    flaps = np.array([point["command_deg"][1] for point in trace[:-1]], dtype=float)
    medians = np.median(trim, axis=0).tolist() if trim else [None] * 4
    return dict(raw_solver_return_counts=dict(raw_returns), raw_iteration_limits=raw_iteration_limits,
                accepted_truncated_iterates=truncated, effective_grid_or_selector_fallbacks=effective_grid,
                trim_triggered=trigger_count, trim_applied=len(trim), trim_median_heel_delta_deg=medians[0],
                trim_median_progress_delta_m=medians[1], trim_median_physical_cost_delta=medians[2],
                trim_median_absolute_flap_delta_deg=medians[3],
                sampled_peak_abs_heel_deg=float(heel.max()), sampled_heel_over_10_count=int(np.sum(heel > 10)),
                interval_mean_heel_over_10_seconds=float(dt[excess > 0].sum()),
                heel_excess_10_integral_deg_s=float(excess @ dt),
                flap_saturation_percent=float(100 * np.mean(abs(flaps) >= 14.99)) if len(flaps) else None)


def signature(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def cached_audit(path, folder, protocol, digest, case, cache, source_digest, rehash):
    key = digest + "|" + str(path.resolve())
    cache_path = cache / (hashlib.sha256(key.encode()).hexdigest() + ".json")
    fingerprint = signature(path)
    if cache_path.is_file():
        prior = read_json(cache_path)
        if (prior.get("metadata") == [digest, fingerprint, source_digest, str(path.resolve())]
                and (not rehash or sha(path) == prior["result"]["trace_sha256"])):
            return prior["result"]
    record = load_trace(path)
    arrivals, initial = audit_actual_arrivals(record, folder, protocol, digest, case)
    summary = record["summary"]
    result = dict(summary=summary, arrivals=arrivals, initial=initial, trace=str(path),
                  trace_sha256=sha(path), protocol_sha256=digest, execution=trim_and_solver_metrics(record),
                  control=decision_metrics(record), navigation=navigation_metrics(record),
                  mismatch_audit=audit_mismatch(record, protocol["mismatch"], protocol["sensor_seed"]))
    require(signature(path) == fingerprint, f"Trace changed during audit: {path}")
    write_json(cache_path, dict(metadata=[digest, fingerprint, source_digest, str(path.resolve())], result=result))
    return result


def context_for(folder, cache):
    if folder not in cache:
        cache[folder] = validate_protocol(folder)
    return cache[folder]


def old_archive(root):
    if not (root / "matrix_status.json").is_file():
        return {}, None
    original = read_json(root / "matrix_status.json")
    rows = {}
    for variant in original["variants"]:
        path = root / variant / "comparison.json"
        if path.is_file():
            rows[variant] = { (row["route"], row["arm"]): row for row in read_json(path)["episodes"] }
    return rows, original


def check_planned_perturbation(variant, protocol):
    mode = protocol["mismatch"]
    if variant == "weather_minus":
        require(mode["wind_intensity_multiplier"] == .8 and mode["wind_direction_offset_deg"] == -15,
                "Weather-minus must apply −20% true wind speed and −15° wind-from to the plant")
    if variant == "hydrodynamics":
        require(mode["quadratic_surge_multiplier"] == 1.2 and mode["quadratic_sway_multiplier"] == 1.15,
                "Hydrodynamics must use +20% quadratic surge and +15% quadratic sway")


def audit_status(root, matrix, config, rehash):
    case_keys = [identify(case) for case in matrix["cases"]]
    require(len(case_keys) == len(set(case_keys)) == matrix["expected"], "Matrix has duplicated or omitted case identities")
    expected = {(variant, route, arm) for variant in config["variants"] for route in config["routes"]
                for arm in (CALIBRATED, FINAL)}
    require(set(case_keys) == expected, "Cases disagree with frozen model configuration")
    archived_root = Path(config["source_matrix"])
    archived, old_status = old_archive(archived_root)
    cache = root / ".audit-cache"
    cache.mkdir(exist_ok=True)
    paths = (Path(__file__), Path("scripts/report_sail_jepa_mismatch.py"), Path("scripts/report_sail_jepa_star_variation.py"))
    source_digest = {str(path): sha(path) for path in paths}
    protocols, rows = {}, {}
    errors = []
    for plan in matrix["cases"]:
        key = identify(plan)
        variant, route, arm = key
        folder = Path(plan["folder"])
        trace = folder / f"{Path(route).stem}_{arm}.json.gz"
        row = dict(variant=variant, route=route, arm=arm, origin=plan["origin"], folder=str(folder))
        rows[key] = row
        try:
            protocol, digest, _ = context_for(folder, protocols)
            final_folder = root / "missions" / variant
            final_protocol, _, _ = context_for(final_folder, protocols)
            check_planned_perturbation(variant, protocol)
            for name in SHARED_PROTOCOL_FIELDS:
                require(protocol[name] == final_protocol[name], f"Paired case protocol differs in {name}")
            require(protocol["routes"][route] == final_protocol["routes"][route], "Paired GPX route hashes differ")
            require(protocol["baseline"][route]["route_time_cap_s"] == final_protocol["baseline"][route]["route_time_cap_s"],
                    "Paired GPX route duration caps differ")
            if plan["origin"] == "archive_reuse":
                require(folder.resolve() == (archived_root / variant).resolve(), "Reused baseline is outside the frozen matrix")
                require(archived[variant][(route, arm)] == plan["summary"], "Archived baseline metadata differs")
            if trace.is_file():
                row.update(cached_audit(trace, folder, protocol, digest, plan, cache, source_digest, rehash))
                if "summary" in plan:
                    require(row["summary"] == plan["summary"], "Runner summary differs from executed trace")
                require(row["summary"]["route_time_cap_s"] == min(
                    protocol["baseline"][route]["route_time_cap_s"],
                    protocol["maximum_seconds"] or float("inf"),
                ), "Executed mission cap differs from protocol")
            elif "summary" in plan:
                raise ValueError("Completed runner case has no finalized trace")
            elif (progress := trace.with_name(trace.name.removesuffix(".json.gz") + ".progress.json")).exists():
                row["progress"] = read_json(progress)
                require(identify(row["progress"]) == key, "Queued progress belongs to another route or condition")
            if "error" in plan:
                row["runner_error"] = plan["error"]
        except (ValueError, KeyError, AssertionError, OSError) as exc:
            row["audit_error"] = str(exc)
            errors.append(dict(variant=variant, route=route, arm=arm, error=str(exc)))

    old_rows = {}
    for variant in config["variants"]:
        if config["maximum_seconds"] is not None:
            break
        supplement = root / "revised40_probe" / "missions" / variant
        supplement_status = supplement / "comparison.json"
        supplement_rows = {row["route"]: row for row in read_json(supplement_status)["episodes"]
                           if row["arm"] == FINAL} if supplement_status.is_file() else {}
        for route in config["routes"]:
            old_summary = archived.get(variant, {}).get((route, FINAL))
            folder, origin = archived_root / variant, "archived comparison"
            if old_summary is None and route in supplement_rows:
                old_summary = supplement_rows[route]
                folder, origin = supplement, "matched reference replay"
            if old_summary is None:
                continue
            trace = folder / f"{Path(route).stem}_{FINAL}.json.gz"
            try:
                protocol, digest, _ = context_for(folder, protocols)
                final = rows[(variant, route, FINAL)]
                reference = rows[(variant, route, CALIBRATED)]
                final_protocol, _, _ = context_for(root / "missions" / variant, protocols)
                for name in SHARED_PROTOCOL_FIELDS:
                    require(protocol[name] == final_protocol[name], f"Archived learned protocol differs in {name}")
                require(protocol["routes"][route] == final_protocol["routes"][route], "Archived learned GPX differs")
                old = cached_audit(trace, folder, protocol, digest, dict(variant=variant, route=route, arm=FINAL),
                                   cache, source_digest, rehash)
                require(old_summary == old["summary"], "Previous SAIL-JEPA registry metadata differs")
                require(old["summary"]["route_time_cap_s"] == final_protocol["baseline"][route]["route_time_cap_s"],
                        "Archived learned mission cap differs")
                for current in (final, reference):
                    if "initial" in current and "audit_error" not in current:
                        matching_initial_conditions(old["initial"], current["initial"])
                old_rows[(variant, route)] = dict(old, origin=origin)
            except (ValueError, KeyError, AssertionError, OSError) as exc:
                errors.append(dict(variant=variant, route=route, arm=OLD_LEARNED, error=str(exc)))

    for variant, route in sorted({(name, route) for name, route, _ in rows}):
        first, second = rows[(variant, route, FINAL)], rows[(variant, route, CALIBRATED)]
        if all("initial" in value and "audit_error" not in value for value in (first, second)):
            try:
                matching_initial_conditions(first["initial"], second["initial"])
            except (ValueError, AssertionError) as exc:
                errors.append(dict(variant=variant, route=route, arm="matched_pair", error=str(exc)))
                first["audit_error"] = second["audit_error"] = str(exc)
    return rows, old_rows, old_status, errors, source_digest


def available(row):
    return "summary" in row and "audit_error" not in row


def success(row):
    return available(row) and row["summary"]["terminal"] == "completed"


def condition_summary(rows, archived):
    pairs = {}
    armed = {arm: [row for row in rows if row["arm"] == arm] for arm in (CALIBRATED, FINAL)}
    by_arm = {}
    for arm, expected in armed.items():
        finished = [row for row in expected if available(row)]
        complete = [row for row in finished if success(row)]
        decisions = sum(row["summary"]["decisions"] for row in finished)
        fallbacks = sum(row["execution"]["effective_grid_or_selector_fallbacks"] for row in finished)
        active = sum(row["control"]["forecast_active"] for row in finished)
        by_arm[arm] = dict(
            planned=len(expected), audited=len(finished), completed=len(complete),
            reached_waypoints=sum(row["summary"]["reached_waypoints"] for row in finished),
            decision_count=decisions, forecast_active=active,
            raw_iteration_limits=sum(row["execution"]["raw_iteration_limits"] for row in finished),
            accepted_truncated_iterates=sum(row["execution"]["accepted_truncated_iterates"] for row in finished),
            effective_fallbacks=fallbacks, effective_fallback_percent=100 * fallbacks / decisions if decisions else None,
            low_speed_stall_count=sum(row["navigation"]["stall_count"] for row in finished),
            stalls_seconds=sum(row["navigation"]["stall_total_s"] for row in finished),
            no_progress_tacks=sum(row["navigation"]["no_net_progress_tack_intervals"] for row in finished),
            executed_tack_intervals=sum(row["navigation"]["complete_tack_intervals"] for row in finished),
            trim_count=sum(row["execution"]["trim_applied"] for row in finished),
            trim_trigger_count=sum(row["execution"]["trim_triggered"] for row in finished),
            heel_excess_integral_deg_s=sum(row["execution"]["heel_excess_10_integral_deg_s"] for row in finished),
            max_sampled_heel_deg=max((row["execution"]["sampled_peak_abs_heel_deg"] for row in finished), default=None),
            outcome_counts=dict(Counter(row["summary"]["terminal"] for row in finished)),
        )
    official = {row["route"]: row for row in armed[CALIBRATED]}
    alternative = {row["route"]: row for row in armed[FINAL]}
    for arm, references in ((CALIBRATED, official), (OLD_LEARNED, archived)):
        matched = [(row, references[route]) for route, row in alternative.items() if route in references
                   and success(row) and success(references[route])]
        reference_time = sum(before["summary"]["elapsed_s"] for _, before in matched)
        final_time = sum(after["summary"]["elapsed_s"] for after, _ in matched)
        delta = [after["summary"]["elapsed_s"] - before["summary"]["elapsed_s"] for after, before in matched]
        pairs[arm] = dict(count=len(delta), final_hours=final_time / 3600, reference_hours=reference_time / 3600,
                          time_change_pct=100 * (final_time / reference_time - 1) if reference_time else None,
                          faster=sum(item < -1e-8 for item in delta), tied=sum(abs(item) <= 1e-8 for item in delta),
                          slower=sum(item > 1e-8 for item in delta))
    return dict(arms=by_arm, completed_pair_summaries=pairs, archived_available=len(archived))


def result_cells(row, target_count):
    if available(row):
        summary = row["summary"]
        return summary["terminal"].replace("_", " "), f"{summary['reached_waypoints']}/{target_count}", summary["elapsed_s"] / 3600
    if row.get("audit_error") or row.get("runner_error"):
        return row.get("audit_error") or row["runner_error"], "—", None
    progress = row.get("progress")
    if progress:
        seconds = progress.get("simulated_seconds", progress.get("elapsed_s"))
        return "Reported, pending audit", f"{progress['reached_waypoints']}/{target_count}", seconds / 3600
    return "Queued", "—", None


def figure(root, variants):
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        if exc.name == "matplotlib":
            return None
        raise
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = []
    for variant, report in variants.items():
        matched = report["statistics"]["completed_pair_summaries"][CALIBRATED]
        if matched["time_change_pct"] is not None:
            series.append((f"{variant} · {matched['count']} pairs", matched["time_change_pct"]))
    if not series:
        return None
    labels, values = zip(*series)
    fig, axis = plt.subplots(figsize=(11, max(3.2, 1.9 + .42 * len(labels))))
    axis.barh(labels, values, color=["#177d71" if change <= 0 else "#bd5648" for change in values])
    axis.axvline(0, color="#263b4f", linewidth=1)
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    axis.set_xlabel("Final vs calibrated travel time change (%)")
    axis.set_title("Completed route pairs within each mismatch condition")
    fig.tight_layout()
    output = root / "paired_time_change.png"
    temporary = output.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=145)
    plt.close(fig)
    temporary.replace(output)
    return output


def probe_results(root):
    paths = {
        "weather_minus_corfu": root / "weather_minus_weak_slow_matched_states.json",
        "hydro_and_heel": root.parent / "sail-jepa-targeted-20261210" / "combined_trim_matched_states.json",
    }
    probes = {}
    for label, path in paths.items():
        if not path.is_file():
            continue
        data = read_json(path)
        retained = {key: data[key] for key in ("statistics", "summaries", "scope", "reference", "reference_sources") if key in data}
        probes[label] = dict(path=str(path), sha256=sha(path), **retained)
    return probes


def matched_probe_html(root, verification):
    panels = []
    probes = verification["matched_probes"]
    if weak := probes.get("weather_minus_corfu"):
        rows = []
        for key, label in (("reference", LABELS[OLD_LEARNED]), ("combined", LABELS[FINAL])):
            item = weak["summaries"][key]
            rows.append((label, item["states"], item["raw_iteration_caps"], item["truncated_accepts"],
                         item["executed_fallbacks"], item["material_common_objective_improvements"], f"{item['decision_ms']['p95']:.1f}"))
        physical = weak["summaries"]["combined"]["independently_integrated"]
        largest = max(abs(row["changes"][key][term]) for row in physical.values()
                      for key in ("stw_mps", "target_vmg_mps") for term in ("minimum", "maximum"))
        panels.append("<h3>Weather-minus on weak and slow Corfu states</h3>" + table(
            ("Controller", "States", "Raw iteration caps", "Accepted truncated trials", "Effective fallbacks",
             "Lower common objective", "Decision p95 ms"), rows)
            + f"<p>The largest absolute change in water speed or waypoint closing speed was {largest:.2g} m/s across the 5 s and 20 s physical probes. "
              f"{html.escape(weak['scope'])} {link(root, Path(weak['path']), 'Weather-minus matched-state evidence')}</p>")
    if combined := probes.get("hydro_and_heel"):
        rows = []
        for key, label in (("weak_slow", "Hydrodynamics · weak and slow"), ("other_hydro", "Hydrodynamics · other"),
                           ("heel_stress", "High heel")):
            stats = combined["statistics"][key]
            cap = stats["cap_vs_reference"]
            full = stats["combined_vs_reference"]
            truth = full["independently_integrated"]["20"]
            rows.append((label, full["states"], cap["truncated_accepts"], full["physical_trim_applied"],
                         full["material_common_objective_improvements"], full["material_common_objective_regressions"],
                         truth["regressions"]["stw_mps"], truth["regressions"]["target_vmg_mps"]))
        panels.append("<h3>Hydrodynamics and heel matched states</h3>" + table(
            ("Condition", "States", "Accepted truncated trials", "Physical trims", "Lower common objective", "Higher common objective",
             "Lower true water speed at 20 s", "Slower waypoint closure at 20 s"), rows)
            + f"<p>{html.escape(combined['scope'])} {link(root, Path(combined['path']), 'Hydrodynamics and heel matched-state evidence')}</p>")
    return "<h2>Matched first-command probes</h2>" + "".join(panels) if panels else ""


def write_report(root, verification, image):
    variants = verification["variants"]
    matrix, archived = verification["runner_matrix_status"], verification["archived_matrix_status"]
    overview, pairs, optimizer = [], [], []
    sections, trim_rows = [], []
    for variant, report in variants.items():
        statistics = report["statistics"]
        for arm, summary in statistics["arms"].items():
            overview.append((variant, LABELS[arm], f"{summary['audited']}/{summary['planned']}",
                             f"{summary['completed']}/{summary['planned']}", summary["reached_waypoints"],
                             summary["low_speed_stall_count"], f"{summary['no_progress_tacks']}/{summary['executed_tack_intervals']}"))
            fallback_rate = summary["effective_fallback_percent"]
            optimizer.append((variant, LABELS[arm], summary["decision_count"], summary["forecast_active"], summary["raw_iteration_limits"],
                              summary["accepted_truncated_iterates"], f"{summary['effective_fallbacks']} ({fallback_rate:.1f}%)"
                              if fallback_rate is not None else "—",
                              f"{summary['trim_count']}/{summary['trim_trigger_count']}",
                              f"{summary['max_sampled_heel_deg']:.2f}" if summary["max_sampled_heel_deg"] is not None else "—"))
        for key, summary in statistics["completed_pair_summaries"].items():
            change = summary["time_change_pct"]
            pairs.append((variant, LABELS[key], summary["count"], f"{summary['final_hours']:.2f} / {summary['reference_hours']:.2f}"
                          if change is not None else "—", f"{change:+.2f}%" if change is not None else "—",
                          f"{summary['faster']} / {summary['tied']} / {summary['slower']}"))

        route_rows = []
        for row in sorted_routes(report["rows"]):
            targets = report["target_counts"][row["route"]]
            state, arrivals, time_hours = result_cells(row, targets)
            counts = row["execution"] if available(row) else {}
            if row["arm"] == FINAL and counts.get("trim_applied"):
                trim_rows.append((variant, Path(row["route"]).stem, counts["trim_applied"],
                                  f"{counts['trim_median_heel_delta_deg']:+.2f}",
                                  f"{counts['trim_median_progress_delta_m']:+.2f}",
                                  f"{counts['trim_median_physical_cost_delta']:+.3f}",
                                  f"{counts['trim_median_absolute_flap_delta_deg']:+.2f}"))
            route_rows.append((Path(row["route"]).stem, LABELS[row["arm"]], row["origin"].replace("_", " "),
                               state, arrivals, f"{time_hours:.3f}" if time_hours is not None else "—",
                               counts.get("raw_iteration_limits", "—"), counts.get("effective_grid_or_selector_fallbacks", "—"),
                               counts.get("trim_applied", "—")))
        for route, row in sorted(report["archived_learned"].items()):
            state, arrivals, time_hours = result_cells(row, report["target_counts"][route])
            counts = row["execution"]
            route_rows.append((Path(route).stem, LABELS[OLD_LEARNED], row["origin"], state, arrivals,
                               f"{time_hours:.3f}", counts["raw_iteration_limits"],
                               counts["effective_grid_or_selector_fallbacks"], counts["trim_applied"]))
        sections.append(f"<details><summary>{html.escape(variant)} route records</summary>"
                        + table(("Route", "Controller", "Origin", "Outcome", "Ordered arrivals", "Elapsed hours",
                                 "Raw iteration limits", "Effective fallbacks", "Physical trims"), route_rows) + "</details>")
    image_html = "" if image is None else f'<img src="{html.escape(os.path.relpath(image, root), quote=True)}" alt="Paired travel time changes">'
    links = [(root / "verification.json", "Independent audit and detailed diagnostics"),
             (root / "matrix_status.json", "Runner matrix progress"), (root / "configuration.json", "Frozen final controller")]
    for path, label in ((Path(verification["configuration"]["source_matrix"]) / "matrix_status.json", "Frozen previous matrix"),
                        (ROOT.parent / "sail-jepa-targeted-20261210/report_en.html", "Targeted controller pilots"),
                        (ROOT.parent / "sail-jepa-roll-20261210/roll_probe_en.html", "Matched roll and flap probe"),
                        (ROOT.parent / "sail-jepa-mismatch-20261209/archived_diagnosis.json", "Archived solver diagnosis"),
                        (root / "taranto_priority_diagnostics.json", "Taranto leg and travel-time diagnostics"),
                        (root / "hydrodynamics_corfu_diagnosis.json", "Corfu hydrodynamics leg diagnosis"),
                        (root / "weather_minus_corfu_diagnosis.json", "Corfu weather-minus leg diagnosis"),
                        (root / "weather_minus_costiera_baseline_failure.json", "Costiera grid admissibility diagnostic"),
                        (root / "REPRODUCE.txt", "Reproduction commands")):
        if path.is_file():
            links.append((path, label))
    scope = "Complete audit" if verification["complete"] else "Provisional audit"
    archived_text = (f"The frozen matrix contains {archived['finished']}/{archived['expected']} terminal cases. "
                     f"The final matrix reuses {matrix['archive_reuse']} compatible calibrated records."
                     if archived else "The prior matrix manifest is unavailable.")
    trim_html = table(("Condition", "Route", "Applied trims", "Median peak heel Δ °", "Median progress Δ m",
                       "Median physical cost Δ", "Median absolute flap Δ °"), trim_rows) if trim_rows else ""
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Final SAIL-JEPA controller validation</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1180px;margin:2.5rem auto;padding:0 1.2rem;color:#203849}}
table{{border-collapse:collapse;width:100%;font-size:.875rem}} th,td{{border-bottom:1px solid #d5e0e5;padding:.5rem;text-align:left}}
th{{background:#e8f3f5}} h1,h2{{line-height:1.2}} a{{color:#076f68}} img{{width:100%;height:auto}} .table{{overflow:auto}} details{{margin:.75rem 0}}</style>
<h1>Final SAIL-JEPA controller validation</h1>
<p><strong>{scope}.</strong> The runner reported {matrix['finished']}/{matrix['expected']} terminal cases at the start of this audit.
The audit verified {verification['audited_terminal_cases']} terminal traces, of which {verification['completed_missions']} reached every waypoint.
Across all expected cases it has independently verified {verification['verified_waypoint_arrivals']}/{verification['planned_waypoint_targets']} ordered arrivals.
{archived_text}</p>
<p>The final controller combines the frozen 18° learned roll objective with physical flap trim at the existing 10° heel soft limit.
It initializes the 20-iteration IPOPT solve from the best feasible grid command. The original waypoint guide supplies the course.</p>
<p>Weather-minus applies true plant wind speed ×0.8 and wind-from bearing −15° while the controller retains the archived map.
Hydrodynamics applies +20% to the calibrated quadratic surge term and +15% to quadratic sway.
Both methods in each route pair share the plant condition, GPX, starting state and archive.</p>
<h2>Outcomes by condition</h2>
{table(("Condition", "Controller", "Audited", "Completed", "Verified arrivals", "Slow episodes", "Tacks without net closure"), overview)}
<p>Arrivals are the first executed actual-state positions within 40 m of the independently parsed GPX waypoint in order.
A slow episode is at least 300 s continuously below 0.1 m/s speed over ground.
A tack interval lies between consecutive logged guide switches on the same leg. Tacks without net closure can still be part of a necessary maneuver.</p>
<h2>Paired completion time</h2>
{table(("Condition", "Reference", "Completed pairs", "Final / reference h", "Time change", "Faster / tied / slower"), pairs)}
<p>The time comparisons use routes completed by both methods within the same mismatch condition. Archived earlier SAIL-JEPA coverage varies by condition.</p>
{image_html}
<h2>Solver and roll behavior</h2>
{table(("Condition", "Controller", "Executed decisions", "Forecast active", "Raw iteration caps", "Accepted truncated iterates",
        "Effective grid or selector fallbacks", "Trim applications / triggers", "Sampled peak heel °"), optimizer)}
<p>Raw IPOPT iteration caps record solver returns. Effective fallbacks count discarded solver trials and retained grid selections.
Heel is measured at the 5 s control samples. The trim results below compare local forecasts for the selected command and the command before trim.</p>
{trim_html}
{matched_probe_html(root, verification)}
<h2>Route records</h2>
<p>Incremental waypoint counts for open cases come from runner progress files. Finalized traces receive the independent audit.</p>
{''.join(sections)}
<p>{' · '.join(link(root, path, label) for path, label in links)}</p></html>"""
    path = root / "report_en.html"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=ROOT)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--verify-trace-hashes", action="store_true", help="Recompute cached raw trace digests")
    args = parser.parse_args()
    root = args.study_dir
    matrix_snapshot = (root / "matrix_status.json").read_bytes()
    matrix = json.loads(matrix_snapshot)
    config = read_json(root / "configuration.json")
    rows, old_rows, old_status, errors, sources = audit_status(root, matrix, config, args.verify_trace_hashes)
    variants = {}
    for variant in config["variants"]:
        entries = [row for (name, _, _), row in rows.items() if name == variant]
        old = {route: row for (name, route), row in old_rows.items() if name == variant}
        target_counts = {}
        protocol = read_json(root / "missions" / variant / "protocol.json")
        for route in config["routes"]:
            _, points = read_gpx(root / "missions" / variant, route, protocol["routes"][route])
            target_counts[route] = len(points) - 1
        variants[variant] = dict(statistics=condition_summary(entries, old), rows=entries, archived_learned=old,
                                 target_counts=target_counts, mismatch=protocol["mismatch"])
    audited = sum(available(row) for row in rows.values())
    completed = sum(success(row) for row in rows.values())
    complete = matrix["complete"] and audited == matrix["expected"] and not errors
    arrivals = sum(row["summary"]["reached_waypoints"] for row in rows.values() if available(row))
    waypoint_targets = sum(sum(chapter["target_counts"].values()) * 2 for chapter in variants.values())
    verification = dict(complete=complete, audited_terminal_cases=audited, completed_missions=completed,
                        verified_waypoint_arrivals=arrivals, planned_waypoint_targets=waypoint_targets,
                        all_requested_waypoints_reached=complete and completed == matrix["expected"],
                        runner_matrix_sha256=hashlib.sha256(matrix_snapshot).hexdigest(),
                        runner_matrix_status=matrix, archived_matrix_status=old_status, configuration=config,
                        audit_sources_sha256=sources, audit_errors=errors, variants=variants, matched_probes=probe_results(root))
    write_json(root / "verification.json", verification)
    image = None if args.no_figures else figure(root, variants)
    write_report(root, verification, image)
    print(json.dumps({key: verification[key] for key in ("complete", "audited_terminal_cases", "completed_missions", "audit_errors")}, indent=2))
    if errors:
        raise SystemExit(1)
    if not complete and not args.allow_partial:
        raise SystemExit("Some finalized mission records are still pending. Use --allow-partial for a running batch.")


if __name__ == "__main__":
    main()
