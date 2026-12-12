"""Audit matched Fossen robustness trials and diagnose the archived NMPC runs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import html
import json
import os
from pathlib import Path

import numpy as np

from scripts.benchmark_greybox_routes import write_json
from scripts.report_sail_jepa_nmpc import table
from scripts.report_sail_jepa_star_variation import (
    REFERENCE, audit_case, link, matching_initial_conditions, read_gpx, read_json,
    require, sha, validate_protocol,
)

ROOT = Path("runs/sail-jepa-mismatch-20261209")
ARCHIVE = Path("runs/sail-jepa-nmpc-20261209")
ASSISTED = "sail_jepa"
CALIBRATED = "calibrated_nmpc"
PSD_TOL = 1e-10
STALL_SOG = 0.1
STALL_SECONDS = 300


def load_trace(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(count=0, median=None, p95=None, rms=None)
    return dict(count=len(values), median=float(np.median(values)),
                p95=float(np.quantile(values, 0.95)), rms=float(np.sqrt(np.mean(values ** 2))))


def decision_metrics(record):
    diagnostics = record["diagnostics"]
    require(len(diagnostics) == record["summary"]["decisions"], "Invalid decision count")
    statuses = Counter(str(row.get("status", "unreported")) for row in diagnostics)
    sources = Counter(str(row.get("source", "unreported")) for row in diagnostics)
    gate = Counter(str(row["forecast_reason"]) for row in diagnostics if row.get("forecast_reason"))
    trial_rejections = Counter(str(row["trial_rejection"]) for row in diagnostics if row.get("trial_rejection"))
    grid_rejections = Counter()
    for row in diagnostics:
        grid_rejections.update(row.get("grid_rejections", {}))
    have_adaptive = [row for row in diagnostics if row.get("adaptive_grid_commands", 0) > 0]
    adaptive_selected = sum(bool(row.get("adaptive_grid_selected")) for row in diagnostics)
    require(adaptive_selected <= len(have_adaptive), "Adaptive grid count disagrees with selection log")
    fallback = np.asarray([bool(row.get("fallback") or row.get("fallback_reason")) for row in diagnostics], dtype=bool)
    forecast_active = np.asarray([bool(row.get("forecast_active")) for row in diagnostics], dtype=bool)
    fallback_statuses = Counter(str(row.get("status", "unreported")) for row, flag in zip(diagnostics, fallback) if flag)
    by_activity = {}
    for label, flags in (("active", forecast_active), ("inactive", ~forecast_active)):
        by_activity[label] = dict(
            decisions=int(flags.sum()),
            fallbacks=int((flags & fallback).sum()),
            fallback_by_status=dict(Counter(str(row.get("status", "unreported")) for row, flag
                                            in zip(diagnostics, flags & fallback) if flag)),
        )
    curvature = {}
    indices = [i for i, row in enumerate(diagnostics)
               if row.get("forecast_active") and row.get("forecast_coefficients") is not None]
    gradients = {}
    if indices:
        weights = np.array([diagnostics[i]["forecast_coefficients"] for i in indices], dtype=float)
        if weights.shape == (len(indices), 6):
            hessian = np.empty((len(indices), 2, 2))
            hessian[:, 0, 0], hessian[:, 1, 1] = 2 * weights[:, 3], 2 * weights[:, 5]
            hessian[:, 1, 0] = hessian[:, 0, 1] = weights[:, 4]
            smallest = np.linalg.eigvalsh(hessian)[:, 0]
            groups = {"psd": smallest >= -PSD_TOL, "non_psd": smallest < -PSD_TOL}
            for label, mask in groups.items():
                curvature[label] = dict(decisions=int(mask.sum()), fallbacks=int((mask & fallback[indices]).sum()))
            coordinates = np.array([diagnostics[i].get("normalized_command", (0.0, 0.0)) for i in indices])
            grad = weights[:, 1:3] + (hessian @ coordinates[..., None]).squeeze(-1)
            gradients = {axis: distribution(abs(grad[:, i])) for i, axis in enumerate(("rudder", "flap"))}
    periods = [float(row["controller_cycle_seconds"]) for row in diagnostics if "controller_cycle_seconds" in row]
    recovery_patterns, latch_only_above_activation_by_leg = Counter(), Counter()
    for row, diagnostic in zip(record["trace"], diagnostics):
        if diagnostic.get("forecast_reason") != "common_guidance_recovery":
            continue
        guidance = row["guidance"]
        keys = [name for name in ("coastal_recovery", "coverage_recovery", "coverage_model_recovery") if guidance.get(name)]
        recovery_patterns[" + ".join(keys) or "No explicit geometry flag"] += 1
        if keys == ["coverage_model_recovery"]:
            margin = guidance.get("coverage_model_margin_m")
            activation = guidance.get("coverage_model_activation_m")
            if margin is not None and activation is not None and margin > activation:
                latch_only_above_activation_by_leg[str(row["leg"] + 1)] += 1
    return dict(
        decisions=len(diagnostics), forecast_active=int(forecast_active.sum()),
        solver_fallbacks=int(fallback.sum()), forecast_gates=dict(gate), executing_sources=dict(sources),
        status_counts=dict(statuses), fallback_by_status=dict(fallback_statuses), by_forecast_activity=by_activity,
        trial_rejections=dict(trial_rejections), seed_grid_candidate_rejections=dict(grid_rejections),
        adaptive_grid_refinements=len(have_adaptive), adaptive_grid_selected=adaptive_selected,
        learned_quadratic_curvature=curvature, learned_absolute_normalized_gradient=gradients,
        common_recovery_patterns=dict(recovery_patterns),
        coverage_latch_only_above_activation_by_leg=dict(latch_only_above_activation_by_leg),
        cycle_p95_ms=float(np.percentile(periods, 95) * 1000) if periods else None,
        cycle_deadline_misses=sum(value > 5.0 for value in periods),
    )


def navigation_metrics(record):
    trace, diagnostics = record["trace"], record["diagnostics"]
    states = np.array([row["state"] for row in trace], dtype=float)
    times = np.array([row["time_s"] for row in trace], dtype=float)
    commands = np.array([row["command_deg"] for row in trace[:-1]], dtype=float).reshape(-1, 2)
    legs = np.array([row["leg"] for row in trace[:-1]], dtype=int)
    points = np.array(record["points"], dtype=float)
    dt = np.diff(times)
    steps_ne = np.diff(states[:, :2], axis=0)
    track = np.linalg.norm(steps_ne, axis=1)
    sog = track / dt
    before_distance = np.linalg.norm(states[:-1, :2] - points[legs + 1], axis=1)
    after_distance = np.linalg.norm(states[1:, :2] - points[legs + 1], axis=1)
    heading_modes = [row["guidance"] for row in trace[:-1]]
    switches = np.array([event.get("tack_switches", 0) for event in heading_modes], dtype=int)
    switch_rows = np.flatnonzero(np.diff(switches, prepend=0) > 0)
    tack_intervals = []
    for first, last in zip(switch_rows[:-1], switch_rows[1:]):
        if legs[first] == legs[last]:
            tack_intervals.append(dict(
                start_s=float(times[first]), end_s=float(times[last]), waypoint_index=int(legs[first]) + 1,
                net_closure_m=float(before_distance[first] - before_distance[last]),
            ))
    stall_ranges = []
    start = None
    for index, value in enumerate(sog):
        if value < STALL_SOG:
            if start is None:
                start = index
        elif start is not None:
            stall_ranges.append((start, index))
            start = None
    if start is not None:
        stall_ranges.append((start, len(dt)))
    stalls = [dict(start_s=float(times[first]), end_s=float(times[last]), duration_s=float(times[last] - times[first]))
              for first, last in stall_ranges if times[last] - times[first] >= STALL_SECONDS]
    saturated = np.abs(commands) >= 15.0 - 1e-4
    to_percent = lambda count: 100.0 * count / len(dt) if len(dt) else None
    return dict(
        executed_track_m=float(track.sum()),
        track_speed_mps=float(track.sum() / dt.sum()) if len(dt) else None,
        time_away_from_waypoint_s=float(dt[before_distance - after_distance < -1e-8].sum()),
        time_below_sog_threshold_s=float(dt[sog < STALL_SOG].sum()),
        stall_count=len(stalls), stalls=stalls, stall_total_s=sum(item["duration_s"] for item in stalls),
        guidance_watchdog_recoveries=sum(bool(row.get("stall_recovery")) for row in diagnostics),
        tack_switches=record["summary"]["tack_switches"], complete_tack_intervals=len(tack_intervals),
        no_net_progress_tack_intervals=sum(item["net_closure_m"] <= 0.0 for item in tack_intervals),
        tack_intervals=tack_intervals,
        rudder_saturation_pct=to_percent(int(saturated[:, 0].sum())),
        flap_saturation_pct=to_percent(int(saturated[:, 1].sum())),
    )


def full_archive_diagnosis(root):
    verification = ARCHIVE / "verification.json"
    expected = read_json(ARCHIVE / "final_deliverables.json")["artifact_sha256"][str(verification)]
    require(sha(verification) == expected, "Archived assisted voyage verification changed")
    rows = []
    for previous in read_json(verification)["routes"]:
        item = {"route": previous["route"]}
        for field in ("assisted", "calibrated"):
            result = previous[field]
            path = Path(result["trace_path"])
            require(sha(path) == result["trace_sha256"], f"Archived trace changed: {path}")
            record = load_trace(path)
            item[field] = dict(trace_path=str(path), trace_sha256=result["trace_sha256"],
                               diagnostics=decision_metrics(record), navigation=navigation_metrics(record))
            del record
        rows.append(item)
    totals = {}
    for field in ("assisted", "calibrated"):
        statuses, fallback_statuses, gates = Counter(), Counter(), Counter()
        curvature = defaultdict(Counter)
        decisions, fallbacks = 0, 0
        for row in rows:
            metrics = row[field]["diagnostics"]
            decisions += metrics["decisions"]
            fallbacks += metrics["solver_fallbacks"]
            statuses.update(metrics["status_counts"])
            fallback_statuses.update(metrics["fallback_by_status"])
            gates.update(metrics["forecast_gates"])
            for group, counts in metrics["learned_quadratic_curvature"].items():
                curvature[group].update(counts)
        totals[field] = dict(decisions=decisions, solver_fallbacks=fallbacks, status_counts=dict(statuses),
                             fallback_by_status=dict(fallback_statuses), forecast_gates=dict(gates),
                             curvature={group: dict(counts) for group, counts in curvature.items()},
                             flap_saturation_pct=sum(row[field]["navigation"]["flap_saturation_pct"] *
                                                    row[field]["diagnostics"]["decisions"] for row in rows) / decisions)
    probe_path = ARCHIVE / "matched_forecast_probe.json"
    probe = read_json(probe_path)
    probe_groups = defaultdict(Counter)
    for row in probe["records"]:
        weights = row["integrated"]["forecast_coefficients"]
        if weights is None:
            continue
        hessian = np.array([[2 * weights[3], weights[4]], [weights[4], 2 * weights[5]]])
        group = "psd" if np.linalg.eigvalsh(hessian)[0] >= -PSD_TOL else "non_psd"
        baseline = bool(row["calibrated"]["fallback"])
        integrated = bool(row["integrated"]["fallback"])
        probe_groups[group].update(dict(states=1, calibrated_fallbacks=int(baseline),
                                        assisted_fallbacks=int(integrated),
                                        removed_fallbacks=int(baseline and not integrated),
                                        added_fallbacks=int(integrated and not baseline)))
    outcome = dict(
        routes=rows, aggregate=totals,
        matched_probe=dict(path=str(probe_path), sha256=sha(probe_path), command_delta=probe["command_delta"],
                           solver=probe["solver"], forecast_active=probe["forecast_active"],
                           curvature_groups={group: dict(values) for group, values in probe_groups.items()}),
        source_verification_sha256=expected,
        limits=("Forecast gates and solver/grid fallbacks are separate. A non-PSD additive quadratic may accompany "
                "fallbacks. The association covers executed cycles and does not identify a causal effect. "
                "The full nonlinear Fossen objective has its own curvature and constraints."),
    )
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "archived_diagnosis.json", outcome)
    print(json.dumps(totals, indent=2))


def archive_section(root):
    path = root / "archived_diagnosis.json"
    if not path.exists():
        return ""
    diagnosis = read_json(path)
    taranto = next(row for row in diagnosis["routes"] if Path(row["route"]).stem == "Taranto")
    status_rows = []
    for scope, status in (("All archived routes", diagnosis["aggregate"]), ("Taranto", taranto)):
        for arm in ("calibrated", "assisted"):
            metrics = status[arm] if scope.startswith("All") else status[arm]["diagnostics"]
            for key, count in sorted(metrics["fallback_by_status"].items(), key=lambda record: (-record[1], record[0])):
                status_rows.append((scope, arm.capitalize(), key, count))
            for key, count in metrics["forecast_gates"].items():
                status_rows.append((scope, arm.capitalize(), f"Forecast gate · {key}", count))
    curvature_rows = []
    for scope, counts in (
        ("All archived routes", diagnosis["aggregate"]["assisted"]["curvature"]),
        ("Taranto", taranto["assisted"]["diagnostics"]["learned_quadratic_curvature"]),
    ):
        for group, measures in sorted(counts.items()):
            percent = 100.0 * measures["fallbacks"] / measures["decisions"] if measures["decisions"] else 0.0
            curvature_rows.append((scope, group.replace("_", " "), measures["decisions"], measures["fallbacks"],
                                   f"{percent:.1f}%"))
    probe = diagnosis["matched_probe"]
    rudder, flap = probe["command_delta"]["rmse_deg"]
    paired_rows = [(group.replace("_", " "), values["states"], values["calibrated_fallbacks"],
                    values["assisted_fallbacks"], values["added_fallbacks"], values["removed_fallbacks"])
                   for group, values in sorted(probe.get("curvature_groups", {}).items())]
    paired = ""
    if paired_rows:
        paired = f"""<p>At the same independently sampled states, both arms use the same starting state and reference.</p>
{table(("Learned Hessian", "Paired states", "Calibrated fallbacks", "Assisted fallbacks",
        "Fallback added", "Fallback removed"), paired_rows)}"""
    saturation = [diagnosis["aggregate"][arm].get("flap_saturation_pct") for arm in ("assisted", "calibrated")]
    saturation_text = (f"Over the full archived runs, the flap command was within 0.0001° of its limit "
                       f"in {saturation[0]:.1f}% of assisted versus {saturation[1]:.1f}% of calibrated cycles."
                       if all(value is not None for value in saturation) else "")
    gate = taranto["assisted"]["diagnostics"]
    above_activation = sum(gate.get("coverage_latch_only_above_activation_by_leg", {}).values())
    recovery_count = gate["forecast_gates"].get("common_guidance_recovery", 0)
    if above_activation:
        gate_text = (f"<p>At Taranto, {recovery_count:,} forecast decisions were gated by common guidance recovery. "
                     f"In {above_activation:,} gated decisions, the only active flag was the coverage-model latch and "
                     "the measured margin already exceeded its activation threshold. The revised experiment can still "
                     "check live chart and coverage geometry during those decisions.</p>")
    else:
        gate_text = ""
    return f"""<h2>Archived controller diagnosis</h2>
<p>Forecast gates decide whether the learned term enters the objective. Solver/grid fallbacks describe the outcome of the physical
optimization on that cycle. The selector records both IPOPT codes and post-solve checks such as a cheaper grid command or an
infeasible returned trial.</p>
{table(("Scope", "Controller", "Recorded status or gate", "Decisions"), status_rows)}
{gate_text}
<p>The next table uses only active cycles with a logged six-coefficient polynomial. It shows the association between the
learned correction's curvature and fallbacks. The physical objective, feasibility constraints and visited states vary across
these cycles, so the counts cannot attribute the fallbacks to curvature.</p>
{table(("Scope", "Additive quadratic Hessian", "Active cycles", "Fallbacks", "Fallback rate"), curvature_rows)}
{paired}
<p>In the archived same-state objective probe, rudder and flap command differences had RMSE {rudder:.3f}° and {flap:.4f}° respectively.
That measures realized command sensitivity on paired states. Saturation and the rest of the physical objective shape the response.
{saturation_text}</p>"""


def audit_mismatch(record, mode, seed):
    summary, trace = record["summary"], record["trace"][:-1]
    require(summary["sensor_seed"] == seed, "Trace sensor seed differs from the protocol")
    if not trace:
        return dict(observed_cycles=0)
    truth = np.array([row["state"] for row in trace])
    observations = np.array([row["observed_state"] for row in trace])
    require(observations.shape == truth.shape and np.isfinite(observations).all(), "Invalid onboard observed state")
    gps_imu_and_other_channels = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
    np.testing.assert_array_equal(observations[:, gps_imu_and_other_channels], truth[:, gps_imu_and_other_channels])
    speeds = np.array([[row["wind"]["speed"], row["forecast_wind"]["speed"]] for row in trace])
    angle = np.array([row["wind"]["direction"] - row["forecast_wind"]["direction"] for row in trace])
    np.testing.assert_allclose(speeds[:, 0], speeds[:, 1] * mode["wind_intensity_multiplier"], rtol=0, atol=1e-10)
    np.testing.assert_allclose((angle - mode["wind_direction_offset_deg"] + 180) % 360 - 180, 0, rtol=0, atol=1e-10)
    require(all(row["wave"] == row["forecast_wave"] and row["current"] == row["forecast_current"] for row in trace),
            "The wind-mismatch arm also changed wave or current inputs")
    sensor = [row["sensor"] for row in trace]
    delay = mode["sensor_delay_s"]
    results = dict(observed_cycles=len(trace), truth_vs_forecast_max_wind_speed_delta_mps=float(abs(speeds[:, 0] - speeds[:, 1]).max()),
                   max_onboard_horizontal_velocity_delta_mps=float(np.linalg.norm(observations[:, 6:8] - truth[:, 6:8], axis=1).max()))
    if delay or mode["awa_bias_deg"] or mode["stw_noise_limit_mps"]:
        actual = np.array([row["delay_s"] for row in sensor])
        noise = np.array([row["stw_noise_draw_mps"] for row in sensor])
        speeds = np.array([row["measured_stw_mps"] for row in sensor])
        truth_stw = np.array([row["true_delayed_stw_mps"] for row in sensor])
        bias = np.array([row["apparent_wind_angle_deg"] - row["true_delayed_awa_deg"] for row in sensor])
        np.testing.assert_allclose(actual, np.r_[0, np.full(len(trace)-1, delay)], atol=1e-8, rtol=0)
        np.testing.assert_allclose((bias - mode["awa_bias_deg"] + 180) % 360 - 180, 0, rtol=0, atol=1e-10)
        np.testing.assert_allclose(speeds, np.maximum(0, truth_stw + noise), rtol=0, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(observations[:, 6:8], axis=1), speeds, rtol=0, atol=1e-10)
        require(abs(noise).max() <= mode["stw_noise_limit_mps"] + 1e-12, "Observed STW noise exceeds its bound")
        # Independently reconstruct the repeatable per-route noise stream.
        key = f"SAIL-JEPA STW v1|{seed}|{summary['route']}".encode("utf-8")
        expected = []
        for cycle in range(len(trace)):
            generator = hashlib.blake2b(key, digest_size=8)
            generator.update(cycle.to_bytes(8, "little"))
            unit_value = int.from_bytes(generator.digest(), "little") / 2**64
            expected.append(mode["stw_noise_limit_mps"] * (2 * unit_value - 1))
        np.testing.assert_array_equal(noise, expected)
        results.update(max_sensor_delay_s=float(actual.max()), max_stw_noise_draw_mps=float(abs(noise).max()))
    else:
        np.testing.assert_array_equal(observations, truth)
    depth = np.array([row["minimum_substep_depth_m"] for row in trace], dtype=float)
    require(np.isfinite(depth).all() and summary["minimum_executed_depth_m"] <= depth.min() + 1e-8,
            "Recorded true-plant depth does not match the run summary")
    return results


def read_variant(folder):
    protocol, digest, hashes = validate_protocol(folder)
    comparison_path = folder / "comparison.json"
    comparison = read_json(comparison_path) if comparison_path.exists() else {}
    runner_errors = {(row["route"], row["arm"]): row.get("error", "Runner error")
                     for row in comparison.get("process_errors", [])}
    rows = []
    for route, route_hash in sorted(protocol["routes"].items()):
        _, points = read_gpx(folder, route, route_hash)
        for arm in protocol["arms"]:
            row = dict(route=route, arm=arm, target_waypoints=len(points) - 1)
            path = folder / f"{Path(route).stem}_{arm}.json.gz"
            if path.exists():
                try:
                    case = audit_case(path, folder, protocol, digest, route, arm)
                    record = load_trace(path)
                    row.update(summary=case.summary, events=case.events, initial=case.initial,
                               control=decision_metrics(record), navigation=navigation_metrics(record))
                    if protocol.get("mismatch"):
                        require(case.summary["variant"] == protocol["variant"], "Trace condition differs from the protocol")
                        row["mismatch_audit"] = audit_mismatch(record, protocol["mismatch"], protocol["sensor_seed"])
                except (ValueError, AssertionError, KeyError, OSError) as exc:
                    row["audit_error"] = str(exc)
            elif (progress := path.with_name(path.name.removesuffix(".json.gz") + ".progress.json")).exists():
                row["progress"] = read_json(progress)
            if (route, arm) in runner_errors and "summary" not in row:
                row["runner_error"] = runner_errors[(route, arm)]
            rows.append(row)
    for route in protocol["routes"]:
        pair = [row for row in rows if row["route"] == route and "summary" in row]
        if len(pair) == 2:
            try:
                matching_initial_conditions(pair[0]["initial"], pair[1]["initial"])
                require(pair[0]["summary"]["route_time_cap_s"] == pair[1]["summary"]["route_time_cap_s"],
                        "Paired time caps differ")
            except (ValueError, AssertionError) as exc:
                for row in pair:
                    row["audit_error"] = str(exc)
    return dict(folder=str(folder), name=protocol.get("variant", folder.name), protocol_sha256=digest,
                hashes=hashes, mismatch=protocol.get("mismatch"), prediction=protocol.get("prediction"),
                sensor_seed=protocol.get("sensor_seed"), maximum_seconds=protocol.get("maximum_seconds"), rows=rows)


def variant_summary(rows):
    by_arm = {}
    for arm in sorted({row["arm"] for row in rows}):
        expected = [row for row in rows if row["arm"] == arm]
        available = [row for row in expected if "summary" in row and "audit_error" not in row]
        complete = [row for row in available if row["summary"]["terminal"] == "completed"]
        statuses, gates, rejections = Counter(), Counter(), Counter()
        for row in available:
            statuses.update(row["control"]["fallback_by_status"])
            gates.update(row["control"]["forecast_gates"])
            rejections.update(row["control"]["trial_rejections"])
        by_arm[arm] = dict(
            planned=len(expected), finalized=len(available), completed=len(complete),
            targets=sum(row["target_waypoints"] for row in expected),
            arrivals=sum(row["summary"]["reached_waypoints"] for row in available),
            mission_hours_if_all_complete=sum(row["summary"]["elapsed_s"] for row in complete) / 3600
            if len(complete) == len(expected) else None,
            solver_fallbacks=sum(row["control"]["solver_fallbacks"] for row in available),
            forecast_active=sum(row["control"]["forecast_active"] for row in available),
            adaptive_grid_selected=sum(row["control"]["adaptive_grid_selected"] for row in available),
            decisions=sum(row["control"]["decisions"] for row in available),
            deadline_misses=sum(row["control"]["cycle_deadline_misses"] for row in available),
            substep_minimum_depth_m=min((row["summary"]["minimum_executed_depth_m"] for row in available), default=None),
            stall_count=sum(row["navigation"]["stall_count"] for row in available),
            stall_hours=sum(row["navigation"]["stall_total_s"] for row in available) / 3600,
            complete_tack_intervals=sum(row["navigation"]["complete_tack_intervals"] for row in available),
            no_net_progress_tacks=sum(row["navigation"]["no_net_progress_tack_intervals"] for row in available),
            fallback_by_status=dict(statuses), forecast_gates=dict(gates), trial_rejections=dict(rejections),
        )
    pairs = defaultdict(dict)
    for row in rows:
        if "summary" in row and "audit_error" not in row and row["summary"]["terminal"] == "completed":
            pairs[row["route"]][row["arm"]] = row["summary"]["elapsed_s"]
    matching = [pair for pair in pairs.values() if {CALIBRATED, ASSISTED} <= pair.keys()]
    calibrated_seconds = sum(pair[CALIBRATED] for pair in matching)
    assisted_seconds = sum(pair[ASSISTED] for pair in matching)
    differences = [pair[ASSISTED] - pair[CALIBRATED] for pair in matching]
    return dict(arms=by_arm, completed_pairs=len(matching),
                paired_assisted_hours=assisted_seconds / 3600, paired_calibrated_hours=calibrated_seconds / 3600,
                paired_elapsed_change_pct=100 * (assisted_seconds / calibrated_seconds - 1) if calibrated_seconds else None,
                faster=sum(item < -1e-8 for item in differences), ties=sum(abs(item) <= 1e-8 for item in differences),
                slower=sum(item > 1e-8 for item in differences))


def figure(root, variants):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compared = [(label, item["aggregate"]) for label, item in variants.items()
                if item["aggregate"]["paired_elapsed_change_pct"] is not None]
    if not compared:
        return None
    labels = [f"{label} · {row['completed_pairs']} pairs" for label, row in compared]
    changes = [row["paired_elapsed_change_pct"] for _, row in compared]
    fig, axis = plt.subplots(figsize=(11, max(3.2, 1.8 + 0.48 * len(labels))))
    axis.barh(labels, changes, color=["#177d71" if change <= 0 else "#bd5648" for change in changes])
    axis.axvline(0, color="#263b4f", linewidth=1)
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    axis.set_xlabel("Assisted NMPC travel time change versus calibrated NMPC (%)")
    axis.set_title("Routes completed by both controllers under each condition")
    fig.tight_layout()
    path = root / "paired_time_change.png"
    temporary = path.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=145)
    plt.close(fig)
    temporary.replace(path)
    return path


def surrogate_section(root):
    path = root / "matched_surrogate_comparison.json"
    if not path.exists():
        return ""
    data = read_json(path)
    comparisons = []
    labels = {"calibrated": "Calibrated NMPC", "legacy": "Legacy quadratic",
              "psd_only": "PSD projection only", "revised": "Revised forecast controller"}
    for arm, metrics in data["statistics"].items():
        rms = " / ".join(f"{value:.4f}°" for value in metrics["command_delta_rmse_deg"])
        change = data["paired_changes_from_legacy"].get(arm)
        switched = f"{change['fallback_removed']} / {change['fallback_added']}" if change else "—"
        comparisons.append((labels.get(arm, arm), f"{metrics['forecast_active']}/{data['samples']}",
                            metrics["fallback_count"], metrics["negatively_curved"], rms, switched))
    revised_records = [row["revised"] for row in data["records"]]
    saturated = sum(abs(row["command_deg"][1]) >= 15.0 - 0.0001 for row in revised_records)
    roll_signal = sum(row.get("forecast_roll_energy_span", 0.0) > 0 for row in revised_records)
    trim_path = root / "trim_weight_sensitivity.json"
    trim_table = ""
    if trim_path.exists():
        trim = read_json(trim_path)
        rows = []
        for arm, config in trim["configs"].items():
            if arm == "revised" or arm.startswith("stw_aws_weight_"):
                stats = trim["statistics"][arm]
                rows.append((config["stw_aws_weight"], f"{stats['command_delta_rmse_deg'][1]:.4f}°",
                             f"{stats['fallback_count']}/{trim['samples']}"))
        trim_table = ("<h3>Offline trim-weight sensitivity</h3>"
                      "<p>The benchmark uses weight 0.25. The sweep holds the learned-cost cap at 0.12 "
                      "and measures command changes on the same held-out states.</p>"
                      + table(("STW/AWS weight", "Flap RMSE vs calibrated", "Fallbacks"), rows))
    strata = []
    for name, group in data["taranto_strata"].items():
        count = len(group["records"])
        for arm, metrics in group["statistics"].items():
            strata.append((name.replace("_", " "), labels.get(arm, arm), count, metrics["forecast_active"],
                           metrics["fallback_count"], ", ".join(f"{key} × {count}" for key, count in metrics["forecast_reasons"].items()) or "—"))
    stratum_table = ""
    if strata:
        stratum_table = table(("Taranto recovery stratum", "Controller", "States", "Forecast active",
                               "Fallbacks", "Forecast gate"), strata)
    return f"""<h2>Matched-state solver ablation</h2>
<p>Each offline arm receives the same state, causal observation, weather and reference direction.
The PSD-only arm isolates the projection. The revised arm combines all controller revisions.
Travel time comes from the separate mission replays.</p>
{table(("Controller", "Forecast active", "Fallbacks", "Non-PSD learned corrections", "Rudder / flap command RMSE vs calibrated",
        "Fallback removed / added vs legacy"), comparisons)}
<p>The revised flap sits within 0.0001° of its ±15° mechanical limit in {saturated}/{data['samples']} states.
The roll-threshold penalty differentiates candidates in {roll_signal}/{data['samples']} states.</p>
{trim_table}{stratum_table}"""


def taranto_prefix_section(root):
    path = root / "taranto_prefix_diagnostics.json"
    if not path.exists():
        return ""
    data = read_json(path)
    labels = {
        "archived_assisted": "Archived SAIL-JEPA-assisted NMPC",
        "nominal_sail_jepa": "Revised SAIL-JEPA, nominal",
        "nominal_calibrated_nmpc": "Calibrated NMPC, nominal",
        "hydrodynamics_sail_jepa": "Revised SAIL-JEPA, hydrodynamic stress",
        "hydrodynamics_calibrated_nmpc": "Calibrated NMPC, hydrodynamic stress",
    }
    rows = []
    for arm, label in labels.items():
        if arm in data:
            result = data[arm]
            objective_rejections = result.get("trial_rejection_counts", {}).get("objective_above_grid")
            rows.append((label, result["control_cycles"], result["forecast_active"],
                         result["solver_or_grid_fallbacks"], "—" if objective_rejections is None else objective_rejections))
    return ("<h2>Taranto prefix diagnostics</h2>"
            "<p>The first 20,000 simulated seconds show forecast use and solver behavior during the initial coastal leg. "
            "The two controllers can visit different states. Mission completion is audited separately.</p>"
            + table(("Controller and condition", "Cycles", "Active forecasts", "Solver/grid fallbacks",
                     "IPOPT trials above grid cost"), rows))


def taranto_leg_section(root):
    path = root / "taranto_leg_diagnostics.json"
    if not path.exists():
        return ""
    data = read_json(path)
    rows = []
    for name, result in data["data"].items():
        total = result["paired_total"]
        largest = max(result["paired_legs"], key=lambda leg: abs(leg["delta_s"]))
        rows.append((name, f"{total['delta_pct']:+.1f}%", f"{total['distance_delta_m'] / 1000:+.2f}",
                     f"{total['track_sog_delta_mps']:+.3f}",
                     f"{largest['waypoint']} ({largest['delta_s'] / 3600:+.2f} h)"))
    return ("<h2>Taranto route and leg changes</h2>"
            "<p>Changes are assisted minus calibrated. Each completed mission follows its own weather timeline.</p>"
            + table(("Condition", "Mission time", "Track length change (km)", "Track speed change (m/s)",
                     "Waypoint with largest time shift"), rows))


def report(root, variants, image_path, complete, matrix):
    overview, route_table, condition_table, outcome_table, gate_table = [], [], [], [], []
    for directory_label, item in variants.items():
        condition = item["name"] if directory_label == "missions" else directory_label
        metrics = item["aggregate"]
        differences = {"quadratic_surge_multiplier": "Quadratic surge", "quadratic_sway_multiplier": "Quadratic sway",
                       "roll_kp_multiplier": "Roll damping", "gm_multiplier": "Transverse GM",
                       "lift_coefficient_multiplier": "Wing lift", "flap_offset_deg": "Effective flap bias (°)",
                       "awa_bias_deg": "AWA bias (°)", "stw_noise_limit_mps": "STW noise bound (m/s)",
                       "sensor_delay_s": "Sensor delay (s)", "wind_intensity_multiplier": "Plant wind speed",
                       "wind_direction_offset_deg": "Plant wind-from offset (°)"}
        nondefault = []
        for key, value in (item["mismatch"] or {}).items():
            neutral = 1.0 if key.endswith("_multiplier") else 0.0
            if value != neutral:
                nondefault.append(f"{differences.get(key, key)} {value:g}")
        condition_table.append((condition, ", ".join(nondefault) or "Nominal parameters and observations",
                                item["sensor_seed"] if item["sensor_seed"] is not None else "—"))
        change = metrics["paired_elapsed_change_pct"]
        outcome_table.append((condition, metrics["completed_pairs"],
                              f"{metrics['paired_assisted_hours']:.2f} / {metrics['paired_calibrated_hours']:.2f}"
                              if metrics["completed_pairs"] else "—",
                              f"{change:+.2f}%" if change is not None else "—",
                              f"{metrics['faster']} / {metrics['ties']} / {metrics['slower']}"))
        for arm, row in metrics["arms"].items():
            hours = row["mission_hours_if_all_complete"]
            active = f"{100 * row['forecast_active'] / row['decisions']:.1f}%" if row["decisions"] else "—"
            overview.append((condition, arm, f"{row['finalized']}/{row['planned']}", f"{row['completed']}/{row['planned']}",
                             f"{row['arrivals']}/{row['targets']}", f"{hours:.2f}" if hours is not None else "—", active,
                             row["stall_count"], f"{row['no_net_progress_tacks']}/{row['complete_tack_intervals']}",
                             f"{row['solver_fallbacks']}/{row['decisions']}", row["deadline_misses"]))
            for label, key in (("Solver/selector", "fallback_by_status"), ("Forecast gate", "forecast_gates"),
                               ("IPOPT trial rejection", "trial_rejections")):
                gate_table.extend((condition, arm, label, status, count) for status, count in sorted(row[key].items()))
        for row in item["rows"]:
            summary = row.get("summary")
            progress = row.get("progress")
            if row.get("audit_error"):
                status = "Audit error · " + row["audit_error"]
            elif row.get("runner_error"):
                status = "Runner error · " + row["runner_error"]
            else:
                status = summary["terminal"] if summary else "In progress, reported" if progress else "Queued"
            if summary and summary.get("error"):
                status += " · " + summary["error"]
            arrivals = summary or progress or {}
            elapsed = arrivals.get("elapsed_s", arrivals.get("simulated_seconds"))
            route_table.append((condition, Path(row["route"]).stem, row["arm"], status,
                                f"{arrivals['reached_waypoints']}/{row['target_waypoints']}" if "reached_waypoints" in arrivals else "—",
                                f"{elapsed / 3600:.2f}" if elapsed is not None else "—",
                                f"{summary['minimum_executed_depth_m']:.1f}" if summary else "—"))
    subtitle = "All planned mission records audited" if complete else "Provisional audit"
    image = "" if image_path is None else f'<img src="{html.escape(os.path.relpath(image_path, root), quote=True)}" alt="Paired travel time changes">'
    links = [(root / "verification.json", "Independent audit and evidence"),
             (ARCHIVE / "report_en.html", "Archived assisted NMPC experiment")]
    if (root / "archived_diagnosis.json").exists():
        links.append((root / "archived_diagnosis.json", "Archived fallback status and curvature counts"))
    if (root / "matched_surrogate_comparison.json").exists():
        links.append((root / "matched_surrogate_comparison.json", "Matched-state solver ablation"))
    if (root / "trim_weight_sensitivity.json").exists():
        links.append((root / "trim_weight_sensitivity.json", "Offline trim-weight sensitivity results"))
    if (root / "taranto_prefix_diagnostics.json").exists():
        links.append((root / "taranto_prefix_diagnostics.json", "Taranto checkpoint diagnostics"))
    if (root / "taranto_leg_diagnostics.json").exists():
        links.append((root / "taranto_leg_diagnostics.json", "Taranto leg comparisons"))
    progress_table = ""
    if matrix:
        completed_rows = []
        for name, counts in matrix["variants"].items():
            avail = variants.get(name, {})
            audited = sum("summary" in row and "audit_error" not in row for row in avail.get("rows", []))
            completed_rows.append((name, f"{counts['finished']}/{counts['expected']}", audited, counts["errors"]))
        progress_table = (f"<h2>Study progress</h2><p>The matrix runner reported {matrix['finished']}/{matrix['expected']} "
                          "terminal missions at the start of this audit. Incremental waypoint counts below are progress "
                          "reports. Finalized traces receive the independent audit.</p>"
                          + table(("Condition", "Runner terminal records", "Audited terminal traces", "Runner exceptions"), completed_rows))
        links.append((root / "missions/matrix_status.json", "Matrix runner progress"))
    for path, label in ((root / "execution_verification.json", "Control and replay verification"),
                        (root / "REPRODUCE.txt", "Reproduction commands")):
        if path.exists():
            links.append((path, label))
    links.extend((Path(item["folder"]) / "protocol.json", label + " protocol") for label, item in variants.items())
    report_html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>SAIL-JEPA NMPC robustness</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1180px;margin:2.5rem auto;padding:0 1.2rem;color:#203849}}
table{{border-collapse:collapse;width:100%;font-size:.875rem}} th,td{{border-bottom:1px solid #d5e0e5;padding:.5rem;text-align:left}}
th{{background:#e8f3f5}} h1,h2{{line-height:1.2}} a{{color:#076f68}} img{{width:100%;height:auto}} .table{{overflow:auto}}
</style>
<h1>SAIL-JEPA-assisted NMPC under model and observation mismatch</h1>
<p><strong>{subtitle}.</strong> Each case uses the executed simulator state to check the first ordered arrival within 40 m of
the independently parsed GPX target. Both controllers face the same mismatch condition within a route pair.</p>
<p>Paired mission results compare the full controller configurations, including the revised objective,
candidate screening and grid fallback. The archived diagnosis covers the earlier controller.</p>
{progress_table}
{table(("Condition", "Changed parameters", "Sensor seed"), condition_table)}
<h2>Closed-loop results by condition</h2>
{table(("Condition", "Controller", "Audited", "Completed", "Targets", "All-route h", "Forecast active", "Slow episodes",
         "No-net-progress tack intervals", "Solver/grid fallbacks", "Cycle > 5 s"), overview)}
<p>A slow episode is at least {STALL_SECONDS} s continuously below {STALL_SOG} m/s speed over ground.
A no-net-progress tack interval lies between consecutive logged tack switches within one GPX leg and finishes at least
as far from the active target as it started. Individual tacks may still be necessary to sail upwind.</p>
{table(("Condition", "Completed pairs", "Assisted / calibrated h", "Paired time change", "Faster / tied / slower"), outcome_table)}
{image}
{table(("Condition", "Route", "Controller", "Outcome", "Targets", "Elapsed hours", "Minimum depth m"), route_table)}
<details><summary>Fallback statuses and forecast gates by condition</summary>
{table(("Condition", "Controller", "Category", "Recorded status", "Count"), gate_table)}</details>
{archive_section(root)}
{surrogate_section(root)}
{taranto_prefix_section(root)}
{taranto_leg_section(root)}
<p>{' · '.join(link(root, path, title) for path, title in links)}</p>
</html>"""
    target = root / "report_en.html"
    temporary = root / "report_en.tmp"
    temporary.write_text(report_html, encoding="utf-8")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=ROOT)
    parser.add_argument("--archived-diagnosis", action="store_true", help="Audit the earlier assisted and calibrated traces")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    if args.archived_diagnosis:
        full_archive_diagnosis(args.study_dir)
    missions = args.study_dir / "missions"
    matrix_path = missions / "matrix_status.json"
    matrix = read_json(matrix_path) if matrix_path.exists() else None
    if (missions / "protocol.json").exists():
        folders = {missions.name: missions}
    else:
        folders = {path.parent.name: path.parent for path in sorted(missions.glob("*/protocol.json"))}
    if not folders and not matrix:
        if args.archived_diagnosis:
            return
        parser.error("No mission protocols found in the study directory")
    variants = {}
    for name, folder in folders.items():
        item = read_variant(folder)
        item["aggregate"] = variant_summary(item["rows"])
        variants[name] = item
    audit_errors = [dict(condition=name, route=row["route"], arm=row["arm"], error=row["audit_error"])
                    for name, item in variants.items() for row in item["rows"] if "audit_error" in row]
    audited = sum("summary" in row and "audit_error" not in row for item in variants.values() for row in item["rows"])
    matrix_complete = not matrix or (matrix["complete"] and audited == matrix["expected"])
    complete = bool(variants) and not audit_errors and matrix_complete and all(
        "summary" in row for item in variants.values() for row in item["rows"]
    )
    write_json(args.study_dir / "verification.json", dict(complete=complete, variants=variants, audit_errors=audit_errors,
                                                         runner_matrix_status=matrix))
    image = None if args.no_figures else figure(args.study_dir, variants)
    report(args.study_dir, variants, image, complete, matrix)
    print(json.dumps({key: value["aggregate"] for key, value in variants.items()}, indent=2))
    if audit_errors:
        print(json.dumps(audit_errors, indent=2))
        raise SystemExit(1)
    if not complete and not args.allow_partial:
        raise SystemExit("Some finalized mission records are still pending. Use --allow-partial for a running batch.")


if __name__ == "__main__":
    main()
