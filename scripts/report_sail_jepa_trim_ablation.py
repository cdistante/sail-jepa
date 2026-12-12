"""Independently audit the on/off physical heel-trim experiment."""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scripts.benchmark_greybox_routes import write_json
from scripts.report_sail_jepa_final import audit_actual_arrivals, trim_and_solver_metrics
from scripts.report_sail_jepa_mismatch import audit_mismatch, load_trace, table
from scripts.report_sail_jepa_star_variation import link, matching_initial_conditions, require, sha, validate_protocol


ROOT = Path("runs/sail-jepa-trim-ablation-20261210")
MATRIX = Path("runs/sail-jepa-final-20261210")
ROUTE = "experiments/routes/offshore_final_spokes.gpx"
VARIANT = "weather_minus"
ARM = "sail_jepa"
TRIM_CONDITIONS = ("trim_on", "trim_off")
LABELS = {"trim_on": "Physical trim on", "trim_off": "Physical trim off"}
HEEL_LIMIT_DEG = 10.0
SHARED_MATRIX_FIELDS = (
    "model", "variant", "mismatch", "sensor_seed", "forecast_cost", "standalone_protocol", "reference_protocol",
    "compiled", "environment_files_sha256", "dt_s", "radius_m", "minimum_depth_m", "start_utc", "plant", "guidance",
    "safety", "arms", "prediction", "perturbation_notes",
)


def positive_excess(time_steps, left, right):
    """Integrate the positive part of one linear signed threshold excess."""
    high = np.maximum(left, right)
    low = np.minimum(left, right)
    above = low >= 0
    crosses = (low < 0) & (high > 0)
    duration = np.sum(time_steps[above & (high > 0)])
    integral = np.sum(time_steps[above] * 0.5 * (low[above] + high[above]))
    crossing_duration = time_steps[crosses] * high[crosses] / (high[crosses] - low[crosses])
    return float(duration + crossing_duration.sum()), float(integral + 0.5 * (crossing_duration @ high[crosses]))


def roll_metrics(times, roll_deg, *, until=None):
    """Time-weighted roll metrics using linear interpolation between recorded samples."""
    require(len(times) == len(roll_deg) > 0, "Trace must contain aligned roll samples and times")
    if until is not None and until < times[-1]:
        require(until >= times[0], "Common exposure ends before the first sample")
        upper = np.searchsorted(times, until, side="right")
        if times[upper - 1] < until:
            tail = np.interp(until, times[upper - 1:upper + 1], roll_deg[upper - 1:upper + 1])
            times = np.r_[times[:upper], until]
            roll_deg = np.r_[roll_deg[:upper], tail]
        else:
            times, roll_deg = times[:upper], roll_deg[:upper]

    steps = np.diff(times)
    left, right = roll_deg[:-1], roll_deg[1:]
    duration = float(times[-1] - times[0])
    pos_time, pos_excess = positive_excess(steps, left - HEEL_LIMIT_DEG, right - HEEL_LIMIT_DEG)
    neg_time, neg_excess = positive_excess(steps, -left - HEEL_LIMIT_DEG, -right - HEEL_LIMIT_DEG)
    above = pos_time + neg_time
    mean_squared = float(steps @ (left ** 2 + left * right + right ** 2) / (3 * duration)) if duration else None
    return dict(elapsed_s=duration, recorded_or_interpolated_samples=len(times),
                peak_abs_roll_deg=float(np.max(abs(roll_deg))),
                rms_roll_deg=float(np.sqrt(mean_squared)) if mean_squared is not None else None,
                time_above_10_deg_s=above, exposure_above_10_deg_seconds=pos_excess + neg_excess,
                fraction_above_10_deg=above / duration if duration else None)


def first_nonmatching_row(left, right, *, tolerance):
    count = min(len(left), len(right))
    unequal = np.flatnonzero(np.any(np.abs(left[:count] - right[:count]) > tolerance, axis=1))
    return int(unequal[0]) if len(unequal) else None


def verify_prefix(on, off, first_trim):
    """Same seeds must reproduce the pre-trim trajectory, including the first changed command's baseline."""
    command_index = first_nonmatching_row(on["commands"], off["commands"], tolerance=1e-8)
    state_index = first_nonmatching_row(on["states"], off["states"], tolerance=1e-9)
    issues = []
    common = min(len(on["times"]), len(off["times"]))
    if first_trim is None:
        if command_index is not None or state_index is not None or len(on["states"]) != len(off["states"]):
            issues.append("The runs diverged without an applied physical trim.")
        first_trim_report = None
    else:
        index, time_s, original, chosen = first_trim
        common = min(common, index + 1)
        if command_index != index:
            issues.append("The first command difference does not coincide with the first applied physical trim.")
        if state_index is not None and state_index <= index:
            issues.append("Executed states differ before the first physical trim took effect.")
        if index < len(off["commands"]):
            if on["times"][index] != off["times"][index] or on["times"][index] != time_s:
                issues.append("The control clocks differ at the first trim.")
            if not np.allclose(off["commands"][index], original, atol=1e-8, rtol=0):
                issues.append("The trim-off command differs from the trim-on controller's logged untrimmed choice.")
        else:
            issues.append("The trim-off trace ended before the first trim-on intervention.")
        first_trim_report = dict(control_index=index, time_s=time_s, trim_off_deg=original, trim_on_deg=chosen)

    if not np.array_equal(on["times"][:common], off["times"][:common]):
        issues.append("The logged control clocks differ across the initial common window.")
    equal_states = min(common, state_index) if state_index is not None else common
    return dict(identical_pretrim_command_count=min(common - 1, command_index) if command_index is not None else common - 1,
                same_state_through_s=float(on["times"][equal_states - 1]) if equal_states else None,
                first_applied_trim=first_trim_report, attribution_valid=not issues, attribution_issues=issues,
                first_executed_state_difference_s=float(on["times"][state_index]) if state_index is not None else None)


def audit_case(folder, protocol, protocol_sha, condition, route):
    trace_path = folder / f"{Path(route).stem}_{ARM}.json.gz"
    record = load_trace(trace_path)
    case = dict(variant=VARIANT, route=route, arm=ARM, origin="final")
    arrivals, initial = audit_actual_arrivals(record, folder, protocol, protocol_sha, case)
    mismatch = audit_mismatch(record, protocol["mismatch"], protocol["sensor_seed"])
    trim = trim_and_solver_metrics(record)
    summary, trace, diagnostics = (record[key] for key in ("summary", "trace", "diagnostics"))
    expected_cap = protocol["baseline"][route]["route_time_cap_s"]
    if protocol["maximum_seconds"] is not None:
        expected_cap = min(expected_cap, protocol["maximum_seconds"])
    require(summary["route_time_cap_s"] == expected_cap, "The true execution cap differs from the paired protocol")
    require(summary["elapsed_s"] <= expected_cap + protocol["dt_s"], "Execution continued past the route cap")
    if summary["terminal"] == "route_time_cap":
        require(summary["elapsed_s"] >= expected_cap, "Route-cap termination occurred before the declared duration")
    resumed = summary.get("resumed_from_seconds")
    if resumed is not None:
        require(0 < resumed <= summary["elapsed_s"] and resumed % protocol["dt_s"] == 0,
                "Invalid within-study resume position")
    if condition == "trim_off":
        require(trim["trim_applied"] == 0, "The trim-off run applied physical heel trim")

    first_trim = None
    for index, (row, diagnostic) in enumerate(zip(trace[:-1], diagnostics)):
        require(diagnostic.get("heel_trim_enabled") is (condition == "trim_on"), "Runtime trim switch differs from the protocol")
        if diagnostic.get("heel_trim_applied") and first_trim is None:
            require(condition == "trim_on", "The trim-off run logged an applied trim")
            first_trim = (index, row["time_s"], diagnostic["heel_trim"]["original_command_deg"], row["command_deg"])
    times = np.asarray([row["time_s"] for row in trace], dtype=float)
    states = np.asarray([row["state"] for row in trace], dtype=float)
    commands = np.asarray([row["command_deg"] for row in trace[:-1]], dtype=float).reshape(-1, 2)
    roll = np.degrees(states[:, 3])
    entry = dict(trace_path=str(trace_path), trace_sha256=sha(trace_path), protocol_sha256=protocol_sha,
                 summary=summary, ordered_arrivals=arrivals, waypoint_names=record["names"][1:],
                 actual_roll=roll_metrics(times, roll), local_trim_and_solver=trim, forcing_audit=mismatch)
    return entry, dict(initial=initial, times=times, states=states, commands=commands, roll=roll), first_trim


def same_file_entry(recorded, current):
    return recorded["sha256"] == current["sha256"] and Path(recorded["path"]).resolve() == Path(current["path"]).resolve()


def pair_protocols(study, matrix, route, *, pilot):
    status_path = matrix / "matrix_status.json"
    matrix_audit = None
    gate = None
    if not pilot:
        status = json.loads(status_path.read_bytes())
        require(status["complete"] and status["finished"] == status["expected"] == 340 and status["errors"] == 0,
                "The full matrix must finish before the trim comparison")
        audit_path = matrix / "verification.json"
        audit = json.loads(audit_path.read_bytes())
        require(audit["complete"] and audit["audited_terminal_cases"] == 340 and not audit["audit_errors"]
                and audit["runner_matrix_sha256"] == sha(status_path), "The full-matrix audit does not match the final registry")
        matrix_audit = dict(path=str(audit_path), sha256=sha(audit_path))
        gate = dict(matrix_status=dict(path=str(status_path), sha256=sha(status_path)),
                    strict_audit=matrix_audit, audited_terminal_cases=340)
    verified = {condition: validate_protocol(study / "missions" / condition) for condition in TRIM_CONDITIONS}
    matrix_path = matrix / "missions" / VARIANT / "protocol.json"
    matrix_protocol = json.loads(matrix_path.read_bytes())
    matrix_digest = sha(matrix_path)
    common = {}
    for condition, (protocol, _, _) in verified.items():
        require(protocol["variant"] == VARIANT, "This paired ablation uses the weather-minus plant")
        mode = protocol["mismatch"]
        require(mode["wind_intensity_multiplier"] == 0.8 and mode["wind_direction_offset_deg"] == -15,
                "Weather-minus truth requires wind speed ×0.8 and wind-from −15 degrees")
        require(protocol["routes"] == {route: matrix_protocol["routes"][route]}, "The route does not match the frozen GPX")
        for field in SHARED_MATRIX_FIELDS:
            require(protocol[field] == matrix_protocol[field], f"Final matrix shared input differs in {field}")
        require(protocol["baseline"][route] == matrix_protocol["baseline"][route], "Route time-cap provenance differs")
        for path, digest in matrix_protocol["sources"].items():
            require(protocol["sources"].get(path) == digest, f"The final matrix source changed: {path}")
        require(pilot or protocol["maximum_seconds"] is None, "A time-limited pilot cannot establish route performance")
        ablation = protocol["trim_ablation"]
        require(ablation["enabled"] is (condition == "trim_on"), "Unexpected runtime trim assignment")
        require(ablation["fresh_t0"] is True, "The paired experiment does not declare a fresh start")
        require(ablation["smoke"] is pilot, "The paired experiment has a different pilot mode")
        sealed_gate = ablation["matrix_completion_gate"]
        if pilot:
            require(sealed_gate is None, "The pilot includes a full-matrix completion gate")
        else:
            require(sealed_gate["audited_terminal_cases"] == gate["audited_terminal_cases"] and
                    same_file_entry(sealed_gate["matrix_status"], gate["matrix_status"]) and
                    same_file_entry(sealed_gate["strict_audit"], gate["strict_audit"]),
                    "The paired experiment has a different matrix-completion gate")
        require(same_file_entry(ablation["matrix_protocol"], dict(path=matrix_path, sha256=matrix_digest)),
                "The paired experiment is not bound to the exact final matrix protocol")
        shared = dict(protocol)
        shared["trim_ablation"] = {key: value for key, value in ablation.items() if key != "enabled"}
        common[condition] = shared
    require(common["trim_on"] == common["trim_off"], "Paired protocols differ beyond the trim-enable flag")
    return verified, dict(path=str(matrix_path), sha256=matrix_digest, shared_fields=list(SHARED_MATRIX_FIELDS),
                          matrix_status_path=str(status_path) if not pilot else None,
                          matrix_status_sha256=sha(status_path) if not pilot else None,
                          matrix_audit=matrix_audit)


def paired_results(records, arrays, first_trim):
    on, off = records["trim_on"], records["trim_off"]
    matching_initial_conditions(arrays["trim_on"]["initial"], arrays["trim_off"]["initial"])
    prefix = verify_prefix(arrays["trim_on"], arrays["trim_off"], first_trim)
    before, after = off["summary"], on["summary"]
    finished_together = before["terminal"] == after["terminal"] == "completed"
    stop = min(before["elapsed_s"], after["elapsed_s"])
    for condition, entry in records.items():
        entry["actual_roll_common_clock"] = roll_metrics(arrays[condition]["times"], arrays[condition]["roll"], until=stop)
    on_shared, off_shared = on["actual_roll_common_clock"], off["actual_roll_common_clock"]
    roll_changes = {key: on_shared[key] - off_shared[key] if on_shared[key] is not None and off_shared[key] is not None else None
                    for key in ("peak_abs_roll_deg", "rms_roll_deg", "time_above_10_deg_s", "exposure_above_10_deg_seconds")}
    if first_trim is None and (before["terminal"] != after["terminal"] or off["ordered_arrivals"] != on["ordered_arrivals"]):
        prefix["attribution_issues"].append("The runs reported different outcomes without a trim intervention.")
        prefix["attribution_valid"] = False
    return dict(pretrim_prefix=prefix, both_completed=finished_together, common_clock_s=stop,
                common_clock_roll_trim_on_minus_off=roll_changes,
                completion_time_trim_on_minus_off_s=after["elapsed_s"] - before["elapsed_s"] if finished_together else None,
                completion_time_trim_on_relative_pct=100 * (after["elapsed_s"] / before["elapsed_s"] - 1) if finished_together else None)


def verify_promoted_replay(matrix, route, trim_on, initial):
    audit = json.loads((matrix / "verification.json").read_bytes())
    prior = next(row for row in audit["variants"][VARIANT]["rows"] if row["route"] == route and row["arm"] == ARM)
    require("audit_error" not in prior, "Promoted source route did not pass its independent audit")
    try:
        matching_initial_conditions(prior["initial"], initial)
        matched_initial = True
    except (ValueError, AssertionError):
        matched_initial = False
    keys = ("terminal", "elapsed_s", "reached_waypoints", "target_waypoints", "decisions", "minimum_executed_depth_m",
            "forecast_active_decisions", "fallback_count", "tack_switches", "final_distance_to_waypoint_m")
    differences = [key for key in keys if prior["summary"][key] != trim_on["summary"][key]]
    matched_arrivals = prior["arrivals"] == trim_on["ordered_arrivals"]
    matched_peak = prior["execution"]["sampled_peak_abs_heel_deg"] == trim_on["actual_roll"]["peak_abs_roll_deg"]
    return dict(trace_path=prior["trace"], trace_sha256=prior["trace_sha256"], checked_summary_keys=list(keys),
                exact_match=matched_initial and matched_arrivals and matched_peak and not differences,
                summary_fields_that_differ=differences, matched_initial_conditions=matched_initial,
                matched_ordered_arrivals=matched_arrivals, matched_sampled_peak_roll=matched_peak)


def show_number(value, decimals=2):
    return "—" if value is None else f"{value:,.{decimals}f}"


def render_report(study, output):
    cases, paired = output["cases"], output.get("paired") or {}
    rows = []
    for condition, entry in cases.items():
        summary, trim = entry["summary"], entry["local_trim_and_solver"]
        rows.append((LABELS[condition], summary["terminal"].replace("_", " "),
                     f"{len(entry['ordered_arrivals'])}/{len(entry['waypoint_names'])}", show_number(summary["elapsed_s"] / 3600, 3),
                     show_number(summary["minimum_executed_depth_m"], 1), trim["trim_applied"], trim["raw_iteration_limits"],
                     trim["effective_grid_or_selector_fallbacks"]))
    arms_table = table(("Condition", "Terminal result", "Ordered arrivals", "Executed hours", "Minimum depth m",
                        "Applied trims", "Raw solver caps", "Effective fallbacks"), rows)

    routes = []
    if cases:
        for index, name in enumerate(next(iter(cases.values()))["waypoint_names"], 1):
            row = [index, name]
            for condition in TRIM_CONDITIONS:
                events = cases.get(condition, {}).get("ordered_arrivals", [])
                event = events[index - 1] if len(events) >= index else None
                row.extend((show_number(event["time_s"] / 3600, 3), show_number(event["distance_m"])) if event else ("—", "—"))
            routes.append(row)
    arrivals = table(("Waypoint", "GPX name", "Trim on arrival h", "Trim on distance m", "Trim off arrival h", "Trim off distance m"), routes)

    heel_rows = []
    for condition, entry in cases.items():
        for key, window in (("actual_roll", "Executed run"), ("actual_roll_common_clock", "Shared clock window")):
            data = entry.get(key)
            if data is None:
                continue
            if key == "actual_roll_common_clock" and all(
                case["actual_roll"]["elapsed_s"] == data["elapsed_s"] for case in cases.values()
            ):
                continue
            heel_rows.append((LABELS[condition], window, show_number(data["elapsed_s"] / 3600, 3), show_number(data["peak_abs_roll_deg"]),
                              show_number(data["rms_roll_deg"]), show_number(data["time_above_10_deg_s"]),
                              show_number(100 * data["fraction_above_10_deg"] if data["fraction_above_10_deg"] is not None else None, 3),
                              show_number(data["exposure_above_10_deg_seconds"])))
    heel = table(("Condition", "Window", "Hours", "Peak |roll| °", "Time-weighted RMS °", "Time above 10° s",
                  "Time above 10° %", "Excess exposure °·s"), heel_rows)

    changes = paired.get("common_clock_roll_trim_on_minus_off")
    if changes:
        parts = []
        for label, key, units in (("peak", "peak_abs_roll_deg", "°"), ("RMS", "rms_roll_deg", "°"),
                                  ("time above 10°", "time_above_10_deg_s", " s"),
                                  ("excess exposure", "exposure_above_10_deg_seconds", " °·s")):
            if changes[key] is not None:
                parts.append(f"{label} {changes[key]:+,.2f}{units}")
        delta_html = f"<p>Trim on minus trim off over the shared clock window gives {', '.join(parts)}.</p>"
    else:
        delta_html = ""

    prefix = paired.get("pretrim_prefix")
    if not output["complete"]:
        headline = "The paired audit is pending. A terminal trace is required from both arms."
    elif output["time_limited_pilot"]:
        headline = "This time-limited pilot verifies the paired protocol and audit."
    elif paired["both_completed"]:
        time_change = paired["completion_time_trim_on_minus_off_s"]
        time_pct = paired["completion_time_trim_on_relative_pct"]
        headline = f"Both controllers completed every waypoint. Trim on minus trim off was {time_change / 3600:+.3f} hours ({time_pct:+.2f}%)."
    else:
        headline = "At least one controller did not finish. Route time is only compared when both controllers complete."
    if prefix is not None and not prefix["attribution_valid"]:
        prefix_text = "Attribution check failed. " + " ".join(prefix["attribution_issues"])
    elif prefix is not None and prefix["first_applied_trim"] is not None:
        start = prefix["first_applied_trim"]
        prefix_text = (f"The traces share {prefix['identical_pretrim_command_count']:,} initial commands. At {start['time_s']:,.0f} s, "
                       f"the first trim changed flap from {start['trim_off_deg'][1]:.3f}° to {start['trim_on_deg'][1]:.3f}°.")
    elif prefix is not None:
        prefix_text = "Physical trim never changed a command. Both trajectories matched over their full execution."
    else:
        prefix_text = ""
    if promoted := output.get("promoted_trim_on_replay"):
        if promoted["exact_match"]:
            prefix_text += " The fresh trim-on run reproduced the terminal outcome, waypoint arrivals and sampled peak heel from the audited final matrix."
        else:
            prefix_text += " The fresh trim-on differed from the archived matrix replay. The audit lists the fields that differ."
    title = "SAIL-JEPA NMPC physical heel-trim ablation"
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px/1.53 system-ui,sans-serif;max-width:1100px;margin:2.5rem auto;padding:0 1.2rem;color:#203849}}
table{{border-collapse:collapse;width:100%;font-size:.875rem}} th,td{{border-bottom:1px solid #d5e0e5;padding:.5rem;text-align:left}}
th{{background:#e8f3f5}} h1,h2{{line-height:1.2}} a{{color:#076f68}} .table{{overflow:auto}}</style>
<h1>{title}</h1>
<p>{html.escape(Path(output['route']).stem)} under weaker wind. Both runs use the same archived forecast, with true plant wind speed scaled to 80% and wind-from bearing shifted by −15°. The paired policies differ only in the physical trim switch.</p>
<p><strong>{html.escape(headline)}</strong> {html.escape(prefix_text)}</p>
<h2>Route outcome</h2>{arms_table}
<h2>Realized simulated heel</h2>{heel}{delta_html}
<p>Peak uses the executed trace samples. RMS and time above 10° use a linear approximation between recorded signed roll samples. Excess exposure integrates the amount by which absolute heel exceeds 10°. These metrics describe the executed simulation.</p>
<h2>Waypoint arrivals</h2>{arrivals}
<p>Each arrival is the first actual-state position within 40 m of the next GPX waypoint. The audit reconstructs the events in order.</p>
<p>{link(study, study / 'verification.json', 'Independent audit, evidence hashes and local trim diagnostics')}</p></html>"""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=study, delete=False) as handle:
        handle.write(content)
        temporary = handle.name
    os.replace(temporary, study / "report_en.html")


def run(study, matrix, route, *, pilot):
    verified, source = pair_protocols(study, matrix, route, pilot=pilot)
    cases, arrays = {}, {}
    first_trim = None
    status_path = study / "pair_status.json"
    status = json.loads(status_path.read_bytes()) if status_path.is_file() else None
    if status is not None:
        require(status["expected"] == 2 and status["smoke"] is pilot and set(status["cases"]) == set(TRIM_CONDITIONS),
                "The runner registry does not describe the declared two-arm experiment")
    for condition, (protocol, digest, manifest) in verified.items():
        folder = study / "missions" / condition
        if status is not None:
            plan = status["cases"][condition]
            require((plan["origin"], plan["variant"], plan["route"], plan["arm"]) == (condition, VARIANT, route, ARM)
                    and Path(plan["folder"]).resolve() == folder.resolve(), "The runner registry case does not match the paired protocol")
        if (folder / f"{Path(route).stem}_{ARM}.json.gz").is_file():
            cases[condition], arrays[condition], first = audit_case(folder, protocol, digest, condition, route)
            cases[condition]["verified_protocol_file_counts"] = manifest
            if status is not None and "summary" in status["cases"][condition]:
                require(status["cases"][condition]["summary"] == cases[condition]["summary"],
                        "The runner registry and terminal trace disagree")
            if first is not None:
                first_trim = first
    complete = len(cases) == len(TRIM_CONDITIONS)
    compared = paired_results(cases, arrays, first_trim) if complete else None
    promoted = verify_promoted_replay(matrix, route, cases["trim_on"], arrays["trim_on"]["initial"]) if not pilot and "trim_on" in cases else None
    if pilot and compared:
        compared["completion_time_trim_on_minus_off_s"] = None
        compared["completion_time_trim_on_relative_pct"] = None
    sources = (Path(__file__), Path("scripts/report_sail_jepa_final.py"), Path("scripts/report_sail_jepa_mismatch.py"),
               Path("scripts/report_sail_jepa_star_variation.py"))
    return dict(complete=complete, route=route, variant=VARIANT, time_limited_pilot=pilot,
                audit_sources_sha256={str(path): sha(path) for path in sources},
                final_matrix_protocol=source, cases=cases, paired=compared, promoted_trim_on_replay=promoted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=ROOT)
    parser.add_argument("--matrix-dir", type=Path, default=MATRIX)
    parser.add_argument("--route", default=ROUTE)
    parser.add_argument("--allow-partial", action="store_true", help="Write the currently available terminal runs")
    parser.add_argument("--pilot", action="store_true", help="Audit a separate time-limited smoke run")
    args = parser.parse_args()
    try:
        result = run(args.study_dir, args.matrix_dir, args.route, pilot=args.pilot)
    except (OSError, ValueError, AssertionError, KeyError) as error:
        raise SystemExit(f"Physical trim audit failed. {error}") from error
    write_json(args.study_dir / "verification.json", result)
    render_report(args.study_dir, result)
    print(json.dumps({key: result[key] for key in ("complete", "route", "paired")}, indent=2))
    if not result["complete"] and not args.allow_partial:
        raise SystemExit("The paired physical heel-trim traces are still pending")


if __name__ == "__main__":
    main()
