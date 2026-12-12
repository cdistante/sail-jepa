"""Independently audit the learned-objective × physical-trim experiment."""

from __future__ import annotations

import argparse
from collections import Counter
import html
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from scripts.report_sail_jepa_final import audit_actual_arrivals, trim_and_solver_metrics
from scripts.report_sail_jepa_mismatch import audit_mismatch, load_trace, table
from scripts.report_sail_jepa_star_variation import link, matching_initial_conditions, read_gpx, require, sha, validate_protocol
from scripts.report_sail_jepa_trim_ablation import (
    ARM, MATRIX, ROUTE as OFFSHORE_ROUTE, SHARED_MATRIX_FIELDS, TRIM_CONDITIONS, VARIANT,
    first_nonmatching_row, paired_results, roll_metrics, same_file_entry,
)
from scripts.report_sail_jepa_trim_all_routes import (
    ROLL_KEYS, check_file, check_gate, file_version, ranked, scalar, snapshot, study_context as previous_context, write_atomic,
)


ROOT = Path("runs/sail-jepa-factorial-20261212")
KIND = "weather_minus_sail_jepa_factorial"
ARCHIVED = "audited_objective_on_reuse"
FRESH = "fresh_objective_off"
CELLS = ("j1_t1", "j1_t0", "j0_t1", "j0_t0")
LABELS = {"j1_t1": "JEPA cost on · trim on", "j1_t0": "JEPA cost on · trim off",
          "j0_t1": "JEPA cost zero · trim on", "j0_t0": "JEPA cost zero · trim off"}
INTERACTION_SIGNS = {"j1_t1": 1, "j1_t0": -1, "j0_t1": -1, "j0_t0": 1}


def cell_name(enabled, condition):
    return f"j{int(enabled)}_t{int(condition == 'trim_on')}"


def study_context(study, matrix):
    config, config_file = snapshot(study / "configuration.json")
    status, status_file = snapshot(study / "factorial_status.json")
    require(config["kind"] == KIND and config["variant"] == VARIANT and config["smoke"] is False and status["smoke"] is False,
            "The report requires the full weather-minus factorial protocol")
    source = config["objective_on"]
    archive = Path(source["study"])
    prior, prior_audit_file = snapshot(archive / "verification.json")
    require(prior["complete"] is True and prior["audited_terminal_cases"] == prior["expected_cases"] == 34
            and not prior["audit_errors"] and prior["aggregate"]["pairing_attribution_verified_count"] == 17,
            "The objective-on suite is not independently verified")
    require(same_file_entry(source["verification"], prior_audit_file), "The archived objective-on audit changed")
    old_status, old_cases, routes, targets, old_fresh, _, old_offshore, old_provenance = previous_context(archive, matrix)
    for key, file in (("configuration", old_provenance["configuration"]), ("pair_status", old_provenance["registry"])):
        require(same_file_entry(source[key], file), f"The archived objective-on {key} seal changed")
    require(same_file_entry(prior["provenance"]["registry"], old_provenance["registry"])
            and same_file_entry(prior["provenance"]["configuration"], old_provenance["configuration"])
            and old_status["complete"] is True, "The objective-on proof is detached from its frozen registry")
    prior_by_route = {row["route"]: row for row in prior["routes"]}
    require(len(routes) == len(prior_by_route) == 17 and set(prior_by_route) == set(routes) == set(source["cases"]),
            "The new factorial and archived route sets differ")
    require(config["routes"] == routes and config["conditions"] == {"trim_on": True, "trim_off": False},
            "The suite changed its route hashes or trim conditions")
    canonical_path = matrix / "missions" / VARIANT / "protocol.json"
    canonical, canonical_file = snapshot(canonical_path)
    check_gate(config["matrix_completion_gate"], old_provenance["matrix_completion_gate"])
    require(same_file_entry(config["matrix_protocol"], canonical_file), "The factorial changed the Final protocol")
    require(config["controller"] == json.loads((matrix / "configuration.json").read_bytes())["controller"],
            "The factorial changed the Final controller profile")
    runner = check_file(config["runner"], Path(config["runner"]["path"]))

    new_protocols, neutral = {}, {}
    for condition in TRIM_CONDITIONS:
        folder = study / "missions" / condition
        protocol, digest, manifest = validate_protocol(folder)
        new_protocols[condition] = (protocol, digest, manifest)
        for field in SHARED_MATRIX_FIELDS:
            require(protocol[field] == canonical[field], f"Objective-off shared setting changed in {field}")
        require(protocol["routes"] == routes and protocol["baseline"] == canonical["baseline"] and protocol["maximum_seconds"] is None,
                "Objective-off routes or caps differ from the canonical suite")
        require(all(protocol["sources"].get(p) == h for p, h in canonical["sources"].items()) and
                protocol["sources"].get(runner["path"]) == runner["sha256"], "Objective-off uses modified or unsealed controller code")
        ablation = protocol["learned_cost_ablation"]
        require(ablation["enabled"] is False and ablation["fresh_t0"] is True and
                same_file_entry(ablation["objective_on_verification"], prior_audit_file),
                "Invalid objective-off treatment or archived source seal")
        trim = protocol["trim_ablation"]
        require(trim["enabled"] is (condition == "trim_on") and trim["fresh_t0"] is True and trim["smoke"] is False,
                "Invalid runtime trim treatment")
        require(same_file_entry(trim["matrix_protocol"], canonical_file), "Objective-off trim protocol is detached from Final")
        check_gate(trim["matrix_completion_gate"], old_provenance["matrix_completion_gate"])
        neutral[condition] = {**protocol, "trim_ablation": {k: v for k, v in trim.items() if k != "enabled"}}
    require(neutral["trim_on"] == neutral["trim_off"], "Objective-off protocols differ beyond the trim switch")

    entries = status["cases"]
    indexed = {(case["route"], cell_name(case["learned_cost_enabled"], case["condition"])): case for case in entries}
    require(set(indexed) == {(route, name) for route in routes for name in CELLS} and len(entries) == len(indexed) == status["expected"] == 68,
            "The suite must register each of the 68 cells exactly once")
    require(sum("summary" in case for case in entries) == status["finished"] and
            sum("error" in case for case in entries) == status["errors"] and status["fresh_objective_off_expected"] == 34 and
            status["audited_objective_on_reuse"] == 34 and status["complete"] is (status["finished"] == 68 and not status["errors"]),
            "Factorial registry counts differ from the case records")
    for (route, name), case in indexed.items():
        condition = case["condition"]
        enabled = case["learned_cost_enabled"]
        require(condition in TRIM_CONDITIONS and isinstance(enabled, bool) and (case["arm"], case["variant"]) == (ARM, VARIANT),
                "Invalid factorial registry case role")
        folder = Path(case["folder"])
        if enabled:
            sealed = source["cases"][route][condition]
            prior_case = prior_by_route[route]["cases"][condition]
            old_protocol = (old_offshore if route == OFFSHORE_ROUTE else old_fresh)[condition]
            require(case["origin"] == ARCHIVED and Path(sealed["folder"]).resolve() == folder.resolve()
                    and Path(old_cases[route, condition]["folder"]).resolve() == folder.resolve()
                    and case["summary"] == prior_case["summary"] == old_cases[route, condition]["summary"],
                    f"Archived case does not match the previously audited case {route}, {name}")
            require(same_file_entry(sealed["protocol"], {"path": folder / "protocol.json", "sha256": old_protocol[1]}) and
                    same_file_entry(sealed["trace"], {"path": prior_case["trace_path"], "sha256": prior_case["trace_sha256"]}),
                    f"Archive seal changed for {route}, {name}")
        else:
            require(case["origin"] == FRESH and folder.resolve() == (study / "missions" / condition).resolve(),
                    f"Fresh archive path or origin for {route}, {name} is invalid")
    provenance = dict(configuration=config_file, registry=status_file, runner=runner, objective_on=source,
                      final_matrix_protocol=canonical_file, matrix_completion_gate=config["matrix_completion_gate"],
                      objective_off_protocols={c: dict(path=str(study / "missions" / c / "protocol.json"), sha256=p[1], files=p[2])
                                               for c, p in new_protocols.items()})
    return status, indexed, routes, targets, new_protocols, old_fresh, old_offshore, prior_by_route, provenance


def objective_audit(record, enabled):
    diagnostics = record["diagnostics"]
    active = np.array([bool(row.get("forecast_active")) for row in diagnostics], dtype=bool)
    count = int(active.sum())
    summary = record["summary"]
    require(count == summary["forecast_active_decisions"] and len(active) - count == summary["forecast_fallback_count"],
            "Forecast gate occupancy disagrees with the trace summary")
    require(all(bool(row.get("forecast_reason")) != is_active for row, is_active in zip(diagnostics, active)),
            "Forecast eligibility and fallback reasons are inconsistent")
    fitted = np.zeros((len(diagnostics), 6), dtype=float)
    for index, row in enumerate(diagnostics):
        if not enabled:
            require(row.get("learned_cost_enabled") is False and "applied_forecast_coefficients" in row,
                    "An objective-off cycle lacks the runtime treatment or fitted/packed distinction")
        if active[index]:
            weights = np.asarray(row["forecast_coefficients"], dtype=float)
            require(weights.shape == (6,) and np.isfinite(weights).all() and np.max(np.abs(weights)) >= 1e-7,
                    "The active forecast lacks a viable, nonflat provisional fitted objective")
            require(row.get("ipopt_iteration_budget") == 20 and row.get("source") == "sail_jepa_nmpc",
                    "The eligible cycle bypassed the selected Final optimization path")
            fitted[index] = weights
            if not enabled:
                applied = np.asarray(row["applied_forecast_coefficients"], dtype=float)
                require(applied.shape == (6,) and np.array_equal(applied, np.zeros(6)),
                        "An eligible objective-off cycle supplied a nonzero packed coefficient")
        else:
            require(row.get("forecast_coefficients") is None and (enabled or row["applied_forecast_coefficients"] is None),
                    "An ineligible cycle carried forecast coefficients")

    live = [row for row, is_active in zip(diagnostics, active) if is_active]
    if live:
        rudder, flap = np.asarray([row["normalized_command"] for row in live]).T
        basis = np.array([np.ones(count), rudder, flap, rudder ** 2, rudder * flap, flap ** 2]).T
        expected = np.sum(fitted[active] * basis, axis=1) if enabled else np.zeros(count)
        np.testing.assert_allclose([row["forecast_cost"] for row in live], expected, atol=1e-8, rtol=0)
        np.testing.assert_allclose([row["learned_cost"] for row in live], expected, atol=1e-8, rtol=0)
        np.testing.assert_allclose([row["cost"] - row["physical_cost"] for row in live], expected, atol=1e-8, rtol=0)
    if not enabled:
        # The existing trim replay expects its scoring coefficients under this name.
        # Preserve the verified provisional arrays above and substitute the logged packed
        # values only in the decoded in-memory copy used by the shared audit.
        for row in live:
            row["forecast_coefficients"] = row["applied_forecast_coefficients"]
    return dict(eligible_fit_cycles=count, ineligible_cycles=len(active) - count, objective_cost_enabled=enabled,
                eligible_zero_packed_cycles=count if not enabled else 0), fitted, active


def audit_cell(case, protocol, protocol_sha, manifest):
    route, enabled, condition = (case[k] for k in ("route", "learned_cost_enabled", "condition"))
    folder = Path(case["folder"])
    path = folder / f"{Path(route).stem}_{ARM}.json.gz"
    version = file_version(path)
    record = load_trace(path)
    arrivals, initial = audit_actual_arrivals(record, folder, protocol, protocol_sha, {**case, "origin": "final"})
    forcing = audit_mismatch(record, protocol["mismatch"], protocol["sensor_seed"])
    objective, coefficients, active = objective_audit(record, enabled)
    trim = trim_and_solver_metrics(record)
    diagnostics, trace, summary = (record[k] for k in ("diagnostics", "trace", "summary"))
    cap = min(protocol["baseline"][route]["route_time_cap_s"], protocol["maximum_seconds"] or math.inf)
    require(summary["route_time_cap_s"] == cap and summary["elapsed_s"] <= cap + protocol["dt_s"], "Wrong factorial time cap")
    if summary["terminal"] == "route_time_cap":
        require(summary["elapsed_s"] >= cap, "Route-cap termination occurred early")
    resumed = summary.get("resumed_from_seconds")
    if resumed is not None:
        require(0 < resumed <= summary["elapsed_s"] and resumed % protocol["dt_s"] == 0, "Invalid within-study resume position")
    if condition == "trim_off":
        require(trim["trim_applied"] == 0, "The trim-off cell applied physical heel trim")
    first_trim = None
    for index, diag in enumerate(diagnostics):
        require(diag.get("heel_trim_enabled") is (condition == "trim_on"), "Runtime trim switch differs from the protocol")
        if first_trim is None and diag.get("heel_trim_applied"):
            first_trim = (index, trace[index]["time_s"], diag["heel_trim"]["original_command_deg"], trace[index]["command_deg"])
    times = np.asarray([row["time_s"] for row in trace], dtype=float)
    states = np.asarray([row["state"] for row in trace], dtype=float)
    commands = np.asarray([row["command_deg"] for row in trace[:-1]], dtype=float).reshape(-1, 2)
    roll = np.degrees(states[:, 3])
    raw_hash = sha(path)
    require(file_version(path) == version, "An executed trace changed during verification")
    result = dict(trace_path=str(path), trace_sha256=raw_hash, protocol_sha256=protocol_sha, summary=summary,
                  ordered_arrivals=arrivals, waypoint_names=record["names"][1:], actual_roll=roll_metrics(times, roll),
                  local_trim_and_solver=trim, forcing_audit=forcing, objective_audit=objective, verified_protocol_input_counts=manifest,
                  origin=case["origin"])
    arrays = dict(initial=initial, times=times, states=states, commands=commands, roll=roll,
                  fitted=coefficients, eligible=active)
    return result, arrays, first_trim


def objective_prefix(on, off, left, right):
    matching_initial_conditions(left["initial"], right["initial"])
    control_difference = first_nonmatching_row(left["commands"], right["commands"], tolerance=1e-8)
    state_difference = first_nonmatching_row(left["states"], right["states"], tolerance=1e-9)
    common = min(len(left["commands"]), len(right["commands"]))
    checks = min(common, control_difference + 1) if control_difference is not None else common
    issues = []
    if not np.array_equal(left["times"][:checks + 1], right["times"][:checks + 1]):
        issues.append("Control clocks differ before the first objective-driven command difference.")
    if state_difference is not None and (control_difference is None or state_difference <= control_difference):
        issues.append("Executed states differ before a changed command took effect.")
    if not np.array_equal(left["eligible"][:checks], right["eligible"][:checks]):
        issues.append("Forecast eligibility differs before the first changed command.")
    if not np.allclose(left["fitted"][:checks], right["fitted"][:checks], atol=1e-8, rtol=0):
        issues.append("The provisional learned fits differ before the first changed command.")
    if control_difference is not None and not (left["eligible"][control_difference] and right["eligible"][control_difference]):
        issues.append("The first command difference occurs outside a shared active forecast cycle.")
    if control_difference is None and (on["summary"]["terminal"] != off["summary"]["terminal"]
                                       or on["ordered_arrivals"] != off["ordered_arrivals"]):
        issues.append("Terminal outcomes or waypoint arrivals differ without a changed shared command.")
    first = None
    if control_difference is not None:
        index = control_difference
        first = dict(index=index, time_s=float(left["times"][index]), cost_on_command_deg=left["commands"][index].tolist(),
                     cost_zero_command_deg=right["commands"][index].tolist())
    return dict(attribution_valid=not issues, attribution_issues=issues,
                verified_gate_and_fit_prefix_cycles=checks, unchanged_control_prefix_cycles=min(checks, control_difference)
                if control_difference is not None else checks, first_command_difference=first,
                first_state_difference_time_s=float(left["times"][state_difference]) if state_difference is not None else None)


def contrast(on, off, left, right):
    prefix = objective_prefix(on, off, left, right)
    summaries = on["summary"], off["summary"]
    both = all(summary["terminal"] == "completed" for summary in summaries)
    times = tuple(summary["elapsed_s"] for summary in summaries)
    common = min(times)
    measured = {name: roll_metrics(array["times"], array["roll"], until=common)
                for name, array in (("objective_on", left), ("objective_zero", right))}
    return dict(prefix=prefix, both_completed=both, time_s_by_objective=dict(zip(("objective_on", "objective_zero"), times)) if both else None,
                completion_time_difference_s=times[0] - times[1] if both else None,
                completion_time_difference_pct=100 * (times[0] / times[1] - 1) if both else None,
                common_clock_s=common, common_clock_roll=measured)


def route_effects(cases, arrays, first_trim):
    objectives, trims = {}, {}
    for trim in (1, 0):
        on, off = f"j1_t{trim}", f"j0_t{trim}"
        if on in cases and off in cases:
            objectives[f"trim_{'on' if trim else 'off'}"] = contrast(cases[on], cases[off], arrays[on], arrays[off])
    for cost in (1, 0):
        on, off = f"j{cost}_t1", f"j{cost}_t0"
        if on in cases and off in cases:
            result = paired_results({"trim_on": cases[on], "trim_off": cases[off]},
                                    {"trim_on": arrays[on], "trim_off": arrays[off]}, first_trim.get(on))
            trims[f"objective_{'on' if cost else 'zero'}"] = result["pretrim_prefix"]
    factorial = None
    if len(cases) == len(CELLS):
        four_valid = all(pair["prefix"]["attribution_valid"] for pair in objectives.values()) and all(
            pair["attribution_valid"] for pair in trims.values())
        terminal = {name: case["summary"]["terminal"] for name, case in cases.items()}
        times = {name: case["summary"]["elapsed_s"] for name, case in cases.items()}
        all_finished = all(result == "completed" for result in terminal.values())
        common = min(times.values())
        roll = {name: roll_metrics(array["times"], array["roll"], until=common) for name, array in arrays.items()}
        factorial = dict(prefix_attribution_valid=four_valid, all_four_completed=all_finished, common_clock_s=common,
                         time_s_by_cell=times if all_finished else None, roll_by_cell=roll,
                         interaction_time_s=interaction(times) if all_finished else None,
                         interaction_roll={key: interaction({name: row[key] for name, row in roll.items()}) for key in ROLL_KEYS})
    return dict(objective_contrasts=objectives, trim_prefixes=trims, factorial=factorial)


def audit_route(route, expected_digest, expected_targets, registry, protocols, archived):
    cases, arrays, first_trim, errors = {}, {}, {}, []
    for name in CELLS:
        case = registry[route, name]
        if "error" in case:
            errors.append(dict(cell=name, detail=case["error"], source="runner"))
        folder = Path(case["folder"])
        path = folder / f"{Path(route).stem}_{ARM}.json.gz"
        try:
            _, points = read_gpx(folder, route, expected_digest)
            require(len(points) - 1 == expected_targets, "Unexpected number of frozen GPX targets")
            if not path.is_file():
                require("summary" not in case, "Registry marked the case terminal without an executed trace")
                continue
            condition = case["condition"]
            result, trajectory, prefix = audit_cell(case, *protocols[name])
            if "summary" in case:
                require(case["summary"] == result["summary"], "Registry and executed terminal summary differ")
            if case["learned_cost_enabled"]:
                for key in ("trace_sha256", "protocol_sha256", "summary", "ordered_arrivals", "actual_roll", "forcing_audit"):
                    require(archived["cases"][condition][key] == result[key], f"Archived raw case disagrees with prior audit in {key}")
            cases[name], arrays[name], first_trim[name] = result, trajectory, prefix
        except (OSError, ValueError, AssertionError, KeyError) as error:
            errors.append(dict(cell=name, detail=str(error)))
    try:
        effects = route_effects(cases, arrays, first_trim)
    except (ValueError, AssertionError, KeyError) as error:
        errors.append(dict(cell="comparison", detail=str(error)))
        effects = dict(objective_contrasts={}, trim_prefixes={}, factorial=None)
    return dict(route=route, target_waypoints=expected_targets, cases=cases, errors=errors, **effects)


def interaction(values):
    if any(value is None for value in values.values()):
        return None
    return sum(sign * values[name] for name, sign in INTERACTION_SIGNS.items())


def roll_pool(roles, measures, duration):
    result = {}
    for name in roles:
        windows = [row[name] for row in measures]
        if not windows:
            continue
        duration_above = sum(window["time_above_10_deg_s"] for window in windows)
        result[name] = dict(peak_abs_roll_deg=max(window["peak_abs_roll_deg"] for window in windows),
                            rms_roll_deg=math.sqrt(sum(window["elapsed_s"] * window["rms_roll_deg"] ** 2 for window in windows) / duration),
                            time_above_10_deg_s=duration_above, percent_above_10_deg=100 * duration_above / duration,
                            exposure_above_10_deg_seconds=sum(window["exposure_above_10_deg_seconds"] for window in windows))
    return result


def summarize_contrast(rows, trim):
    pairs = [(row["route"], row["objective_contrasts"][trim]) for row in rows if trim in row["objective_contrasts"]]
    invalid = [route for route, pair in pairs if not pair["prefix"]["attribution_valid"]]
    valid = [pair for _, pair in pairs if pair["prefix"]["attribution_valid"]]
    completed = [item for item in valid if item["both_completed"]]
    time_changes = [item["completion_time_difference_s"] for item in completed]
    percentage = [item["completion_time_difference_pct"] for item in completed]
    time_pool = {name: sum(item["time_s_by_objective"][name] for item in completed)
                 for name in ("objective_on", "objective_zero")} if completed else {}
    duration = sum(item["common_clock_s"] for item in valid)
    roll_pairs = [item["common_clock_roll"] for item in valid if item["common_clock_s"] > 0]
    roll = roll_pool(("objective_on", "objective_zero"), roll_pairs, duration)
    return dict(terminal_pairs=len(pairs), verified_pairs=len(valid), attribution_issue_routes=invalid,
                jointly_completed_verified_pairs=len(completed), total_time_s=time_pool,
                travel_time_difference_s=sum(time_changes) if time_changes else None,
                pooled_time_difference_pct=100 * (time_pool["objective_on"] / time_pool["objective_zero"] - 1) if time_pool else None,
                median_route_time_difference_s=median(time_changes) if time_changes else None,
                median_route_time_difference_pct=median(percentage) if percentage else None, time_ranking=ranked(time_changes),
                common_clock_s=duration, common_clock_roll_pairs=len(roll_pairs), common_clock_roll=roll,
                roll_difference={key: roll["objective_on"][key] - roll["objective_zero"][key] for key in ROLL_KEYS} if roll else {})


def summarize(rows):
    targets = sum(row["target_waypoints"] for row in rows)
    cells = {}
    for name in CELLS:
        cases = [row["cases"][name] for row in rows if name in row["cases"]]
        outcome = Counter(case["summary"]["terminal"] for case in cases)
        cells[name] = dict(audited_terminal_cases=len(cases), complete_routes=outcome["completed"], planned_routes=len(rows),
                           planned_targets=targets, verified_arrivals=sum(case["summary"]["reached_waypoints"] for case in cases),
                           terminal_outcomes=dict(outcome), eligible_fit_cycles=sum(case["objective_audit"]["eligible_fit_cycles"] for case in cases),
                           eligible_zero_packed_cycles=sum(case["objective_audit"]["eligible_zero_packed_cycles"] for case in cases))
    four = [row for row in rows if row["factorial"] is not None]
    bad = [row["route"] for row in four if not row["factorial"]["prefix_attribution_valid"]]
    valid = [row["factorial"] for row in four if row["factorial"]["prefix_attribution_valid"]]
    completed = [item for item in valid if item["all_four_completed"]]
    time_pool = {name: sum(item["time_s_by_cell"][name] for item in completed) for name in CELLS} if completed else {}
    interactions = [item["interaction_time_s"] for item in completed]
    duration = sum(item["common_clock_s"] for item in valid)
    roll_quads = [item["roll_by_cell"] for item in valid if item["common_clock_s"] > 0]
    roll = roll_pool(CELLS, roll_quads, duration)
    roll_interactions = {key: [item["interaction_roll"][key] for item in valid if item["common_clock_s"] > 0] for key in ROLL_KEYS}
    return dict(cells=cells, objective_contrasts={trim: summarize_contrast(rows, trim) for trim in TRIM_CONDITIONS},
                factorial=dict(terminal_four_cell_routes=len(four), verified_four_cell_routes=len(valid), attribution_issue_routes=bad,
                               all_four_completed_verified_routes=len(completed), time_pool_s=time_pool,
                               pooled_time_interaction_s=interaction(time_pool) if time_pool else None,
                               median_route_time_interaction_s=median(interactions) if interactions else None,
                               time_interaction_ranking=ranked(interactions), four_cell_roll_routes=len(roll_quads),
                               common_clock_s=duration, pooled_roll=roll, pooled_roll_interaction={
                                   key: interaction({name: r[key] for name, r in roll.items()}) for key in ROLL_KEYS} if roll else {},
                               median_route_roll_interaction={key: median(values) for key, values in roll_interactions.items() if values}))


def roll_cells(values):
    return (scalar(values.get("peak_abs_roll_deg")), scalar(values.get("rms_roll_deg")),
            scalar(values.get("time_above_10_deg_s")), scalar(values.get("exposure_above_10_deg_seconds")))


def route_detail(row):
    cases = row["cases"]
    if not cases and not row["errors"]:
        return ""
    details = []
    for cell, case in cases.items():
        s = case["summary"]
        detail = f"{LABELS[cell]} ended {s['terminal'].replace('_', ' ')} after {s['elapsed_s'] / 3600:.3f} h."
        if s.get("error"):
            detail += " " + s["error"]
        details.append(detail)
    for trim, comparison in row["objective_contrasts"].items():
        prefix = comparison["prefix"]
        label = "Trim on" if trim == "trim_on" else "Trim off"
        message = f"{label}. {prefix['unchanged_control_prefix_cycles']:,} initial commands matched before any objective-driven control difference."
        if first := prefix["first_command_difference"]:
            message += f" The first differing command occurred at {first['time_s']:,.0f} s."
        if prefix["attribution_issues"]:
            message += " " + " ".join(prefix["attribution_issues"])
        details.append(message)
    for objective, prefix in row["trim_prefixes"].items():
        if prefix["attribution_issues"]:
            details.append(f"{objective.replace('_', ' ')} trim attribution. " + " ".join(prefix["attribution_issues"]))
    for error in row["errors"]:
        details.append(f"{error['cell']} audit error. {error['detail']}")
    text = "".join(f"<p>{html.escape(detail)}</p>" for detail in details)
    rows = []
    names = next(iter(cases.values()))["waypoint_names"] if cases else []
    for index in range(row["target_waypoints"]):
        values = [index + 1, names[index] if names else "—"]
        for cell in CELLS:
            known = cases.get(cell, {}).get("ordered_arrivals", [])
            event = known[index] if index < len(known) else None
            values.extend((scalar(event["time_s"], 3600, 3), scalar(event["distance_m"])) if event else ("—", "—"))
        rows.append(values)
    headers = ["Waypoint", "GPX name"]
    for cell in CELLS:
        headers.extend((f"{LABELS[cell]} arrival h", f"{LABELS[cell]} distance m"))
    waypoint_table = table(headers, rows)
    roll_rows = []
    for cell, case in cases.items():
        roll_rows.append((LABELS[cell], "Executed", scalar(case["actual_roll"]["elapsed_s"], 3600, 3),
                          *roll_cells(case["actual_roll"])))
    if row["factorial"]:
        factorial = row["factorial"]
        for cell, values in factorial["roll_by_cell"].items():
            roll_rows.append((LABELS[cell], "Four-cell clock", scalar(factorial["common_clock_s"], 3600, 3), *roll_cells(values)))
        roll_rows.append(("Observed interaction", "Four-cell clock", "—", *roll_cells(factorial["interaction_roll"])))
    roll = table(("Cell", "Window", "Hours", "Peak °", "RMS °", "Seconds above 10°", "Excess exposure °·s"), roll_rows)
    return f"<details><summary>{html.escape(Path(row['route']).stem)}</summary>{text}{roll}{waypoint_table}</details>"


def render(study, report):
    stats = report["aggregate"]
    coverage = table(("Cell", "Audited runs", "Completed routes", "Ordered arrivals", "Eligible provisional fits", "Packed zero vectors"),
                     [(LABELS[name], f"{case['audited_terminal_cases']}/{case['planned_routes']}",
                       f"{case['complete_routes']}/{case['planned_routes']}", f"{case['verified_arrivals']}/{case['planned_targets']}",
                       f"{case['eligible_fit_cycles']:,}", f"{case['eligible_zero_packed_cycles']:,}" if name.startswith("j0") else "—")
                      for name, case in stats["cells"].items()])
    pair_rows, pair_roll, excluded = [], [], []
    for key, pair in stats["objective_contrasts"].items():
        label = "Trim on" if key == "trim_on" else "Trim off"
        ranks, pool = pair["time_ranking"], pair["total_time_s"]
        pair_rows.append((label, f"{pair['verified_pairs']}/{pair['terminal_pairs']}", pair["jointly_completed_verified_pairs"],
                          scalar(pool.get("objective_on"), 3600, 3), scalar(pool.get("objective_zero"), 3600, 3),
                          scalar(pair["travel_time_difference_s"], 3600, 3, True), scalar(pair["pooled_time_difference_pct"], signed=True),
                          scalar(pair["median_route_time_difference_s"], 3600, 3, True), f"{ranks['lower']} / {ranks['tied']} / {ranks['higher']}"))
        pair_roll.append((label, pair["common_clock_roll_pairs"], scalar(pair["common_clock_s"], 3600, 3), *roll_cells(pair["roll_difference"])))
        if pair["attribution_issue_routes"]:
            excluded.append(f"{label} objective prefix — " + ", ".join(Path(route).stem for route in pair["attribution_issue_routes"]))
    paired_time = table(("Trim setting", "Verified / terminal pairs", "Joint completions", "JEPA cost on h", "JEPA cost zero h",
                         "Pooled change h", "Pooled change %", "Median route change h", "Cost on faster / tied / slower"), pair_rows)
    paired_heel = table(("Trim setting", "Verified roll pairs", "Shared hours per cell", "Peak change °", "RMS change °",
                         "Seconds above 10° change", "Excess exposure change °·s"), pair_roll)

    factorial = stats["factorial"]
    if factorial["attribution_issue_routes"]:
        excluded.append("Four-cell prefix — " + ", ".join(Path(route).stem for route in factorial["attribution_issue_routes"]))
    prefix_notes = "".join(f"<p><strong>Attribution issue.</strong> {html.escape(item)}.</p>" for item in excluded)
    four_rows = []
    for name in CELLS:
        four_rows.append((LABELS[name], scalar(factorial["time_pool_s"].get(name), 3600, 3), *roll_cells(factorial["pooled_roll"].get(name, {}))))
    four_rows.append(("Pooled interaction", scalar(factorial["pooled_time_interaction_s"], 3600, 3, True),
                      *roll_cells(factorial["pooled_roll_interaction"])))
    four_rows.append(("Median route interaction", scalar(factorial["median_route_time_interaction_s"], 3600, 3, True),
                      *roll_cells(factorial["median_route_roll_interaction"])))
    four_table = table(("Cell or interaction", "Travel time h", "Peak °", "RMS °", "Seconds above 10°", "Excess exposure °·s"), four_rows)

    overview = []
    for row in report["routes"]:
        cells = []
        for cell in CELLS:
            entry = row["cases"].get(cell)
            s = entry["summary"] if entry else None
            cells.append(f"{s['terminal'].replace('_', ' ')} · {s['reached_waypoints']}/{s['target_waypoints']}" if s else "Pending audit")
        prefix = row["factorial"].get("prefix_attribution_valid") if row["factorial"] else None
        pair_times = tuple(scalar(row["objective_contrasts"].get(t, {}).get("completion_time_difference_s"), 3600, 3, True)
                           for t in TRIM_CONDITIONS)
        overview.append((Path(row["route"]).stem, *cells, *pair_times, scalar(
                         row["factorial"].get("interaction_time_s") if row["factorial"] else None, 3600, 3, True),
                         "Audit issue" if row["errors"] else {True: "Verified", False: "Attribution issue", None: "Pending"}[prefix]))
    route_table = table(("Route", *LABELS.values(), "Objective time change h · trim on", "Objective time change h · trim off",
                         "Observed interaction time h", "Four-cell prefix"), overview)
    details = "".join(route_detail(row) for row in report["routes"])
    if report["audit_errors"]:
        detail = f" The audit found {len(report['audit_errors'])} execution or integrity issues."
    else:
        detail = ""
    state = "Complete independent audit" if report["complete"] else "Provisional audit"
    title = "SAIL-JEPA NMPC learned-objective and physical-trim ablation"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px/1.53 system-ui,sans-serif;max-width:1280px;margin:2.4rem auto;padding:0 1.2rem;color:#203849}}
table{{border-collapse:collapse;width:100%;font-size:.875rem}} th,td{{border-bottom:1px solid #d5e0e5;padding:.5rem;text-align:left}}
th{{background:#e8f3f5}} h1,h2{{line-height:1.2}} a{{color:#076f68}} .table{{overflow:auto}} details{{margin:1rem 0}}</style>
<h1>{title}</h1>
<p><strong>{state} of {report['audited_terminal_cases']}/{report['expected_cases']} registered runs.</strong>{detail} The four cells use the same Final NMPC, learned model, forecast eligibility and fitted-objective checks, 20-iteration solver, guidance, GPX and archived weather. The simulated plant receives 80% of forecast wind speed and a −15° wind-from shift. The fresh objective-zero cells retain the fitted forecast, with all six terms zeroed in the packed solver parameters.</p>
<h2>Route completion and waypoint coverage</h2>{coverage}
<p>Terminal traces are verified from the first executed position within 40 m of each next GPX waypoint. The objective-on runs reuse the previously sealed trim experiment and are re-audited directly from the raw traces.</p>
<h2>Learned objective effect within each trim setting</h2>{paired_time}{paired_heel}
<p>Signed differences are cost on minus cost zero. Negative travel-time differences are faster with the cost enabled. Each time row uses jointly completed routes in that trim setting with verified execution prefixes. The two rows can include different routes. The heel rows use the shared prefix in elapsed time of the two terminal traces on each verified route, including capped routes.</p>
{prefix_notes}
<h2>Four-cell comparison and interaction</h2>{four_table}
<p>{factorial['verified_four_cell_routes']}/{factorial['terminal_four_cell_routes']} terminal four-cell routes passed all four pairwise checks. The time table uses {factorial['all_four_completed_verified_routes']} verified routes completed in all four cells. Heel uses {factorial['four_cell_roll_routes']} verified routes over {scalar(factorial['common_clock_s'], 3600, 3)} hours per cell, with each shared window ending at that route’s earliest termination.</p>
<p>The interaction is the trim-on minus trim-off difference with the JEPA cost enabled, minus that same trim difference with cost zero. Positive values mean that enabling the cost makes the trim difference more positive. Suite peak uses the largest recorded absolute roll per cell. RMS and exceedance linearly interpolate signed roll between 5-second samples and weight by elapsed time.</p>
<h2>Per-route outcomes</h2>{route_table}
<p>Observed route-level metrics remain visible when an attribution check fails.</p>
<h2>Ordered waypoint timings and route details</h2>{details}
<p>{link(study, study / 'verification.json', 'Independent audit, route metrics and frozen hashes')} · {link(study, Path(report['provenance']['objective_on']['verification']['path']), 'Prior objective-on trim experiment')}</p>
</html>"""


def run(study, matrix):
    status, registry, routes, targets, new, old, offshore, prior, provenance = study_context(study, matrix)
    rows = []
    for route, digest in sorted(routes.items(), key=lambda item: Path(item[0]).stem.casefold()):
        archive = offshore if route == OFFSHORE_ROUTE else old
        protocols = {cell_name(enabled, condition): (archive if enabled else new)[condition]
                     for enabled in (True, False) for condition in TRIM_CONDITIONS}
        rows.append(audit_route(route, digest, targets[route], registry, protocols, prior[route]))
    errors = [{"route": row["route"], **error} for row in rows for error in row["errors"]]
    count = sum(len(row["cases"]) for row in rows)
    aggregate = summarize(rows)
    fully_audited = status["complete"] and count == status["expected"] and aggregate["factorial"]["terminal_four_cell_routes"] == len(routes) and not errors
    sources = (Path(__file__), Path("scripts/report_sail_jepa_trim_all_routes.py"), Path("scripts/report_sail_jepa_trim_ablation.py"),
               Path("scripts/report_sail_jepa_final.py"), Path("scripts/report_sail_jepa_mismatch.py"),
               Path("scripts/report_sail_jepa_star_variation.py"))
    return dict(complete=fully_audited, variant=VARIANT, expected_cases=status["expected"], audited_terminal_cases=count,
                registry_terminal_cases=status["finished"], audit_errors=errors, aggregate=aggregate, routes=rows,
                provenance=provenance, audit_sources_sha256={str(path): sha(path) for path in sources})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=ROOT)
    parser.add_argument("--matrix-dir", type=Path, default=MATRIX)
    parser.add_argument("--allow-partial", action="store_true", help="Write audited terminal cases during batch execution")
    args = parser.parse_args()
    try:
        report = run(args.study_dir, args.matrix_dir)
    except (OSError, ValueError, AssertionError, KeyError) as error:
        raise SystemExit(f"Factorial audit failed. {error}") from error
    write_atomic(args.study_dir / "verification.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_atomic(args.study_dir / "report_en.html", render(args.study_dir, report))
    status = {key: report[key] for key in ("complete", "audited_terminal_cases", "expected_cases", "audit_errors")}
    status["terminal_four_cell_routes"] = report["aggregate"]["factorial"]["terminal_four_cell_routes"]
    status["verified_four_cell_routes"] = report["aggregate"]["factorial"]["verified_four_cell_routes"]
    print(json.dumps(status, indent=2))
    if report["audit_errors"] or (not report["complete"] and not args.allow_partial):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
