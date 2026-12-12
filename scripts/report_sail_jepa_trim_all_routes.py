"""Independently audit the 17-route weather-minus operational trim ablation."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from scripts.benchmark_sail_jepa_trim_ablation import matrix_gate
from scripts.report_sail_jepa_mismatch import table
from scripts.report_sail_jepa_star_variation import link, read_gpx, require, sha, validate_protocol
from scripts.report_sail_jepa_trim_ablation import (
    ARM, LABELS, MATRIX, ROUTE as OFFSHORE_ROUTE, SHARED_MATRIX_FIELDS, TRIM_CONDITIONS, VARIANT,
    audit_case, pair_protocols, paired_results, same_file_entry,
)


ROOT = Path("runs/sail-jepa-trim-all-routes-20261211")
FRESH, REUSED = "fresh", "audited_pair_reuse"
EXPECTED_ROUTES = 17
METRIC_TOLERANCE = 1e-8
ROLL_KEYS = ("peak_abs_roll_deg", "rms_roll_deg", "time_above_10_deg_s", "exposure_above_10_deg_seconds")
KIND = "weather_minus_trim_ablation_all_routes"


def snapshot(path):
    raw = path.read_bytes()
    return json.loads(raw), dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())


def check_file(record, path):
    actual = dict(path=str(path), sha256=sha(path))
    require(same_file_entry(record, actual), f"Frozen file identity or content changed: {path}")
    return actual


def check_gate(recorded, current):
    require(recorded["audited_terminal_cases"] == current["audited_terminal_cases"] == 340,
            "The experiment requires all 340 verified Final matrix cases")
    for key in ("strict_audit", "matrix_status"):
        require(same_file_entry(recorded[key], current[key]), f"The frozen matrix gate changed in {key}")


def fresh_protocols(study, canonical, canonical_file, canonical_gate):
    protocols, neutral = {}, {}
    route_hashes = {route: digest for route, digest in canonical["routes"].items() if route != OFFSHORE_ROUTE}
    baseline = {route: canonical["baseline"][route] for route in route_hashes}
    for condition in TRIM_CONDITIONS:
        folder = study / "missions" / condition
        protocol, digest, manifest = validate_protocol(folder)
        protocols[condition] = (protocol, digest, manifest)
        for field in SHARED_MATRIX_FIELDS:
            require(protocol[field] == canonical[field], f"Fresh {condition} differs from Final in {field}")
        require(protocol["maximum_seconds"] is None and protocol["routes"] == route_hashes and protocol["baseline"] == baseline,
                f"Fresh {condition} routes or time caps differ from the frozen weather-minus suite")
        require(all(protocol["sources"].get(path) == digest for path, digest in canonical["sources"].items()),
                f"Fresh {condition} changed a promoted source")
        ablation = protocol["trim_ablation"]
        require(ablation["fresh_t0"] is True and ablation["smoke"] is False and ablation["enabled"] is (condition == "trim_on"),
                f"Unexpected fresh runtime trim assignment for {condition}")
        require(same_file_entry(ablation["matrix_protocol"], canonical_file), "A fresh arm refers to another Final protocol")
        check_gate(ablation["matrix_completion_gate"], canonical_gate)
        neutral[condition] = {**protocol, "trim_ablation": {k: v for k, v in ablation.items() if k != "enabled"}}
    require(neutral["trim_on"] == neutral["trim_off"], "Fresh arm protocols differ beyond the trim-enable flag")
    return protocols


def reused_offshore(configuration, matrix):
    reuse = configuration["offshore_reuse"]
    directory = Path(reuse["study"])
    require(reuse["route"] == OFFSHORE_ROUTE and set(reuse["arms"]) == set(TRIM_CONDITIONS),
            "The sealed reuse is not the audited offshore pair")
    audit, audit_file = snapshot(directory / "verification.json")
    status, status_file = snapshot(directory / "pair_status.json")
    require(same_file_entry(reuse["verification"], audit_file) and same_file_entry(reuse["pair_status"], status_file),
            "The preceding offshore results or registry changed")
    require(audit["complete"] is True and audit["route"] == OFFSHORE_ROUTE and audit["variant"] == VARIANT
            and audit["time_limited_pilot"] is False and audit["paired"]["pretrim_prefix"]["attribution_valid"] is True
            and status["complete"] is True and status["finished"] == status["expected"] == 2 and status["errors"] == 0,
            "The referenced offshore experiment is not a verified terminal pair")
    protocols, _ = pair_protocols(directory, matrix, OFFSHORE_ROUTE, pilot=False)
    for condition, source in reuse["arms"].items():
        folder = directory / "missions" / condition
        prior = audit["cases"][condition]
        trace = folder / f"{Path(OFFSHORE_ROUTE).stem}_{ARM}.json.gz"
        require(Path(source["folder"]).resolve() == folder.resolve()
                and same_file_entry(source["protocol"], {"path": folder / "protocol.json", "sha256": protocols[condition][1]})
                and same_file_entry(source["trace"], {"path": trace, "sha256": prior["trace_sha256"]})
                and Path(prior["trace_path"]).resolve() == trace.resolve(), f"The archived {condition} trace identity changed")
        require(status["cases"][condition]["summary"] == prior["summary"], "Archived runner and audit terminal summaries disagree")
    return audit, protocols


def study_context(study, matrix):
    configuration, configuration_file = snapshot(study / "configuration.json")
    registry, registry_file = snapshot(study / "pair_status.json")
    canonical_path = matrix / "missions" / VARIANT / "protocol.json"
    canonical, canonical_file = snapshot(canonical_path)
    canonical_gate = matrix_gate(matrix)
    controller = json.loads((matrix / "configuration.json").read_bytes())["controller"]
    mode = canonical["mismatch"]
    require(canonical["variant"] == VARIANT and mode["wind_intensity_multiplier"] == 0.8 and mode["wind_direction_offset_deg"] == -15
            and canonical["arms"] == [ARM] and canonical["maximum_seconds"] is None,
            "The canonical suite must use the full Final weather-minus policy")
    route_hashes = canonical["routes"]
    require(len(route_hashes) == EXPECTED_ROUTES and OFFSHORE_ROUTE in route_hashes and configuration["routes"] == route_hashes,
            "This experiment does not cover the exact 17-route set")
    require(configuration["variant"] == VARIANT and configuration["controller"] == controller and
            configuration["conditions"] == {"trim_on": True, "trim_off": False} and configuration["kind"] == KIND,
            "The declared suite policy differs from Final")
    require(same_file_entry(configuration["matrix_protocol"], canonical_file), "The suite points to a different Final protocol")
    check_gate(configuration["matrix_completion_gate"], canonical_gate)
    runner = check_file(configuration["runner"], Path(configuration["runner"]["path"]))
    fresh = fresh_protocols(study, canonical, canonical_file, canonical_gate)
    require(all(v[0]["sources"].get(runner["path"]) == runner["sha256"] for v in fresh.values()),
            "A fresh arm does not pin the suite runner")
    archived, reuse_protocols = reused_offshore(configuration, matrix)

    entries = registry["cases"]
    by_case = {(row["route"], row["condition"]): row for row in entries}
    expected = {(route, condition) for route in route_hashes for condition in TRIM_CONDITIONS}
    require(len(entries) == len(by_case) == registry["expected"] == len(expected) and set(by_case) == expected,
            "The runner registry does not contain every unique route/trim condition")
    require(sum("summary" in row for row in entries) == registry["finished"] and
            sum("error" in row for row in entries) == registry["errors"], "Runner registry counters differ from case records")
    require(registry["complete"] is (registry["finished"] == registry["expected"] and registry["errors"] == 0),
            "Runner registry completion flag differs from its counters")
    for key, row in by_case.items():
        route, condition = key
        source = configuration["offshore_reuse"]["arms"][condition]["folder"] if route == OFFSHORE_ROUTE else study / "missions" / condition
        expected_origin = REUSED if route == OFFSHORE_ROUTE else FRESH
        require((row["variant"], row["arm"], row["origin"]) == (VARIANT, ARM, expected_origin)
                and Path(row["folder"]).resolve() == Path(source).resolve(), f"Invalid runner case identity for {route}, {condition}")

    targets = {route: len(read_gpx(canonical_path.parent, route, digest)[1]) - 1 for route, digest in route_hashes.items()}
    provenance = dict(configuration=configuration_file, registry=registry_file, final_matrix_protocol=canonical_file, runner=runner,
                      matrix_completion_gate=canonical_gate, offshore_reuse=configuration["offshore_reuse"],
                      fresh_protocols={c: {"path": str(study / "missions" / c / "protocol.json"), "sha256": v[1],
                                           "validated_inputs": v[2]} for c, v in fresh.items()})
    return registry, by_case, route_hashes, targets, fresh, archived, reuse_protocols, provenance


def file_version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def audit_route(route, expected_digest, target_count, by_case, protocols, previous_offshore):
    row = dict(route=route, source=REUSED if previous_offshore else FRESH, target_waypoints=target_count, cases={}, errors=[])
    arrays = {}
    first_trim = None
    for condition in TRIM_CONDITIONS:
        entry = by_case[route, condition]
        folder = Path(entry["folder"])
        protocol, protocol_sha, manifest = protocols[condition]
        path = folder / f"{Path(route).stem}_{ARM}.json.gz"
        try:
            _, points = read_gpx(folder, route, expected_digest)
            require(len(points) - 1 == target_count, "Paired GPX target counts differ")
            if not path.is_file():
                require("summary" not in entry, "Runner marked the case terminal but the executed trace is absent")
                continue
            version = file_version(path)
            case, case_arrays, first = audit_case(folder, protocol, protocol_sha, condition, route)
            require(file_version(path) == version, "The terminal trace changed during verification")
            if "summary" in entry:
                require(entry["summary"] == case["summary"], "Registry and executed terminal summary differ")
            if previous_offshore:
                prior = previous_offshore["cases"][condition]
                for key in ("trace_sha256", "protocol_sha256", "summary", "ordered_arrivals", "actual_roll"):
                    require(case[key] == prior[key], f"Independent offshore re-audit differs in {key}")
            case["verified_protocol_input_counts"] = manifest
            row["cases"][condition], arrays[condition] = case, case_arrays
            if first is not None:
                first_trim = first
        except (OSError, ValueError, AssertionError, KeyError) as error:
            row["errors"].append(dict(condition=condition, detail=str(error)))
        finally:
            if "error" in entry:
                row["errors"].append(dict(condition=condition, detail=entry["error"], source="runner"))
    row["paired"] = None
    if len(row["cases"]) == len(TRIM_CONDITIONS):
        try:
            paired = paired_results(row["cases"], arrays, first_trim)
            if previous_offshore:
                require(paired == previous_offshore["paired"], "Independent offshore paired metrics differ from the earlier audit")
            row["paired"] = paired
        except (ValueError, AssertionError, KeyError) as error:
            row["errors"].append(dict(condition="pair", detail=str(error)))
    return row


def ranked(values):
    return dict(lower=sum(v < -METRIC_TOLERANCE for v in values),
                tied=sum(abs(v) <= METRIC_TOLERANCE for v in values), higher=sum(v > METRIC_TOLERANCE for v in values))


def paired_aggregate(pairs):
    jointly_completed = [row for row in pairs if row["paired"]["both_completed"]]
    times = {condition: sum(row["cases"][condition]["summary"]["elapsed_s"] for row in jointly_completed)
             for condition in TRIM_CONDITIONS}
    changes = [row["paired"]["completion_time_trim_on_minus_off_s"] for row in jointly_completed]
    relative = [row["paired"]["completion_time_trim_on_relative_pct"] for row in jointly_completed]
    ranks = ranked(changes)
    completion = Counter("both" if row["paired"]["both_completed"] else "trim_on_only"
                         if row["cases"]["trim_on"]["summary"]["terminal"] == "completed" else "trim_off_only"
                         if row["cases"]["trim_off"]["summary"]["terminal"] == "completed" else "neither" for row in pairs)
    time = dict(jointly_completed_pairs=len(jointly_completed), total_s=times,
                total_trim_on_minus_off_s=sum(changes) if changes else None,
                total_trim_on_relative_pct=100 * (times["trim_on"] / times["trim_off"] - 1) if times["trim_off"] else None,
                median_route_trim_on_minus_off_s=median(changes) if changes else None,
                median_route_trim_on_relative_pct=median(relative) if relative else None,
                trim_on_wins=ranks["lower"], ties=ranks["tied"], trim_on_losses=ranks["higher"])

    roll_pairs = [row for row in pairs if row["paired"]["common_clock_s"] > 0]
    duration = sum(row["paired"]["common_clock_s"] for row in roll_pairs)
    roll_measures = {}
    for condition in TRIM_CONDITIONS:
        shared = [(row["route"], row["cases"][condition]["actual_roll_common_clock"]) for row in roll_pairs]
        if not shared:
            continue
        peak_route, peak = max(shared, key=lambda item: item[1]["peak_abs_roll_deg"])
        above = sum(roll["time_above_10_deg_s"] for _, roll in shared)
        roll_measures[condition] = dict(peak_abs_roll_deg=peak["peak_abs_roll_deg"], peak_route=peak_route,
                                        rms_roll_deg=math.sqrt(sum(roll["elapsed_s"] * roll["rms_roll_deg"] ** 2
                                                                    for _, roll in shared) / duration),
                                        time_above_10_deg_s=above, percent_above_10_deg=100 * above / duration,
                                        exposure_above_10_deg_seconds=sum(roll["exposure_above_10_deg_seconds"] for _, roll in shared))
    route_roll = {}
    for key in ROLL_KEYS:
        delta = [row["paired"]["common_clock_roll_trim_on_minus_off"][key] for row in roll_pairs]
        route_roll[key] = dict(**ranked(delta), median_trim_on_minus_off=median(delta) if delta else None)
    roll = dict(route_pairs=len(roll_pairs), common_clock_seconds_per_condition=duration, conditions=roll_measures,
                route_delta_rankings=route_roll,
                pooled_trim_on_minus_off={key: roll_measures["trim_on"][key] - roll_measures["trim_off"][key]
                                          for key in (*ROLL_KEYS, "percent_above_10_deg")} if roll_measures else {})
    return dict(both_arm_outcomes=dict(completion), completion_time=time, common_clock_roll=roll)


def aggregate(rows):
    by_condition = {}
    target_count = sum(row["target_waypoints"] for row in rows)
    for condition in TRIM_CONDITIONS:
        seen = [row["cases"][condition]["summary"] for row in rows if condition in row["cases"]]
        outcomes = Counter(summary["terminal"] for summary in seen)
        by_condition[condition] = dict(planned_routes=len(rows), audited_terminal_routes=len(seen),
                                       completed_routes=outcomes["completed"], terminal_outcomes=dict(outcomes),
                                       ordered_arrivals=sum(summary["reached_waypoints"] for summary in seen),
                                       planned_waypoint_targets=target_count)

    pairs = [row for row in rows if row["paired"] is not None]
    valid_pairs = [row for row in pairs if row["paired"]["pretrim_prefix"]["attribution_valid"]]
    invalid_routes = [row["route"] for row in pairs if not row["paired"]["pretrim_prefix"]["attribution_valid"]]
    all_pairs = paired_aggregate(pairs)
    return dict(conditions=by_condition, audited_route_pairs=len(pairs), pairing_attribution_verified_count=len(valid_pairs),
                pairing_attribution_issue_routes=invalid_routes, **all_pairs,
                attribution_verified_pairs=paired_aggregate(valid_pairs) if invalid_routes else all_pairs)


def scalar(value, scale=1, digits=2, signed=False):
    if value is None:
        return "—"
    sign = "+" if signed else ""
    return f"{value / scale:{sign},.{digits}f}"


def outcome(case):
    if not case:
        return "Pending audit"
    details = case["summary"]
    return details["terminal"].replace("_", " ")


def detail_table(row):
    cases = row["cases"]
    if not cases and not row["errors"]:
        return ""
    roll_rows = []
    for condition, run in cases.items():
        local = run["local_trim_and_solver"]
        for key, period in (("actual_roll", "Full execution"), ("actual_roll_common_clock", "Shared clock")):
            data = run.get(key)
            if not data or (key == "actual_roll_common_clock" and all(data["elapsed_s"] == case["actual_roll"]["elapsed_s"] for case in cases.values())):
                continue
            roll_rows.append((LABELS[condition], period, scalar(data["elapsed_s"], 3600, 3), scalar(data["peak_abs_roll_deg"]),
                              scalar(data["rms_roll_deg"]), scalar(data["time_above_10_deg_s"]),
                              scalar(data["exposure_above_10_deg_seconds"]), local["trim_applied"] if key == "actual_roll" else "—"))
    roll_table = table(("Condition", "Window", "Hours", "Peak °", "RMS °", "Seconds above 10°", "Excess exposure °·s", "Applied trims"), roll_rows)

    arrivals = []
    for index in range(row["target_waypoints"]):
        names = next(iter(cases.values()))["waypoint_names"] if cases else []
        cells = [index + 1, names[index] if names else "—"]
        for condition in TRIM_CONDITIONS:
            recorded = cases.get(condition, {}).get("ordered_arrivals", [])
            event = recorded[index] if len(recorded) > index else None
            cells.extend((scalar(event["time_s"], 3600, 3), scalar(event["distance_m"])) if event else ("—", "—"))
        arrivals.append(cells)
    events = table(("Waypoint", "GPX name", "Trim on arrival h", "Trim on distance m", "Trim off arrival h", "Trim off distance m"), arrivals)

    attribution = []
    if row["paired"]:
        prefix = row["paired"]["pretrim_prefix"]
        if prefix["attribution_valid"]:
            first = prefix["first_applied_trim"]
            if first:
                attribution.append(f"The first applied trim follows {prefix['identical_pretrim_command_count']:,} matching commands. "
                                   f"At {first['time_s']:,.0f} s, flap changed from {first['trim_off_deg'][1]:.3f}° to {first['trim_on_deg'][1]:.3f}°.")
            else:
                attribution.append("Both executed traces matched through termination. Physical trim made no command changes.")
        else:
            attribution.extend(prefix["attribution_issues"])
    for issue in row["errors"]:
        attribution.append(f"{issue['condition']} audit error. {issue['detail']}")
    for condition, run in cases.items():
        if message := run["summary"].get("error"):
            attribution.append(f"{LABELS[condition]} terminal detail. {message}")
    paragraphs = "".join(f"<p>{html.escape(item)}</p>" for item in attribution)
    return f"<details><summary>{html.escape(Path(row['route']).stem)}</summary>{paragraphs}{roll_table}{events}</details>"


def completion_time_table(time):
    return table(("Joint completions", "Trim on h", "Trim off h", "Total change h", "Total change %", "Median route change h",
                  "Median route change %", "Trim on faster / tied / slower"),
                 [(time["jointly_completed_pairs"], scalar(time["total_s"]["trim_on"], 3600, 3) if time["jointly_completed_pairs"] else "—",
                   scalar(time["total_s"]["trim_off"], 3600, 3) if time["jointly_completed_pairs"] else "—",
                   scalar(time["total_trim_on_minus_off_s"], 3600, 3, True), scalar(time["total_trim_on_relative_pct"], signed=True),
                   scalar(time["median_route_trim_on_minus_off_s"], 3600, 3, True), scalar(time["median_route_trim_on_relative_pct"], signed=True),
                   f"{time['trim_on_wins']} / {time['ties']} / {time['trim_on_losses']}")])


def shared_roll_table(roll):
    measure_table_rows = []
    if roll["route_pairs"]:
        for key, label in (("peak_abs_roll_deg", "Peak absolute heel °"), ("rms_roll_deg", "Time-weighted RMS °"),
                           ("time_above_10_deg_s", "Time above 10° s"), ("percent_above_10_deg", "Time above 10° %"),
                           ("exposure_above_10_deg_seconds", "Excess heel exposure °·s")):
            left, right = (roll["conditions"][condition][key] for condition in TRIM_CONDITIONS)
            if key == "peak_abs_roll_deg":
                first, second = (Path(roll["conditions"][condition]["peak_route"]).stem for condition in TRIM_CONDITIONS)
                first, second = f"{scalar(left)} ({first})", f"{scalar(right)} ({second})"
            else:
                first, second = scalar(left, digits=3), scalar(right, digits=3)
            ranks = roll["route_delta_rankings"].get(key)
            measure_table_rows.append((label, first, second, scalar(roll["pooled_trim_on_minus_off"][key], digits=3, signed=True),
                                       scalar(ranks["median_trim_on_minus_off"], digits=3, signed=True) if ranks else "—",
                                       f"{ranks['lower']} / {ranks['tied']} / {ranks['higher']}" if ranks else "—"))
    return table(("Metric", "Trim on", "Trim off", "Pooled change", "Median route change", "Trim on lower / tied / higher"), measure_table_rows)


def render_html(study, audit):
    statistics = audit["aggregate"]
    verified = statistics["attribution_verified_pairs"]
    outcome_rows = []
    for condition, values in statistics["conditions"].items():
        terminal_notes = ", ".join(f"{count} {key.replace('_', ' ')}" for key, count in sorted(values["terminal_outcomes"].items()))
        outcome_rows.append((LABELS[condition], f"{values['audited_terminal_routes']}/{values['planned_routes']}",
                             f"{values['completed_routes']}/{values['planned_routes']}",
                             f"{values['ordered_arrivals']}/{values['planned_waypoint_targets']}", terminal_notes or "—"))
    outcome_table = table(("Condition", "Audited terminal routes", "Completed routes", "Ordered arrivals", "Verified terminal outcomes"), outcome_rows)
    time_table = completion_time_table(verified["completion_time"])
    roll = verified["common_clock_roll"]
    roll_table = shared_roll_table(roll)

    route_rows = []
    for row in audit["routes"]:
        cases, paired = row["cases"], row["paired"] or {}
        values = [Path(row["route"]).stem, "Previous audited pair" if row["source"] == REUSED else "Fresh pair"]
        for condition in TRIM_CONDITIONS:
            case = cases.get(condition)
            values.extend((outcome(case), f"{len(case['ordered_arrivals'])}/{row['target_waypoints']}" if case else "—",
                           scalar(case["summary"]["elapsed_s"], 3600, 3) if case else "—"))
        delta = paired.get("common_clock_roll_trim_on_minus_off", {})
        attribution = paired.get("pretrim_prefix", {}).get("attribution_valid")
        values.extend((scalar(paired.get("completion_time_trim_on_minus_off_s"), 3600, 3, True),
                       scalar(delta.get("peak_abs_roll_deg"), signed=True), scalar(delta.get("rms_roll_deg"), signed=True),
                       scalar(delta.get("time_above_10_deg_s"), signed=True), scalar(delta.get("exposure_above_10_deg_seconds"), signed=True),
                       "Audit issue" if row["errors"] else {True: "Verified", False: "Attribution issue", None: "Pending"}[attribution]))
        route_rows.append(values)
    routes = table(("Route", "Provenance", "Trim on outcome", "On arrivals", "On hours", "Trim off outcome", "Off arrivals",
                    "Off hours", "Time change h", "Peak change °", "RMS change °", "Time above 10° change s",
                    "Exposure change °·s", "Pair check"), route_rows)
    coverage = statistics["both_arm_outcomes"]
    headline = "Complete independent audit" if audit["complete"] else "Provisional audit"
    headline += f" of {audit['audited_terminal_cases']}/{audit['expected_cases']} terminal cases."
    if audit["audit_errors"]:
        headline += f" The audit found {len(audit['audit_errors'])} execution or integrity issues."
    html_rows = "".join(detail_table(row) for row in audit["routes"])
    pair_count = f"{statistics['pairing_attribution_verified_count']}/{statistics['audited_route_pairs']} terminal pairs passed the execution-prefix check through the first physical trim."
    observed_tables = ""
    if invalid := statistics["pairing_attribution_issue_routes"]:
        names = ", ".join(html.escape(Path(route).stem) for route in invalid)
        attribution_issue = (f"<p><strong>Attribution issue on {names}.</strong> The raw run outcomes and per-route differences remain available. "
                             "The primary time and heel comparisons use only prefix-verified pairs.</p>")
        observed_roll = statistics["common_clock_roll"]
        observed_tables = f"""<h2>Observed comparisons across all audited terminal pairs</h2>
<p>These descriptive results include the pairs with an attribution issue.</p>
<h3>Travel time on jointly completed routes</h3>{completion_time_table(statistics['completion_time'])}
<h3>Heel across {observed_roll['route_pairs']} shared clock windows</h3>{shared_roll_table(observed_roll)}
<p>These shared windows account for {scalar(observed_roll['common_clock_seconds_per_condition'], 3600, 3)} hours per condition.</p>"""
    else:
        attribution_issue = ""
    title = "SAIL-JEPA NMPC physical heel trim across 17 routes"
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px/1.53 system-ui,sans-serif;max-width:1280px;margin:2.4rem auto;padding:0 1.2rem;color:#203849}}
table{{border-collapse:collapse;width:100%;font-size:.875rem}} th,td{{border-bottom:1px solid #d5e0e5;padding:.5rem;text-align:left}}
th{{background:#e8f3f5}} h1,h2{{line-height:1.2}} a{{color:#076f68}} .table{{overflow:auto}} details{{margin:1rem 0}}</style>
<h1>{title}</h1>
<p><strong>{html.escape(headline)}</strong> Sixteen new route pairs and the independently re-audited offshore pair use the same Final NMPC, guidance, frozen GPX and weather archive. The simulated plant receives 80% of forecast wind speed and a −15° wind-from shift. The paired protocols vary the physical trim switch.</p>
<h2>Route completion and waypoint coverage</h2>{outcome_table}
<p>Among {statistics['audited_route_pairs']} audited terminal pairs, both versions completed {coverage.get('both', 0)}, trim on alone completed {coverage.get('trim_on_only', 0)}, trim off alone completed {coverage.get('trim_off_only', 0)}, and neither completed {coverage.get('neither', 0)}. Actual waypoint arrivals are independently re-derived in sequence within 40 m.</p>
<p>{pair_count}</p>{attribution_issue}
<h2>Travel time on jointly completed routes</h2>{time_table}
<p>Each signed change is trim on minus trim off. A negative time is faster with trim. Route times in this table cover only the jointly completed routes. The route outcome table includes failures and partial arrivals.</p>
<h2>Realized simulated heel on the shared clock</h2>{roll_table}
<p>{roll['route_pairs']} terminal route pairs contribute {scalar(roll['common_clock_seconds_per_condition'], 3600, 3)} hours per condition. For each route, the shared window ends when the first version terminates. The pooled peak is the maximum sampled absolute heel and the pooled RMS weights each window by elapsed time. The audit linearly interpolates signed roll between 5-second samples for RMS and exceedance. Negative changes indicate lower heel or exposure with trim. For the percentage row, the change is in percentage points.</p>
{observed_tables}
<h2>Per-route comparison</h2>{routes}
<h2>Waypoint timings and route details</h2>{html_rows}
<p>{link(study, study / 'verification.json', 'Independent audit, full route metrics and source hashes')} · {link(study, Path(audit['provenance']['offshore_reuse']['verification']['path']), 'Prior offshore pair audit')}</p>
</html>"""
    return content


def write_atomic(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(content)
        temporary = handle.name
    os.replace(temporary, path)


def run(study, matrix):
    registry, entries, route_hashes, targets, fresh, archived, reuse_protocols, provenance = study_context(study, matrix)
    rows = []
    for route, digest in sorted(route_hashes.items(), key=lambda item: Path(item[0]).stem.casefold()):
        old = route == OFFSHORE_ROUTE
        rows.append(audit_route(route, digest, targets[route], entries, reuse_protocols if old else fresh, archived if old else None))
    errors = [{"route": row["route"], **error} for row in rows for error in row["errors"]]
    aggregate_result = aggregate(rows)
    audited = sum(len(row["cases"]) for row in rows)
    complete = registry["complete"] and audited == registry["expected"] and aggregate_result["audited_route_pairs"] == len(route_hashes) and not errors
    sources = (Path(__file__), Path("scripts/report_sail_jepa_trim_ablation.py"), Path("scripts/report_sail_jepa_final.py"),
               Path("scripts/report_sail_jepa_mismatch.py"), Path("scripts/report_sail_jepa_star_variation.py"))
    return dict(complete=complete, variant=VARIANT, expected_cases=registry["expected"], audited_terminal_cases=audited,
                registry_terminal_cases=registry["finished"], audit_errors=errors, aggregate=aggregate_result, routes=rows,
                provenance=provenance, audit_sources_sha256={str(path): sha(path) for path in sources})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=ROOT)
    parser.add_argument("--matrix-dir", type=Path, default=MATRIX)
    parser.add_argument("--allow-partial", action="store_true", help="Write audited terminal cases during batch execution")
    args = parser.parse_args()
    try:
        audit = run(args.study_dir, args.matrix_dir)
    except (OSError, ValueError, AssertionError, KeyError) as error:
        raise SystemExit(f"Physical trim suite audit failed. {error}") from error
    write_atomic(args.study_dir / "verification.json", json.dumps(audit, indent=2, allow_nan=False) + "\n")
    write_atomic(args.study_dir / "report_en.html", render_html(args.study_dir, audit))
    status = {key: audit[key] for key in ("complete", "audited_terminal_cases", "expected_cases", "audit_errors")}
    for key in ("audited_route_pairs", "pairing_attribution_verified_count", "pairing_attribution_issue_routes"):
        status[key] = audit["aggregate"][key]
    print(json.dumps(status, indent=2))
    if audit["audit_errors"] or (not audit["complete"] and not args.allow_partial):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
