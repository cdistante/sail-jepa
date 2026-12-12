"""Audit SAIL-JEPA-assisted NMPC missions and compare verified route replays."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import html
import json
import os
from pathlib import Path

import numpy as np

from scripts.benchmark_greybox_routes import write_json
from scripts.report_sail_jepa_star_variation import (
    CONDITIONS,
    REFERENCE,
    REFERENCE_ARM,
    ROOT as MULTIDAY_ROOT,
    SAIL_ARM,
    audit_case,
    cells_html,
    link,
    matching_initial_conditions,
    read_gpx,
    read_json,
    require,
    sha,
    validate_protocol,
)

ROOT = Path("runs/sail-jepa-nmpc-20261209")
LABELS = {
    "assisted": "SAIL-JEPA-assisted NMPC",
    "calibrated": "Calibrated NMPC",
    "standalone": "Standalone multiday SAIL-JEPA",
}
COLORS = {"assisted": "#147d73", "calibrated": "#60758a", "standalone": "#b7692d"}


def verified_references():
    path = MULTIDAY_ROOT / "verification.json"
    manifest_path = MULTIDAY_ROOT / "final_deliverables.json"
    manifest = read_json(manifest_path)
    require(manifest["complete"], "Previous all-route study is incomplete")
    require(sha(path) == manifest["artifact_sha256"][str(path)], "Previous independent audit changed")
    audit = read_json(path)
    require(audit["aggregate"]["complete"], "Previous all-route verification has pending cases")
    references = {row["route"]: row for row in audit["routes"]}
    return references, {str(path): sha(path), str(manifest_path): sha(manifest_path)}


def compare_conditions(protocol, reference, label, subset=False):
    for key in CONDITIONS:
        require(protocol[key] == reference[key], f"{label} differs in {key}")
    expected_routes = {route: reference["routes"][route] for route in protocol["routes"]} if subset else reference["routes"]
    require(protocol["routes"] == expected_routes, f"{label} uses different route snapshots")


def new_arm(protocol, override):
    options = protocol["arms"]
    if override is not None:
        require(override in options, f"Arm {override} does not belong to this protocol")
        return override
    require(len(options) == 1, "Choose an arm with --arm for a multi-arm protocol")
    return options[0]


def archived_case(snapshot, source, arm, protocol, protocol_sha, route):
    path = Path(snapshot["trace_path"])
    result = audit_case(path, source, protocol, protocol_sha, route, arm)
    require(result.summary["trace_sha256"] == snapshot["trace_sha256"], f"Previous {arm} trace changed")
    return result


def audit_control_diagnostics(path, config):
    """Audit objective counters from the executed decisions, excluding the terminal row."""
    with gzip.open(path, "rt") as stream:
        record = json.load(stream)
    diagnostics = record["diagnostics"]
    summary = record["summary"]
    source_counts = Counter(row.get("source", "unspecified") for row in diagnostics)
    reasons = Counter(row["fallback_reason"] for row in diagnostics if row.get("fallback_reason"))
    solver_fallbacks = sum(bool(row.get("fallback_reason")) or row.get("fallback", False) for row in diagnostics)
    forecast_reasons = Counter(row["forecast_reason"] for row in diagnostics if row.get("forecast_reason"))
    active_indices = [i for i, row in enumerate(diagnostics) if row.get("forecast_active")]
    active = [diagnostics[i] for i in active_indices]
    require(len(active) == source_counts["sail_jepa_nmpc"], "Forecast activity and executing source disagree")
    require(summary["forecast_active_decisions"] == len(active), "Forecast activity count differs from trace")
    require(summary["fallback_count"] == solver_fallbacks, "Solver fallback count differs from trace")
    require(sum(forecast_reasons.values()) == summary["forecast_fallback_count"] == len(diagnostics) - len(active),
            "Forecast fallback count differs from trace")
    require(all(bool(row.get("forecast_reason")) != row["forecast_active"] for row in diagnostics),
            "A decision has both an active forecast and a fallback reason, or neither")
    coefficients = [row["forecast_coefficients"] for row in active]
    require(all(np.asarray(values).shape == (6,) and np.isfinite(values).all() for values in coefficients),
            "An active forecast has invalid polynomial coefficients")
    costs = np.array([row["forecast_cost"] for row in active], dtype=float)
    fits = np.array([row["surrogate_fit_rmse"] for row in active], dtype=float)
    require(np.isfinite(costs).all() and np.isfinite(fits).all() and (fits >= 0.0).all(),
            "An active forecast has invalid cost or surrogate fit error")
    require(np.max(abs(costs), initial=0.0) <= config["cost_limit"] + 1e-9, "Forecast cost exceeds configured bound")
    require(np.max(fits, initial=0.0) <= config["local_fit_limit"] + 1e-9, "Forecast entered objective above fit limit")
    if active:
        weights = np.array(coefficients)
        require((weights[:, 0] == 0).all() and (abs(weights).sum(axis=1) <= config["cost_limit"] + 1e-9).all(),
                "Forecast coefficients exceed the configured bound")
        trace = record["trace"]
        previous = np.array([(trace[i - 1]["command_deg"][0] if i else 0.0, np.degrees(trace[i]["state"][13]))
                             for i in active_indices])
        commands = np.array([trace[i]["command_deg"] for i in active_indices])
        lo = np.maximum(-15.0, previous - np.array([7.5, 5.0]))
        hi = np.minimum(15.0, previous + np.array([7.5, 5.0]))
        half_width = (hi - lo) / 2
        x, y = ((commands - (hi + lo) / 2) / np.where(half_width > 1e-10, half_width, 1.0)).T
        basis = np.column_stack((np.ones_like(x), x, y, x * x, x * y, y * y))
        np.testing.assert_allclose(np.column_stack((x, y)), [row["normalized_command"] for row in active], rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.sum(basis * weights, axis=1), costs, rtol=0, atol=1e-9)
        np.testing.assert_allclose(costs, [row["learned_cost"] for row in active], rtol=0, atol=1e-9)
        np.testing.assert_allclose([row["cost"] for row in active],
                                   [row["physical_cost"] + row["learned_cost"] for row in active], rtol=1e-10, atol=1e-9)
    times = np.array([row["controller_cycle_seconds"] for row in diagnostics])
    require(np.isfinite(times).all() and (times >= 0.0).all(), "Invalid controller timing")
    elapsed_p95 = float(np.percentile(times, 95) * 1000) if len(times) else None
    logged_p95 = summary.get("cycle_p95_ms")
    if elapsed_p95 is not None and logged_p95 is not None:
        require(abs(elapsed_p95 - logged_p95) < 1e-7, "Reported p95 cycle time differs from trace")
    missed = int(np.sum(times > 5.0))
    require(summary["cycle_deadline_misses"] == missed, "Reported deadline misses differ from trace")
    return dict(decision_sources=dict(source_counts), fallback_reasons=dict(reasons), solver_fallbacks=solver_fallbacks,
                forecast_reasons=dict(forecast_reasons), forecast_active_decisions=len(active),
                forecast_active_fraction=len(active) / len(diagnostics) if diagnostics else 0.0,
                forecast_abs_cost_p95=float(np.percentile(abs(costs), 95)) if len(costs) else None,
                surrogate_fit_rmse_p95=float(np.percentile(fits, 95)) if len(fits) else None,
                cycle_p95_ms=elapsed_p95, cycle_deadline_misses=missed)


def read_routes(folder, protocol, digest, arm, references, protocols, digests):
    rows, plots = [], {}
    standalone_folder = MULTIDAY_ROOT / "missions"
    for route, route_sha in sorted(protocol["routes"].items()):
        _, points = read_gpx(folder, route, route_sha)
        row = dict(route=route, required_targets=len(points) - 1, audit_passed=False)
        status_base = folder / f"{Path(route).stem}_{arm}"
        new_trace = status_base.with_suffix(".json.gz")
        try:
            snapshot = references[route]
            require(snapshot["audit_passed"], f"Previous trace failed independent audit: {route}")
            if new_trace.exists():
                baseline = archived_case(snapshot["calibrated_nmpc"], REFERENCE, REFERENCE_ARM,
                                         protocols["calibrated"], digests["calibrated"], route)
                standalone = archived_case(snapshot["sail_jepa"], standalone_folder, SAIL_ARM,
                                           protocols["standalone"], digests["standalone"], route)
                matching_initial_conditions(baseline.initial, standalone.initial)
                require(baseline.summary["route_time_cap_s"] == standalone.summary["route_time_cap_s"],
                        "Previous route limits differ")
                row["calibrated"], row["standalone"] = baseline.summary, standalone.summary
                row["calibrated_arrivals"], row["standalone_arrivals"] = baseline.events, standalone.events
                assisted = audit_case(new_trace, folder, protocol, digest, route, arm)
                matching_initial_conditions(assisted.initial, baseline.initial)
                if protocol.get("maximum_seconds") is None:
                    require(assisted.summary["route_time_cap_s"] == baseline.summary["route_time_cap_s"],
                            "Assisted route limit differs from references")
                row["assisted"], row["assisted_arrivals"] = assisted.summary, assisted.events
                row["control"] = audit_control_diagnostics(new_trace, protocol["forecast_cost"])
                plots[route] = dict(calibrated=baseline, standalone=standalone, assisted=assisted)
            else:
                # The verified, hashed comparison supplies reference times while
                # the new route is pending. Reopen the traces when the pair exists.
                for key, source in (("calibrated", "calibrated_nmpc"), ("standalone", "sail_jepa")):
                    row[key] = snapshot[source]
                    row[f"{key}_arrivals"] = snapshot[f"{source}_events"]
                status_path = status_base.with_suffix(".progress.json")
                if status_path.exists():
                    row["progress"] = read_json(status_path)
            row["audit_passed"] = True
        except (ValueError, AssertionError, KeyError, OSError) as exc:
            row["audit_error"] = str(exc)
        rows.append(row)
    return rows, plots


def paired_results(rows, reference):
    pairs = [row for row in rows if row["audit_passed"] and "assisted" in row
             and row["assisted"]["terminal"] == row[reference]["terminal"] == "completed"]
    current = sum(row["assisted"]["elapsed_s"] for row in pairs)
    baseline = sum(row[reference]["elapsed_s"] for row in pairs)
    differences = [row["assisted"]["elapsed_s"] - row[reference]["elapsed_s"] for row in pairs]
    return dict(count=len(pairs), assisted_hours=current / 3600, reference_hours=baseline / 3600,
                elapsed_change_pct=100 * (current / baseline - 1) if baseline else None,
                faster=sum(diff < -1e-8 for diff in differences),
                tied=sum(abs(diff) <= 1e-8 for diff in differences),
                slower=sum(diff > 1e-8 for diff in differences))


def summarize(rows):
    audited = [row for row in rows if row["audit_passed"] and "assisted" in row]
    route_summaries = [row["assisted"] for row in audited]
    timing = [row["control"]["cycle_p95_ms"] for row in audited if row["control"]["cycle_p95_ms"] is not None]
    decision_sources, reason_counts, forecast_reasons = Counter(), Counter(), Counter()
    for row in audited:
        decision_sources.update(row["control"]["decision_sources"])
        reason_counts.update(row["control"]["fallback_reasons"])
        forecast_reasons.update(row["control"]["forecast_reasons"])
    decisions = sum(case["decisions"] for case in route_summaries)
    forecast_count = sum(row["control"]["forecast_active_decisions"] for row in audited)
    required = sum(row["required_targets"] for row in rows)
    reached = sum(case["reached_waypoints"] for case in route_summaries)
    completed = sum(case["terminal"] == "completed" for case in route_summaries)
    return dict(
        complete=len(audited) == len(rows), routes=len(rows), finalized=len(audited), completed=completed,
        required_targets=required, verified_arrivals=reached, all_waypoints_reached=completed == len(rows) and reached == required,
        terminal_outcomes=dict(Counter(case["terminal"] for case in route_summaries)),
        pairs={key: paired_results(rows, key) for key in ("calibrated", "standalone")},
        decisions=decisions, decision_sources=dict(decision_sources),
        forecast_active_decisions=forecast_count, forecast_active_fraction=forecast_count / decisions if decisions else 0.0,
        forecast_reasons=dict(forecast_reasons),
        solver_fallbacks=sum(row["control"]["solver_fallbacks"] for row in audited),
        fallback_reasons=dict(reason_counts), max_route_cycle_p95_ms=max(timing, default=None),
        median_route_cycle_p95_ms=float(np.median(timing)) if timing else None,
        cycle_deadline_misses=sum(row["control"]["cycle_deadline_misses"] for row in audited),
        audit_errors=sum(not row["audit_passed"] for row in rows),
    )


def plot_results(root, rows, plot_cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = root / "figures"
    destination.mkdir(exist_ok=True)
    paths = []
    pairs = [row for row in rows if row["audit_passed"] and row.get("assisted", {}).get("terminal") == "completed"]
    if pairs:
        fig, axis = plt.subplots(figsize=(11, max(3.2, 0.43 * len(pairs) + 1.8)))
        y = np.arange(len(pairs))
        for offset, key in zip((-0.18, 0.18), ("calibrated", "standalone")):
            differences = [100 * (row["assisted"]["elapsed_s"] / row[key]["elapsed_s"] - 1) for row in pairs]
            axis.barh(y + offset, differences, height=0.34, color=COLORS[key], label=LABELS[key])
        axis.set_yticks(y, [Path(row["route"]).stem for row in pairs])
        axis.invert_yaxis()
        axis.axvline(0, color="#263b4f", linewidth=1)
        axis.grid(axis="x", alpha=0.25)
        axis.set_xlabel("Assisted NMPC travel time change versus reference (%)")
        axis.set_title("Routes completed by both controllers")
        axis.legend()
        fig.tight_layout()
        path = destination / "route_time_change.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)

    focus = [route for route, cases in plot_cases.items() if "assisted" in cases and
             any(label in route for label in ("offshore", "corfu", "costiera"))]
    if focus:
        fig, axes = plt.subplots(len(focus), 1, figsize=(11, 2.8 * len(focus)), squeeze=False)
        for axis, route in zip(axes[:, 0], focus):
            for key, case in plot_cases[route].items():
                times = [0.0, *(event["time_s"] / 3600 for event in case.events), case.summary["elapsed_s"] / 3600]
                counts = [0, *range(1, len(case.events) + 1), len(case.events)]
                axis.step(times, counts, where="post", label=LABELS[key], color=COLORS[key])
            axis.set_title(Path(route).stem)
            axis.set_xlabel("Simulated hours")
            axis.set_ylabel("Ordered arrivals")
            axis.grid(alpha=0.25)
            axis.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        path = destination / "waypoint_progress.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)
    for route, cases in plot_cases.items():
        if "assisted" not in cases:
            continue
        fig, axis = plt.subplots(figsize=(7, 5))
        for key, case in cases.items():
            axis.plot(case.track[:, 1] / 1000, case.track[:, 0] / 1000, lw=0.9, color=COLORS[key], label=LABELS[key])
        points = cases["assisted"].points / 1000
        axis.plot(points[:, 1], points[:, 0], "k:o", markersize=3, label="GPX")
        for number, (north, east) in enumerate(points):
            axis.annotate(str(number), (east, north), xytext=(3, 3), textcoords="offset points", fontsize=7)
        axis.set_aspect("equal", adjustable="datalim")
        axis.set_xlabel("East (km)")
        axis.set_ylabel("North (km)")
        axis.set_title(Path(route).stem)
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
        fig.tight_layout()
        path = destination / f"{Path(route).stem}_tracks.png"
        fig.savefig(path, dpi=125)
        plt.close(fig)
        paths.append(path)
    return paths


def row_cell(case):
    if not case:
        return "—"
    if case["terminal"] == "completed":
        return f"{case['elapsed_s'] / 3600:.2f}"
    return case["terminal"].replace("_", " ")


def artifact_image(root, path):
    image = html.escape(os.path.relpath(path, root), quote=True)
    title = html.escape(path.stem.replace("_", " "))
    return f'<figure><img src="{image}" alt="{title}" loading="lazy"><figcaption>{title}</figcaption></figure>'


def table(headers, rows):
    fields = "".join("<tr>" + cells_html(row) + "</tr>" for row in rows)
    return '<div class="table"><table><thead><tr>' + cells_html(headers, "th") + "</tr></thead><tbody>" + fields + "</tbody></table></div>"


def diagnosis_section(root):
    path = root / "diagnosis.json"
    if not path.exists():
        return ""
    diagnosis = read_json(path)
    require(sha(diagnosis["source_verification"]) == diagnosis["source_verification_sha256"],
            "The standalone diagnosis refers to a different verification artifact")
    old = diagnosis["aggregate"]["conditions"]
    focus = diagnosis["focus_offshore_final_last_waypoint"]["conditions"]
    calibrated, standalone = old["calibrated_nmpc"], old["sail_jepa"]
    calibrated_end, standalone_end = focus["calibrated_nmpc"], focus["sail_jepa"]
    return f"""<h2>Why the standalone controller took longer</h2>
<p>Across the archived replays, standalone SAIL-JEPA sailed {standalone['executed_track_m'] / 1000:.2f} km
at a mean track speed of {standalone['measured_track_sog_mps']:.3f} m/s. Calibrated NMPC sailed
{calibrated['executed_track_m'] / 1000:.2f} km at {calibrated['measured_track_sog_mps']:.3f} m/s.
The standalone controller spent {standalone['away_from_active_waypoint_pct']:.1f}% of executed decisions increasing
distance to the active waypoint, compared with {calibrated['away_from_active_waypoint_pct']:.1f}% for calibrated NMPC.</p>
<p>On the final leg of the offshore test star, standalone SAIL-JEPA covered
{standalone_end['executed_track_m'] / 1000:.2f} km in {standalone_end['time_s'] / 3600:.2f} h.
Calibrated NMPC covered {calibrated_end['executed_track_m'] / 1000:.2f} km in {calibrated_end['time_s'] / 3600:.2f} h.
These differences describe executed tracks. Tacking, weather encountered along the track, and tactical heading choices can all affect them.
The assisted controller leaves heading selection to the common guide and applies the forecast through the NMPC cost.</p>"""


def smoke_section(root):
    path = root / "execution_verification.json"
    if not path.exists():
        return ""
    result = read_json(path)
    if result["resume_exact"] and result["archived_calibrated_prefix_same_states_commands"]:
        return f"""<p>On Costiera, an uninterrupted {result['uninterrupted_and_resumed_s']:.0f} s execution
and a run restored from {result['resumed_at_s']:.0f} s produced identical states and commands.
A fresh calibrated {result['baseline_prefix_s']:.0f} s prefix also matched the archived reference exactly.</p>"""
    return "<p>The smoke-check artifact records a mismatch in continuation or baseline parity.</p>"


def offshore_section(root):
    source = root / "offshore_leg_comparison.json"
    if not source.exists():
        return ""
    case = read_json(source)["routes"]["offshore_final_spokes"]
    labels = {"integrated": "Assisted NMPC", "calibrated": "Calibrated NMPC", "standalone": "Standalone SAIL-JEPA"}
    rows = []
    for arm, label in labels.items():
        summary = case[arm]
        last_leg = summary["legs"][-1]
        rows.append((label, f"{summary['hours']:.2f}", f"{last_leg['hours']:.2f}",
                     f"{last_leg['track_km']:.2f}", f"{last_leg['ground_speed_mps']:.3f}"))
    return ("<h3>Final offshore star</h3>"
            "<p>The assisted run shortened the large final-leg excursion of standalone SAIL-JEPA. "
            "The trajectories developed in different places and times under archived wind, waves, and current. "
            "The final-leg result describes the full controller comparison.</p>"
            + table(("Controller", "Route time h", "Final leg time h", "Final leg track km",
                     "Final leg ground speed m/s"), rows))


def matched_probe_section(root, protocol):
    path = root / "matched_forecast_probe.json"
    if not path.exists():
        return ""
    probe = read_json(path)
    require(probe["model"]["sha256"] == protocol["model"]["sha256"], "Matched probe used a different checkpoint")
    require(probe["config"] == protocol["forecast_cost"], "Matched probe forecast configuration differs")
    for source, digest in probe["sources"].items():
        require(sha(source) == digest, f"Matched probe source changed: {source}")
    delta, tradeoff, zero = (probe[key] for key in ("command_delta", "cost_tradeoff", "zero_kernel_equivalence"))
    compared = delta["paired_count"]
    require(compared == probe["samples"] == len(probe["records"]), "Incorrect matched sample count")
    residual = probe["off_grid_surrogate"]["pooled_deployed_checker_error"]
    rounded = [
        ("Any rudder or flap change above threshold", f"{delta['count_over_point_zero_one_deg']}/{compared} at {delta['threshold_deg']:.2f}°"),
        ("Rudder / flap command difference RMSE", " / ".join(f"{value:.3f}°" for value in delta["rmse_deg"])),
        ("Assisted augmented objective wins / ties / losses",
         f"{tradeoff['integrated_better_on_augmented_cost']} / {tradeoff['augmented_cost_ties']} / {tradeoff['integrated_worse_on_augmented_cost']}"),
        ("Assisted physical-only objective worse", f"{tradeoff['integrated_higher_physical_cost']}/{compared}"),
        ("Zero-correction comparison, exact selected commands", f"{zero['command_exact']}/{compared}"),
        ("Zero-correction comparison, maximum command difference", f"{zero['largest_command_difference_deg']:.3g}°"),
        ("Off-grid deployed quadratic RMSE", f"{residual['rmse']:.5f} objective units"),
        ("Calibrated / assisted latency p95", f"{probe['latency_ms']['calibrated']['p95']:.1f} / {probe['latency_ms']['integrated']['p95']:.1f} ms"),
    ]
    return f"""<h2>Matched-state forecast effect</h2>
<p>Closed-loop traces expose the complete controller effect. The matched probe instead fixes the state,
observations and GPX leg reference at each sampled instant and changes the optimizer objective.
Its zero-correction arm tests the compiled physical baseline.</p>
{table(("Diagnostic", "Observed result"), rounded)}
<p>The objective wins compare costs under the same augmented graph. Route speed comes from the closed-loop replays.
The off-grid check compares the quadratic with direct neural scores. The separately archived held-out benchmark measures
physical-state forecast accuracy.</p>"""


def write_report(root, verification, figures, protocol):
    stats, rows = verification["aggregate"], verification["routes"]
    status = "All route records audited" if stats["complete"] else "Provisional report"
    compare_text = []
    for key, pair in stats["pairs"].items():
        if not pair["count"]:
            continue
        label = LABELS[key]
        compare_text.append(f"<p>Against {label}, {pair['count']} routes completed in both runs. "
                            f"Simulated travel time totals {pair['assisted_hours']:.2f} h and {pair['reference_hours']:.2f} h "
                            f"({pair['elapsed_change_pct']:+.2f}%). Assisted NMPC was faster on {pair['faster']} routes, "
                            f"tied on {pair['tied']} and slower on {pair['slower']}.</p>")
    route_rows = []
    for row in rows:
        assisted = row.get("assisted")
        state = "Pending"
        if "audit_error" in row:
            state = "Audit error: " + row["audit_error"]
        elif assisted:
            state = assisted["terminal"].replace("_", " ")
            if assisted.get("error"):
                state += " — " + assisted["error"]
        elif "progress" in row:
            progress = row["progress"]
            state = f"Pending, last report {progress['reached_waypoints']}/{progress['target_waypoints']} targets"
        route_rows.append((Path(row["route"]).stem, state,
                           f"{assisted['reached_waypoints']}/{row['required_targets']}" if assisted else f"—/{row['required_targets']}",
                           row_cell(assisted), row_cell(row.get("calibrated")), row_cell(row.get("standalone")),
                           f"{100 * row['control']['forecast_active_fraction']:.1f}%" if row.get("control") else "—",
                           f"{assisted['minimum_executed_depth_m']:.1f}" if assisted else "—",
                           f"{row['control']['cycle_p95_ms']:.1f}" if assisted and row["control"]["cycle_p95_ms"] is not None else "—"))
    diagnostics = [
        ("Controller source", reason, count) for reason, count in sorted(stats["decision_sources"].items())
    ] + [
        ("Fallback reason", reason, count) for reason, count in sorted(stats["fallback_reasons"].items())
    ] + [
        ("Forecast reason", reason, count) for reason, count in sorted(stats["forecast_reasons"].items())
    ]
    attachments = [(root / "verification.json", "Independent audit and ordered waypoint arrivals"),
                   (root / "missions/protocol.json", "Assisted NMPC mission protocol"),
                   (MULTIDAY_ROOT / "report_en.html", "Standalone SAIL-JEPA and earlier controller configurations"),
                   (MULTIDAY_ROOT / "heldout_physics.json", "Held-out weather and action-response forecasts"),
                   (REFERENCE.parent / "report_en.html", "Archived calibrated NMPC report")]
    for filename, label in (("diagnosis.json", "Standalone route and final-leg diagnosis"),
                            ("execution_verification.json", "Mission replay and checkpoint verification"),
                            ("matched_forecast_probe.json", "Matched forecast objective probe"),
                            ("offshore_leg_comparison.json", "Executed offshore leg comparisons"),
                            ("unit_verification.log", "Model and optimizer test results"),
                            ("matched_control_probe.json", "Same-state control comparison"), ("REPRODUCE.txt", "Reproduction commands")):
        attachment = root / filename
        if attachment.exists():
            attachments.append((attachment, label))
    forecast = protocol["forecast_cost"]
    narrative = html.escape(str(protocol.get("prediction", "")).replace(
        "No tactical heading rotation.", "The common physical guide chooses the heading."
    ))
    content = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>SAIL-JEPA-assisted NMPC route verification</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:1180px;margin:2.5rem auto;padding:0 1.2rem;color:#203849}}
table{{border-collapse:collapse;width:100%;font-size:.875rem}} th,td{{border-bottom:1px solid #d5e0e5;padding:.5rem;text-align:left}}
th{{background:#e8f3f5}} h1,h2{{line-height:1.2}} a{{color:#076f68}} img{{width:100%;height:auto}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,370px),1fr));gap:1rem}}
figure{{margin:.5rem 0}} figcaption{{font-size:.82rem}} .table{{overflow:auto}} .status{{padding:1rem;border-left:4px solid #147d73;background:#eef7f6}}
</style>
<h1>SAIL-JEPA-assisted nonlinear MPC</h1>
<p class="status"><strong>{status}.</strong> The assisted controller completed {stats['completed']} of {stats['routes']} planned routes.
The independent audit verified {stats['verified_arrivals']} of {stats['required_targets']} ordered arrivals.</p>
<p>{narrative}</p>
<p>The controller builds a local quadratic cost from nine action-conditioned forecast samples.
It adds predicted progress, vertical and angular motion, and projected uncertainty to the continuous optimization.
The extra term is bounded in absolute value by {forecast['cost_limit']:.2f}.
The forecast uses a causal {forecast['history_seconds']:.0f} s observation history.</p>
{diagnosis_section(root)}
<h2>Same-route navigation</h2>
<p>New assisted runs are compared with the archived calibrated NMPC and standalone multiday SAIL-JEPA replays.
All three use the same GPX snapshots, executed Fossen plant, archived marine forcing and launch.
The comparison measures the complete controller configurations.</p>
{''.join(compare_text)}
{table(("GPX route", "Assisted outcome", "Assisted targets", "Assisted h", "Calibrated h", "Standalone h", "Forecast active",
        "Assisted min depth m", "Assisted cycle p95 ms"), route_rows)}
{offshore_section(root)}
<h2>Decision and timing audit</h2>
<p>The forecast scored {stats['forecast_active_decisions']:,} of {stats['decisions']:,}
executed decisions ({100 * stats['forecast_active_fraction']:.1f}%). This measures objective activity.
The optimizer used its solver or grid fallback {stats['solver_fallbacks']:,} times.
The recorded controller cycle exceeded the 5 s simulated control period {stats['cycle_deadline_misses']} times.
Runtime was measured in this simulation environment.</p>
{smoke_section(root)}
{matched_probe_section(root, protocol)}
{table(("Metric", "Value", "Decisions"), diagnostics) if diagnostics else ""}
<h2>Executed trajectories and waypoint progress</h2>
<p>Each arrival is the first ordered executed state within 40 m of the independently parsed GPX target.
The runner records minimum GEBCO depth from plant integration substeps.</p>
{''.join(artifact_image(root, path) for path in figures if not path.stem.endswith('_tracks'))}
<div class="gallery">{''.join(artifact_image(root, path) for path in figures if path.stem.endswith('_tracks'))}</div>
<p>{' · '.join(link(root, path, title) for path, title in attachments)}</p>
</html>"""
    target = root / "report_en.html"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=ROOT)
    parser.add_argument("--arm")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    folder = args.study_dir / "missions"
    protocol, digest, hashes = validate_protocol(folder)
    calibrated, calibrated_digest, calibrated_hashes = validate_protocol(REFERENCE)
    standalone, standalone_digest, standalone_hashes = validate_protocol(MULTIDAY_ROOT / "missions")
    compare_conditions(protocol, calibrated, "Calibrated NMPC", subset=args.allow_partial)
    compare_conditions(protocol, standalone, "Standalone SAIL-JEPA", subset=args.allow_partial)
    require(protocol["reference_protocol"]["sha256"] == calibrated_digest, "Calibrated protocol hash mismatch")
    require(protocol["standalone_protocol"]["sha256"] == standalone_digest, "Standalone protocol hash mismatch")
    require(protocol["model"]["sha256"] == standalone["model"]["sha256"], "Assisted and standalone checkpoints differ")
    references, reference_metadata = verified_references()
    arm = new_arm(protocol, args.arm)
    rows, plots = read_routes(folder, protocol, digest, arm, references,
                              {"calibrated": calibrated, "standalone": standalone},
                              {"calibrated": calibrated_digest, "standalone": standalone_digest})
    stats = summarize(rows)
    verification = dict(
        aggregate=stats, routes=rows, protocol_sha256=digest, calibrated_protocol_sha256=calibrated_digest,
        standalone_protocol_sha256=standalone_digest, reference_metadata_sha256=reference_metadata,
        checked_hashes={"assisted": hashes, "calibrated": calibrated_hashes, "standalone": standalone_hashes},
        same_checkpoint_as_standalone=True,
        depth_method="Runner reports minimum GEBCO depth from executed plant substeps",
    )
    write_json(args.study_dir / "verification.json", verification)
    figures = [] if args.no_figures else plot_results(args.study_dir, rows, plots)
    write_report(args.study_dir, verification, figures, protocol)
    print(json.dumps(stats, indent=2))
    if stats["audit_errors"]:
        for row in rows:
            if "audit_error" in row:
                print(f"{row['route']}: {row['audit_error']}")
        raise SystemExit(1)
    if not stats["complete"] and not args.allow_partial:
        raise SystemExit("Some finalized mission records are still pending. Use --allow-partial for a running batch.")


if __name__ == "__main__":
    main()
