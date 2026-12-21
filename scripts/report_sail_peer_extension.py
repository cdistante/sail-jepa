"""Final comparison after extending the weather archive.

The sealed study is read only. A rerun replaces an archive stop exactly once.
An optional scope.json excludes Corfu North from all reported comparisons.
Run with python -m scripts.report_sail_peer_extension. Every pass is a full audit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
from pathlib import Path
from statistics import mean

from scripts import report_sail_peer_all17 as base

ROOT = Path("runs/sail-peer-extended-20261218")
ORIGINAL = Path("runs/sail-peer-all17-20261215")
FIELDS = (*base.KEY, "arm")
CORFU = "current_route/rotta_corfu_nord.gpx"


def load(path):
    return json.loads(path.read_text())


def trial(row):
    return tuple(row[k] for k in FIELDS)


def scoped_selection(root, plan, parent, ledger):
    """Keep immutable plan identities while restricting trace access and all denominators."""
    path = root / "scope.json"
    digest = base.sha(path) if path.exists() else None
    excluded = load(path)["excluded_routes"] if digest is not None else []
    base.check(excluded in ([], [CORFU]), "Unexpected route exclusion")
    pairs = [(old, new) for old, new in zip(parent["cases"], plan["cases"], strict=True)
             if new["route"] not in excluded]
    included = {k: v for k, v in ledger.items() if v["route"] not in excluded}
    routes = sorted(set(plan["routes"]) - set(excluded))
    count = sum(len(c["arms"]) for _, c in pairs)
    reruns = sum(r["terminal"] == "archive_censored" for r in included.values())
    base.check(len(included) == count and len(pairs) == 10 * len(routes), "Inconsistent reporting scope")
    if excluded:
        base.check((len(routes), count, reruns, count-reruns) == (16, 1120, 161, 959),
                   "Unexpected cohort after excluding Corfu North")
    scope = dict(scope_sha256=digest, excluded_routes=excluded, included_routes=routes,
                 planned_episodes=plan["expected"], excluded_episodes=plan["expected"]-count,
                 expected_episodes=count, expected_scenarios=len(pairs),
                 ordered_targets=sum(plan["routes"][route]["targets"] for route in routes))
    return pairs, included, scope


def original_ledger(root, plan):
    """Only sealed, complete results can determine the selection of individual reruns."""
    old = ORIGINAL.resolve()
    base.check(root.resolve() != old and old not in root.resolve().parents, "Refusing to overwrite the parent")
    seal = load(old / "final_audit.json")
    base.check(seal["complete"] and seal["episodes"] == 1190 == plan["expected"], "Unsealed parent")
    base.check({"episodes.csv", "waypoints.csv", "plan.json", "report.json"} <= seal["checksums"].keys(),
               "Missing checksums in parent audit")
    for name, digest in seal["checksums"].items():
        base.check(base.sha(old / name) == digest, f"Parent audit failed for {name}")
    parent = load(old / "plan.json")
    for k in ("days", "variants", "routes", "arms", "models", "sensor_seed", "expected", "dt_s", "radius_m",
              "ais", "trim", "start_hour_utc", "forecast_dispersion_for_refits", "probe"):
        base.check(parent[k] == plan[k], f"Changed design variable {k}")
    base.check(plan["archive_end_utc"].rstrip("Z") == "2026-12-18T23:00:00", "Unexpected extended boundary")
    end = datetime.fromisoformat(plan["archive_end_utc"].rstrip("Z"))
    for before, after in zip(parent["cases"], plan["cases"], strict=True):
        available = int((end - datetime.fromisoformat(before["day"])).total_seconds())
        original = before["original_cap_s"]
        base.check(after == {**before, "cap_s": min(original, available), "archive_limited": original > available},
                   f"Case differs beyond the archive limit: {before['day']} {before['route']}")
    with (old / "episodes.csv").open(newline="") as stream:
        episodes = list(csv.DictReader(stream))
    ledger = {trial(e): e for e in episodes}
    keys = [tuple(c[k] for k in base.KEY) + (arm,) for c in plan["cases"] for arm in c["arms"]]
    base.check(len(ledger) == len(keys) == len(episodes) == plan["expected"] and set(ledger) == set(keys)
               and all(e["status"] == "verified" for e in episodes), "Incomplete parent ledger")
    parent_visits = defaultdict(list)
    with (old / "waypoints.csv").open(newline="") as stream:
        for visit in csv.DictReader(stream):
            parent_visits[trial(visit)].append(visit)
    return parent, ledger, parent_visits


def per_trial(case, arm, old_case, plan, parent, root, digests, old, marks):
    """Audit the trace against the exact protocol under which it ran, including its recorded cap."""
    repeated = old["terminal"] == "archive_censored"
    leaf = Path("episodes") / case["day"] / case["variant"] / Path(case["route"]).stem / arm
    if repeated:
        base.check(case["cohort"] == "held_dates" and old_case["archive_limited"]
                   and float(old["elapsed_s"]) == old_case["cap_s"] < case["cap_s"], "Ineligible replacement")
    else:
        base.check(not (root / leaf / "result.json").exists(), f"Unexpected rerun {leaf}")
    protocol_case, source_plan, directory = (case, plan, root) if repeated else (old_case, parent, ORIGINAL)
    folder = directory / leaf
    base.check((folder / "result.json").is_file(), f"Missing terminal result at {folder}")
    data = base.audit(folder, protocol_case, arm, source_plan["routes"][case["route"]],
                      marks, source_plan, digests[repeated])
    if not repeated:
        base.check(data["compact_sha256"] == old["compact_sha256"] and old["terminal"] == data["terminal"]
                   and int(old["reached_waypoints"]) == data["reached_waypoints"]
                   and float(old["elapsed_s"]) == data["elapsed_s"], f"Parent result differs at {leaf}")
    else:
        base.check(data["elapsed_s"] >= float(old["elapsed_s"]), f"Shortened rerun at {leaf}")
    entry = dict(**{k: case[k] for k in base.KEY}, arm=arm,
                 cap_s=protocol_case["cap_s"], archive_limited=protocol_case["archive_limited"],
                 status="verified", terminal=data["terminal"], elapsed_s=data["elapsed_s"],
                 reached_waypoints=data["reached_waypoints"], target_waypoints=data["target_waypoints"], reason=None,
                 source="rerun" if repeated else "parent", effective_cap_s=case["cap_s"],
                 effective_archive_limited=case["archive_limited"])
    metrics = data["windows"][str(float(data["elapsed_s"]))]
    episode = dict(**entry, family=base.family(arm), minimum_depth_m=data["minimum_executed_depth_m"],
                   **metrics, reused=data["reused"], compact_sha256=data["compact_sha256"])
    return folder, data, entry, episode


def arrival_rows(episode, record):
    stamp = datetime.fromisoformat(episode["day"])
    times = record["arrival_s"]
    for i, name in enumerate(record["names"]):
        reached = i < len(times)
        t = times[i] if reached else None
        yield dict(**{k: episode[k] for k in FIELDS}, terminal=episode["terminal"], waypoint_index=i+1,
                   name=name, reached=reached, arrival_s=t,
                   arrival_utc=(stamp + timedelta(seconds=t)).isoformat() + "Z" if reached else None,
                   leg_s=t - (times[i-1] if i else 0) if reached else None,
                   arrival_range_m=record["distance_m"][i] if reached else None, source=episode["source"])


def changed(old, episode, previous, current, visits):
    """Elapsed stop time is never treated as a passage time."""
    key = {k: episode[k] for k in (*FIELDS, "family")}
    for prior, now in zip(previous, current, strict=True):
        hit = prior["reached"] == "True"
        base.check(int(prior["waypoint_index"]) == now["waypoint_index"] and prior["name"] == (now["name"] or ""),
                   f"Waypoint order changed {key}")
        base.check(hit == (now["reached"] and now["arrival_s"] <= float(old["elapsed_s"]))
                   and (not hit or float(prior["arrival_s"]) == now["arrival_s"]), f"Arrival prefix changed {key}")
        visits.append(dict(**key, waypoint_index=now["waypoint_index"], name=now["name"],
                           before_reached=hit, after_reached=now["reached"], newly_reached=now["reached"] and not hit,
                           before_arrival_s=prior["arrival_s"], after_arrival_s=now["arrival_s"],
                           before_arrival_utc=prior["arrival_utc"], after_arrival_utc=now["arrival_utc"]))
    row = dict(**key, target_waypoints=episode["target_waypoints"],
               added_waypoints=episode["reached_waypoints"]-int(old["reached_waypoints"]),
               extra_elapsed_s=episode["elapsed_s"]-float(old["elapsed_s"]),
               after_passage_s=episode["elapsed_s"] if episode["terminal"] == "completed" else None)
    for name, src in (("before", old), ("after", episode)):
        for field in ("terminal", "cap_s", "elapsed_s", "reached_waypoints", *base.ROLL, "compact_sha256"):
            row[f"{name}_{field}"] = src[field]
    return row


def rerun_totals(rows):
    counts = Counter(r["after_terminal"] for r in rows)
    times = [r["after_passage_s"] for r in rows if r["after_passage_s"] is not None]
    return dict(runs=len(rows), completed=counts["completed"], archive_censored=counts["archive_censored"],
                route_time_cap=counts["route_time_cap"],
                other_stops=len(rows)-sum(counts[k] for k in ("completed", "archive_censored", "route_time_cap")),
                target_waypoints=sum(r["target_waypoints"] for r in rows),
                before_waypoints=sum(int(r["before_reached_waypoints"]) for r in rows),
                after_waypoints=sum(r["after_reached_waypoints"] for r in rows),
                added_waypoints=sum(r["added_waypoints"] for r in rows),
                extra_elapsed_s=sum(r["extra_elapsed_s"] for r in rows),
                mean_completed_passage_s=mean(times) if times else None)


def panels(rows, cases):
    cohorts, by_route = defaultdict(dict), []
    for cohort in dict.fromkeys(c["cohort"] for c in cases):
        expected = [c for c in cases if c["cohort"] == cohort]
        routes = sorted({c["route"] for c in expected})
        for panel in ("seed42", "all_seeds"):
            group = [r for r in rows if r["cohort"] == cohort and r["panel"] == panel]
            base.check(len(group) == len(expected), "Missing matched panel")
            stat = base.aggregate(group)
            stat.update(planned_cases=len(expected), planned_routes=len(routes),
                        by_variant={v: base.aggregate([r for r in group if r["variant"] == v])
                                    for v in sorted({c["variant"] for c in expected})})
            cohorts[cohort][panel] = stat
            for route in routes:
                suite = base.aggregate([r for r in group if r["route"] == route])
                for model, result in suite["models"].items():
                    by_route.append(dict(cohort=cohort, panel=panel, route=route, family=model,
                                         planned_cases=sum(c["route"] == route for c in expected),
                                         paired_cases=suite["paired_cases"], joint_completions=suite["joint_completions"],
                                         common_s=suite["common_s"], native_common_s=suite["native_common_s"], **result))
    conditions = []
    for day, variant in dict.fromkeys((c["day"], c["variant"]) for c in cases):
        subset = [r for r in rows if r["panel"] == "all_seeds" and r["day"] == day and r["variant"] == variant]
        conditions.append(dict(day=day, variant=variant, **base.aggregate(subset)))
    base.check(sum(c["paired_cases"] for c in conditions) == len(cases), "Incomplete launch strata")
    return dict(cohorts), by_route, conditions


def overview(data, routes):
    rr = data["reruns"]
    intro = []
    if data["excluded_routes"]:
        intro = ["## Scope of the extended comparison", "",
                 "This comparison covers 16 routes with 120 ordered targets. Corfu North was excluded "
                 "after the original experiment. All 70 entries for this route are excluded across every "
                 "controller, departure and condition, including the 19 November benchmark. The sealed "
                 "17-route study and both 1,190-entry plans remain intact. Results below apply to the "
                 "16 retained routes.", ""]
    intro += ["## Follow-up of missions stopped by weather coverage", "",
             f'Weather coverage ends at {data["archive_end_utc"].rstrip("Z")} UTC. '
             f'Of {data["verified_episodes"]:,} entries, {rr["runs"]} replace earlier archive stops and '
             f'{data["parent_retained"]} retain the original result. Each trial appears once. '
             "The 19 November benchmark is reported separately for the same routes.", "",
             "| Controller | Repeated | Arrived | Still at archive end | Time cap | Other stop | Waypoints before | Waypoints after | Additional |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model, x in rr["models"].items():
        intro.append(f'| {base.LABELS[model]} | {x["runs"]} | {x["completed"]} | {x["archive_censored"]} | '
                     f'{x["route_time_cap"]} | {x["other_stops"]} | {x["before_waypoints"]}/{x["target_waypoints"]} | '
                     f'{x["after_waypoints"]}/{x["target_waypoints"]} | {x["added_waypoints"]} |')
    intro += ["", "Reruns form a selected subset. Compare controllers in the matched tables below. "
              "The [before and after ledger](rerun-comparison.csv) lists elapsed times and roll over each complete observed record. "
              "The earlier clock ends at the archive boundary. Only new arrivals have passage times. "
              "Longer observation windows can increase exposure and peak roll. "
              "The [waypoint ledger](rerun-waypoints.csv) preserves both sets of arrival timestamps. "
              "The [summary](rerun-summary.csv) groups repeated trials by controller.", "",
              "In the episode and coverage files, source identifies retained and repeated trials. "
              "Recorded caps belong to the simulation that ran. Effective caps indicate how much time the updated comparison allows. "
              "The reused flag identifies historical Small Route traces.", ""]
    return base.brief(data, routes).replace("## Matched outcomes", "\n".join(intro) + "\n## Matched outcomes", 1)


def report(root=ROOT, force=False):
    """Rebuild the final comparison from primary trace files, always without cache."""
    root = Path(root)
    plan = load(root / "plan.json")
    parent, ledger, parent_visits = original_ledger(root, plan)
    case_pairs, ledger, scope = scoped_selection(root, plan, parent, ledger)
    digests = {False: base.sha(ORIGINAL / "plan.json"), True: base.sha(root / "plan.json")}
    coverage, episodes, visits, comparisons, seeds, windows, repeats, repeat_marks = ([] for _ in range(8))

    @lru_cache(maxsize=None)
    def marks(v, r):
        return base.gpx(base.SNAPSHOTS / v / "route_snapshot" / r, plan["routes"][r]["sha256"])

    for old_case, case in case_pairs:
        records, folders = {}, {}
        for arm in case["arms"]:
            key = tuple(case[k] for k in base.KEY) + (arm,)
            old = ledger[key]
            folder, data, entry, episode = per_trial(case, arm, old_case, plan, parent, root, digests, old,
                                                     marks(case["variant"], case["route"]))
            records[arm], folders[arm] = data, folder
            coverage.append(entry)
            episodes.append(episode)
            arrivals = list(arrival_rows(episode, data))
            visits.extend(arrivals)
            if episode["source"] == "rerun":
                repeats.append(changed(old, episode, parent_visits[key], arrivals, repeat_marks))
        for panel, group in (("seed42", base.group_for_seed(42)), ("all_seeds", base.FULL),
                             ("seed43", base.group_for_seed(43)), ("seed44", base.group_for_seed(44))):
            pair = base.paired(case, panel, group, records, folders, windows)
            if panel in ("seed42", "all_seeds"):
                comparisons.append(pair)
            if panel != "all_seeds":
                seeds.append(pair)
    cohorts, routes, conditions = panels(comparisons, [case for _, case in case_pairs])
    base.check(len(repeats) == sum(r["terminal"] == "archive_censored" for r in ledger.values()), "Missing repeats")
    base.check(len(episodes) == len(ledger) and len(visits) == sum(e["target_waypoints"] for e in episodes),
               "Unbalanced episode or waypoint count")
    totals = rerun_totals(repeats)
    totals["models"] = {m: rerun_totals([r for r in repeats if r["family"] == m]) for m in base.FAMILIES}
    totals["by_day"] = {d: rerun_totals([r for r in repeats if r["day"] == d]) for d in plan["days"][1:]}
    base.check(sum(x["newly_reached"] for x in repeat_marks) == totals["added_waypoints"], "Arrival tally mismatch")
    scope_path = root / "scope.json"
    base.check((base.sha(scope_path) if scope_path.exists() else None) == scope["scope_sha256"],
               "Reporting scope changed during verification")
    result = dict(**scope, updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), complete=True,
                  plan_sha256=digests[True], parent_plan_sha256=digests[False], audit_sha256=base.sha(Path(__file__)),
                  comparison_code_sha256=base.sha(Path(base.__file__)), parent_audit_sha256=base.sha(ORIGINAL/"final_audit.json"),
                  archive_end_utc=plan["archive_end_utc"], verified_episodes=len(episodes),
                  pending_episodes=0, audit_errors=[], statuses={"verified":len(episodes)},
                  terminal_counts=dict(Counter(r["terminal"] for r in episodes)), cohorts=cohorts, launch_conditions=conditions,
                  parent_retained=len(episodes)-len(repeats), reruns=totals)
    for name, rows in (("coverage", coverage), ("episodes", episodes), ("waypoints", visits), ("paired", comparisons),
                       ("paired-seeds", seeds), ("routes", routes), ("roll", windows), ("rerun-comparison", repeats),
                       ("rerun-waypoints", repeat_marks),
                       ("rerun-summary", [dict(family=m, **s) for m,s in totals["models"].items()])):
        base.export(root / (name+".csv"), rows)
    base.write(root/"report.md", overview(result, routes))
    base.write(root/"report.json", json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--force", action="store_true", help="Accepted for compatibility. Every pass verifies each trace.")
    args = parser.parse_args()
    output = report(args.root, force=args.force)
    print(f'{output["verified_episodes"]} verified, {output["parent_retained"]} retained and '
          f'{output["reruns"]["runs"]} repeated. See {args.root}/report.md')
