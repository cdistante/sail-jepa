"""Reproduce the v1 post hoc checks in S7. Python 3.10+ and NumPy.

Public: python verify_s7.py SAIL-JEPA-S4-S6-data.zip s7-observations.json
With the original local mission archive, add --extract-from <project-root> to
regenerate the compact evidence instead of reading it. Writes no mission files.
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io
import json
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

METHODS = ("physical", "jepa", "supervised")
TOL = 1e-6
SEED = 20261221
M = 100_000
STOP = {
    "controller_failure": "No finite feasible grid command",
    "guidance_failure": "No chart-safe sailing heading in guidance polar",
}
FIELDS = ("decisions", "forecast_active_decisions", "fallback_count", "cycle_deadline_misses")


def check(ok, text):
    if not ok:
        raise ValueError(text)


def get_inputs(path):
    with ZipFile(path) as src:
        required = ("S4/ranking/cases-ranks.json.gz", "S5/episodes.csv", "S5/paired.csv",
                    "S5/geographic-sensitivity.json")
        hashes = {name: h for h, name in (line.split("  ", 1) for line in
                  src.read("SHA256SUMS").decode().splitlines())}
        data = {n: src.read(n) for n in required}
        for n in data:
            check(hashlib.sha256(data[n]).hexdigest() == hashes[n], "Hash mismatch: " + n)
        def rows(n):
            return [r for r in csv.DictReader(io.StringIO(data[n].decode("utf-8")))
                    if r["cohort"] == "held_dates"]
        cases = json.loads(gzip.decompress(data[required[0]]))["rows"]
        logs = rows(required[1])
        trials = {r["compact_sha256"]: r for r in logs}
        paired = [r for r in rows(required[2]) if r["panel"] == "all_seeds"]
        check(len(logs) == len(trials) == 1008 and len(cases) == 408, "Unexpected input counts")
        check(len(paired) == len({(r["day"],r["variant"],r["route"]) for r in paired}) == 144,
              "Incomplete or repeated case keys")
        return cases, trials, paired, json.loads(data[required[3]])


def extract(root, trials, split):
    """Use only the admitted run for each S5 digest, including accepted repeats."""
    batches = [root / "runs" / b / "episodes" for b in
               ("sail-peer-all17-20261215", "sail-peer-extended-20261218")]
    routes, ids, counters = {}, {}, {}
    for route in sorted(split["panels"]["held_dates"]["routes"]):
        p = Path(route)
        check(not p.is_absolute() and ".." not in p.parts, "Unexpected GPX path")
        f = batches[0] / "2026-11-19/nominal" / p.stem / "zero/route_snapshot" / p
        coords = [(float(pt.get("lat")), float(pt.get("lon")))
                  for pt in ET.parse(f).findall(".//{*}rtept")]
        check(len(coords) > 1, "Empty route")
        routes[route] = {"gpx_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                         "vertex_ids": [ids.setdefault(xy, len(ids)) for xy in coords]}
    for batch in batches:
        for path in batch.glob("*/*/*/*/result.json"):
            d = json.loads(path.read_bytes())
            key = d.get("compact_sha256")
            if key not in trials:
                continue
            e = trials[key]
            check(key not in counters, "Repeated result for " + key)
            check(all(d[k] == e[k] for k in ("terminal", "variant", "route")) and
                  d["test_arm"] == e["arm"] and d["start_utc"][:10] == e["day"] and
                  d["elapsed_s"] == float(e["elapsed_s"]), "Run key mismatch")
            check(routes[d["route"]]["gpx_sha256"] == d["route_sha256"], "GPX mismatch")
            check(d["error"] == STOP.get(d["terminal"]), "Unknown termination reason")
            check(d["forecast_active_decisions"] + d["forecast_fallback_count"] == d["decisions"],
                  "Forecast counters differ")
            counters[key] = [d[k] for k in FIELDS] + [d["error"]]
    check(counters.keys() == trials.keys(), "Source logs incomplete")
    return {"columns": list(FIELDS) + ["stop_reason"], "by_compact_sha256": counters,
            "routes": routes}


def rank(cases, cap):
    """Reduce accepted corrections, keeping the decision state, box and gate fixed."""
    eligible = local = flips = states = gains = changes = better = ties = n = 0
    saturated = 0
    correct = 0.
    for case in cases:
        model = case["results"]["released"]
        physical, realized = case["physical"], case["realized"]
        norm = sum(map(abs, model["coeff"]))
        check(norm <= .12+1e-10, "Invalid coefficient norm")
        saturated += abs(norm-.12) < 1e-10
        alpha = min(1., cap/norm) if norm else 0.
        check(len(physical) == len(realized) == len(model["loss_hat"]) == 9, "Incomplete grid")
        costs = [p+alpha*(j-p) for p,j in zip(physical, model["loss_hat"])]
        old = min(range(9), key=physical.__getitem__)
        new = min(range(9), key=costs.__getitem__)
        changes += old != new
        better += realized[new]+TOL < realized[old]
        flipped = False
        for i,j in combinations(range(9), 2):
            dp,da,dr = (arr[i]-arr[j] for arr in (physical, costs, realized))
            if abs(dr) <= TOL:
                continue
            n += 1
            eligible += abs(dp) < 2*cap
            local += abs(dp) < 2*min(cap,norm)
            ties += abs(da) <= TOL
            correct += .5 if abs(da) <= TOL else float(da*dr > 0)
            if abs(dp) > TOL and abs(da) > TOL and dp*da < 0:
                check(abs(dp) < 2*min(cap,norm)+1e-10, "Reversal outside bound")
                flipped = True
                flips += 1
                gains += da*dr > 0
        states += flipped
    return dict(cap=cap, states=len(cases), pairs=n, eligible_global=eligible,
                eligible_at_fit_norm=local, strict_reversals=flips, states_with_reversals=states,
                corrected_pairs=gains, worsened_pairs=flips-gains, changed_grid_winners=changes,
                better_winners=better, predicted_ties=ties, concordance_pct=100*correct/n,
                original_fits_at_0_12=saturated)


def geography(split, evidence):
    routes = evidence["routes"]
    check(set(routes) == set(split["panels"]["held_dates"]["routes"]), "Unknown routes")
    ref = {r: v["vertex_ids"] for r,v in routes.items()
           if Path(r).stem in split["excluded_for_geographic_check"]}
    candidates = set(routes) - set(ref)
    check(len(ref) == 6 and len(candidates) == 10, "Route split mismatch")
    matches = []
    for r in sorted(candidates):
        seq = routes[r]["vertex_ids"]
        for other, pts in sorted(ref.items()):
            if pts[:len(seq)] == seq:
                matches.append(dict(candidate=r, parent=other, legs=len(seq)-1))
    return matches, candidates - {item["candidate"] for item in matches}


def cohort(rows):
    joint = [r for r in rows if r["joint_completion"] == "True"]
    result = {}
    for m in METHODS:
        def total(field):
            return sum(int(r[m+"_"+field]) for r in rows)
        n = total("runs")
        result[m] = dict(runs=n, completed=total("completed"), arrivals=total("waypoint_arrivals"),
                         targets=sum(int(r["target_waypoints"])*int(r[m+"_runs"]) for r in rows),
                         pooled_hours=sum(float(r[m+"_travel_s"]) for r in joint)/3600)
    return dict(cases=len(rows), joint_cases=len(joint), methods=result,
                jepa_time_pct={m: 100*(result["jepa"]["pooled_hours"]/result[m]["pooled_hours"]-1)
                               for m in ("physical","supervised")})


def resample(rows):
    """Resample route blocks. Retain all nine scenarios and all arms in each block."""
    routes = sorted({r["route"] for r in rows})
    blocks = [cohort([r for r in rows if r["route"] == path]) for path in routes]
    check(len(routes) == 16 and all(b["cases"] == 9 for b in blocks), "Missing route blocks")
    t = np.array([[b["methods"][m]["pooled_hours"] for m in METHODS] for b in blocks])
    c = np.array([[b["methods"][m]["completed"]/b["methods"][m]["runs"]
                   for m in METHODS] for b in blocks])
    indices = np.random.default_rng(SEED).integers(0, len(routes), (M, len(routes)))
    ts, cs = t[indices].sum(axis=1), c[indices].mean(axis=1)
    stars = [Path(p).stem in {"offshore_train_spokes", "offshore_validation_spokes"} for p in routes]
    result = {"seed": SEED, "replicates": M, "percentiles": [2.5,50,97.5],
              "training_and_validation_share_pct": 100*t[stars,0].sum()/t[:,0].sum()}
    for k in (0,2):
        result[METHODS[k]] = {
            "time_pct": np.quantile(100*(ts[:,1]/ts[:,k]-1), [.025,.5,.975]).tolist(),
            "completion_pp": np.quantile(100*(cs[:,1]-cs[:,k]), [.025,.5,.975]).tolist()}
    return result


def behavior(trials, evidence):
    check(evidence["columns"] == list(FIELDS)+["stop_reason"], "Wrong counter schema")
    observations = evidence["by_compact_sha256"]
    check(observations.keys() == trials.keys(), "Receipt and table keys differ")
    counts = {m:Counter() for m in METHODS}
    groups = defaultdict(Counter)
    controller_wind = Counter()
    for key, row in trials.items():
        d = dict(zip(evidence["columns"], observations[key], strict=True))
        check(d["stop_reason"] == STOP.get(row["terminal"]), "Inconsistent termination")
        check(d["decisions"]*5 == float(row["elapsed_s"]), "Clock mismatch")
        check(all(0 <= d[f] <= d["decisions"] for f in FIELDS), "Counter out of range")
        agg = counts[row["family"]]
        agg.update({k:d[k] for k in FIELDS})
        agg["executions"] += 1
        agg[row["terminal"]] += 1
        if row["terminal"] == "controller_failure":
            controller_wind[row["variant"]] += 1
        if d["cycle_deadline_misses"]:
            group = groups[(row["route"],row["day"])]
            group["misses"] += d["cycle_deadline_misses"]
            group["executions"] += 1
    for agg in counts.values():
        agg["active_pct"] = 100*agg["forecast_active_decisions"]/agg["decisions"]
        for t in STOP:
            agg.setdefault(t,0)
    return dict(methods=counts, decisions=sum(v["decisions"] for v in counts.values()),
                misses=sum(v["cycle_deadline_misses"] for v in counts.values()),
                affected=[dict(route=r, day=d, **v) for (r,d),v in sorted(groups.items())],
                controller_stops_by_condition=controller_wind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--extract-from", type=Path, help="Local mission project with the original logs")
    args = parser.parse_args()
    states, trials, rows, split = get_inputs(args.archive)
    if args.extract_from:
        bundle = extract(args.extract_from, trials, split)
        args.evidence.write_text(json.dumps(bundle, sort_keys=True, separators=(",",":"))+"\n",
                                 encoding="utf-8")
    bundle = json.loads(args.evidence.read_bytes())
    prefixes, retained = geography(split,bundle)
    results = dict(caps=[rank(states,c) for c in (0.,.03,.06,.12)],
                   exact_prefixes=prefixes, six_routes=cohort([r for r in rows if r["route"] in retained]),
                   all_routes=cohort(rows), paired_route_bootstrap=resample(rows),
                   terminal_and_timing=behavior(trials, bundle))
    x = results["caps"][-1]
    check([x[k] for k in ("pairs","eligible_global","eligible_at_fit_norm","strict_reversals",
           "corrected_pairs","worsened_pairs")] == [14688,5604,1899,379,64,315], "Ranking drift")
    check(len(prefixes) == 4 and len(retained) == 6 and results["six_routes"]["joint_cases"] == 42,
          "Route sensitivity mismatch")
    check(results["all_routes"]["joint_cases"] == 117, "Joint arrivals mismatch")
    check(results["terminal_and_timing"]["decisions"] == 30185036 and
          results["terminal_and_timing"]["misses"] == 31, "Timing mismatch")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
