"""Recompute the S4 command ranking and S5 route comparison with Python 3.11+."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean

# GPX stems used for fitting or validation. Six of 16 routes remain in this set.
EXPOSED = {"naples_survey_12", "naples_v2_return", "otranto_survey_12",
           "otranto_v2_return", "offshore_train_spokes", "offshore_validation_spokes"}
SEEDS = (42, 43, 44)
FAMILIES = ("physical", "jepa", "supervised")
ARMS = {"zero": "physical", **{f"{f}_seed{s}": f for f in FAMILIES[1:] for s in SEEDS}}
CONDITIONS = {"nominal", "hydrodynamics", "weather_minus"}
DATES = {"2026-11-26", "2026-12-01", "2026-12-06"}


def require(condition, what):
    if not condition:
        raise ValueError(what)


def key(row):
    return tuple(row[k] for k in ("day", "variant", "route", "arm"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def credit(truth, predicted):
    require(len(truth) == len(predicted) == 9, "Unexpected action count")
    require(all(math.isfinite(x) for x in [*truth, *predicted]), "Non-finite score")
    out = []
    for i, t in enumerate(truth):
        for j in range(i):
            gap, pred = t - truth[j], predicted[i] - predicted[j]
            if abs(gap) > 1e-6:
                out.append(0.5 if abs(pred) <= 1e-6 else float(gap * pred > 0))
    return mean(out)


def ranking(folder):
    with gzip.open(folder / "ranking/cases-ranks.json.gz", "rt") as stream:
        rows = json.load(stream)["rows"]
    groups = Counter((r["route"], r["variant"]) for r in rows)
    require(len(groups) == 51 and set(groups.values()) == {8}, "S4 design mismatch")
    require(len({(r["route"], r["variant"], r["index"]) for r in rows}) == 408,
            "Repeated ranking history")
    score, equal = defaultdict(list), defaultdict(list)
    for row in rows:
        truth, physical, predictions = row["realized"], row["physical"], row["results"]
        for arm, family in {**ARMS, "released": "original"}.items():
            result = predictions[arm]
            value = credit(truth, result["loss_hat"])
            require(abs(result["grid"]["concordance"] - value) < 1e-10,
                    f"Incorrect concordance for {arm}")
            score[family].append(value)
        for seed in SEEDS:
            pair = {f: predictions[f"{f}_seed{seed}"] for f in FAMILIES[1:]}
            if not all(record["active"] for record in pair.values()):
                continue
            terms = {f: [x-y for x, y in zip(entry["loss_hat"], physical, strict=True)]
                     for f, entry in pair.items()}
            ranges = {f: max(v)-min(v) for f, v in terms.items()}
            target = min(ranges.values())
            require(target > 0, "Empty accepted range")
            for family, term in terms.items():
                equalized = [x + target / ranges[family] * delta
                             for x, delta in zip(physical, term, strict=True)]
                equal[family].append(credit(truth, equalized))
    return {"states": len(rows),
            "concordance_pct": {f: 100*mean(v) for f, v in score.items()},
            "common_acceptances": len(equal["jepa"]),
            "equalized_concordance_pct": {f: 100*mean(v) for f, v in equal.items()}}


def matched(folder):
    series = read(folder / "episodes.csv")
    cases = {key(e): e for e in series}
    require(len(cases) == len(series) == 1120, "S5 must have 1,120 unique executions")
    marks = defaultdict(list)
    for w in read(folder / "waypoints.csv"):
        marks[key(w)].append(w)
    require(marks.keys() == cases.keys() and sum(map(len, marks.values())) == 8400,
            "Unexpected waypoint inventory")
    rolls = [r for r in read(folder / "roll.csv") if r["panel"] == "all_seeds"]
    roll = {key(r): r for r in rolls}
    require(len(rolls) == len(roll) and cases.keys() == roll.keys(), "Roll inventory mismatch")
    grouped = defaultdict(dict)
    for k, e in cases.items():
        day, variant, route, arm = k
        require(ARMS[arm] == e["family"] and e["status"] == "verified", f"Unverified arm {k}")
        require(Path(route).stem != "rotta_corfu_nord" and e["terminal"] != "archive_censored",
                f"Out of scope {k}")
        require((day in DATES and variant in CONDITIONS and e["cohort"] == "held_dates") or
                (day == "2026-11-19" and variant == "nominal" and e["cohort"] == "full_window"),
                f"Unexpected launch {k}")
        n = int(e["reached_waypoints"])
        require(len(marks[k]) == int(e["target_waypoints"]) and 0 <= n <= len(marks[k])
                and (n == len(marks[k])) == (e["terminal"] == "completed"), f"Wrong counts {k}")
        last = 0.0
        for i, w in enumerate(sorted(marks[k], key=lambda v: int(v["waypoint_index"])), 1):
            require(i == int(w["waypoint_index"]) and w["reached"] == str(i <= n),
                    f"Waypoint order {k}")
            if i <= n:
                t = float(w["arrival_s"])
                require(last <= t <= float(e["elapsed_s"]) and t % 5 == 0 and
                        0 <= float(w["arrival_range_m"]) <= 40.000001, f"Bad waypoint {k}")
                last = t
            else:
                require(not w["arrival_s"], f"Unexpected time for unreached waypoint {k}")
        if e["terminal"] == "completed":
            require(last == float(e["elapsed_s"]), f"Terminal time mismatch {k}")
        grouped[k[:3]][arm] = e
    routes = {k[2] for k in grouped}
    require(len(routes) == 16 and len(grouped) == 160, "S5 design mismatch")
    for k, g in grouped.items():
        require(g.keys() == ARMS.keys(), f"Unmatched scenario {k}")
        duration = min(float(e["elapsed_s"]) for e in g.values())
        require(all(float(roll[key(e)]["native_common_s"]) == duration for e in g.values()),
                f"Different roll windows {k}")

    def summarize(subset):
        joint = [g for g in subset if all(e["terminal"] == "completed" for e in g.values())]
        families = {}
        for f in FAMILIES:
            selected = [e for g in subset for e in g.values() if e["family"] == f]
            windows = [roll[key(e)] for e in selected if float(roll[key(e)]["native_common_s"]) > 0]
            sq = sum(float(r["native_common_s"]) * float(r["native_rms_roll_deg"])**2 for r in windows)
            times = [mean(float(e["elapsed_s"]) for e in g.values() if e["family"] == f) for g in joint]
            families[f] = dict(completed=sum(e["terminal"] == "completed" for e in selected),
                               executions=len(selected), reached=sum(int(e["reached_waypoints"]) for e in selected),
                               targets=sum(int(e["target_waypoints"]) for e in selected),
                               pooled_joint_h=sum(times)/3600,
                               roll_rms_deg=math.sqrt(sq/sum(float(r["native_common_s"]) for r in windows)))
        return {"cases": len(subset), "joint": len(joint), "models": families}

    held = {k: g for k, g in grouped.items() if k[0] in DATES}
    return dict(nominal_overlap=summarize([g for k, g in grouped.items() if k[0] not in DATES]),
                held_dates=summarize(list(held.values())),
                outside_fit_and_selection=summarize([g for k, g in held.items() if Path(k[2]).stem not in EXPOSED]),
                leave_one_route_out={r: summarize([g for k, g in held.items() if k[2] != r])
                                     for r in sorted(routes)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Extracted root containing S4/ and S5/")
    args = parser.parse_args()
    try:
        results = {"S4": ranking(args.directory / "S4"), "S5": matched(args.directory / "S5")}
        print(json.dumps(results, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, ZeroDivisionError) as err:
        parser.exit(1, f"Verification failed. {err}\n")


if __name__ == "__main__":
    main()
