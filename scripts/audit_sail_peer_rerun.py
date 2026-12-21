"""Verify that extending a weather-censored mission preserves its entire old trajectory.

Run with two episode directories, or call check_repeat(old_path, new_path).
This read-only check supplements the normal full-episode route and safety audit.
It accepts a stop on the very first decision at the old weather boundary.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_episode(path, expected_end):
    result = json.loads((path / "result.json").read_text())
    proto_path = path / "protocol.json"
    proto = json.loads(proto_path.read_text())
    case = proto["case"]
    arm = proto["test_arm"]
    route = case["route"]
    root = path.parents[4]
    plan_path = root / "plan.json"
    plan = json.loads(plan_path.read_text())
    expected_path = root / "episodes" / case["day"] / case["variant"] / Path(route).stem / arm
    _require(expected_path == path, f"Episode stored under the wrong identity: {path}")
    _require(_sha(plan_path) == proto["plan_sha256"] == result["plan_sha256"], f"Plan mismatch: {path}")
    _require(_sha(proto_path) == result["episode_protocol_sha256"] == result["protocol_sha256"],
             f"Protocol mismatch: {path}")
    _require(_sha(path / "compact.npz") == result["compact_sha256"], f"Trace digest mismatch: {path}")
    _require(case in plan["cases"] and arm in case["arms"] and result["test_arm"] == arm,
             f"Mission not covered by the plan: {path}")
    spec = plan["routes"][route]
    _require(result["target_waypoints"] == spec["targets"] and
             _sha(path / "route_snapshot" / route) == spec["sha256"] == result["route_sha256"] == proto["route_sha256"],
             f"Route geometry or target count mismatch: {path}")
    _require(all(result[k] == case[k] for k in ("route", "variant", "cohort", "archive_limited"))
             and case["cohort"] == "held_dates" and result["start_utc"] == proto["start_utc"] == case["day"]+"T00:00:00",
             f"Wrong launch or variant: {path}")
    _require(proto["model"] == plan["models"][arm] and
             result["sensor_seed"] == proto["sensor_seed"] == plan["sensor_seed"] and
             proto["mean_only"] == (arm != "zero") and proto["zero_learned_cost"] == (arm == "zero") and
             proto["ipopt_active_max_iter"] == 20 and not proto["trim"] and not proto["ais"],
             f"Controller protocol mismatch: {path}")
    _require(plan["archive_end_utc"].removesuffix("Z") == expected_end, f"Unexpected weather horizon: {path}")
    available = int((datetime.fromisoformat(expected_end) - datetime.fromisoformat(proto["start_utc"])).total_seconds())
    cap = min(available, case["original_cap_s"])
    _require(case["cap_s"] == result["route_time_cap_s"] == cap and case["archive_limited"] == (available < case["original_cap_s"])
             and case["original_cap_s"] == spec["cap_s"] and 0 < result["elapsed_s"] <= cap,
             f"Wrong cap or elapsed time: {path}")
    if result["terminal"] in ("archive_censored", "route_time_cap"):
        _require(result["elapsed_s"] == cap and case["archive_limited"] == (result["terminal"] == "archive_censored"),
                 f"Wrong stop attribution: {path}")
    _require(len(result["arrival_s"]) == result["reached_waypoints"] and
             (result["terminal"] == "completed") == (result["reached_waypoints"] == spec["targets"]),
             f"Inconsistent waypoint summary: {path}")
    return plan, proto, result


def _shapes(result):
    n = result["decisions"]
    return {
        "times_s": (n+1,), "states": (n+1, 14), "roll_deg": (n+1,), "xy_m": (n+1, 2),
        "points_m": (result["target_waypoints"]+1, 2), "origin": (2,),
        "commands_deg": (n, 2), "native_peak_roll_deg": (n,), "native_roll_integrals": (n, 3),
        "min_depth_m": (n,), "active": (n,), "fallback": (n,), "iterations": (n,),
    }


def _compare_arrays(ref, trial, old, new):
    a_shapes, b_shapes = _shapes(old), _shapes(new)
    _require(set(ref.files) == set(trial.files) == set(a_shapes), "Unexpected compact trace schema")
    for name in a_shapes:
        a, b = ref[name], trial[name]
        _require(a.shape == a_shapes[name] and b.shape == b_shapes[name] and a.dtype == b.dtype,
                 f"Trace shape or type mismatch for {name}")
        if name == "times_s":
            _require(a[0] == 0 and a[-1] == old["elapsed_s"] and (np.diff(a) == 5).all() and
                     b[-1] == new["elapsed_s"] and (np.diff(b) > 0).all(), "Wrong mission clock")
        # State arrays include the old terminal sample. Command and interval arrays stop one row earlier.
        prefix = b[:len(a)]
        _require(a.shape == prefix.shape and np.isfinite(a).all(), f"Truncated or nonfinite prefix for {name}")
        if not np.array_equal(a, prefix):
            flat = int(np.argmax(a != prefix))
            coord = tuple(int(i) for i in np.unravel_index(flat, a.shape))
            raise ValueError(f"{name} first changed at {coord}: old={a[coord]!r}, new={prefix[coord]!r}")
    return len(a_shapes)


def check_repeat(old_path: Path, new_path: Path) -> dict:
    """Return audit counts on success. A changed input or sample raises ValueError."""
    old_path, new_path = Path(old_path).resolve(), Path(new_path).resolve()
    before, p, old = _read_episode(old_path, "2026-12-06T23:00:00")
    after, q, new = _read_episode(new_path, "2026-12-18T23:00:00")
    _require(old["terminal"] == "archive_censored" and old["archive_limited"], "Only old archive stops may be rerun")
    _require(old["plan_sha256"] != new["plan_sha256"] and old["route_time_cap_s"] < new["route_time_cap_s"]
             and new["elapsed_s"] >= old["elapsed_s"] and new["decisions"] >= old["decisions"],
             "The rerun did not reproduce the original window under a longer cap")
    for name in ("day", "variant", "route", "cohort", "original_cap_s"):
        _require(p["case"][name] == q["case"][name], f"Case changed: {name}")
    for name in ("test_arm", "model", "start_utc", "route_sha256", "sensor_seed", "mean_only",
                 "zero_learned_cost", "trim", "ais", "ipopt_active_max_iter"):
        _require(p[name] == q[name], f"Trial protocol changed: {name}")
    for name in ("dt_s", "radius_m", "trim", "ais", "forecast_dispersion_for_refits", "probe", "protocols"):
        _require(before[name] == after[name], f"Controller or simulator design changed: {name}")
    _require(old["waypoint_names"] == new["waypoint_names"] and
             old["arrival_s"] == [t for t in new["arrival_s"] if t <= old["elapsed_s"]],
             "Ordered waypoint visits changed before the old cutoff")
    with np.load(old_path / "compact.npz", allow_pickle=False) as ref, np.load(new_path / "compact.npz", allow_pickle=False) as trial:
        arrays = _compare_arrays(ref, trial, old, new)
    return dict(prefix_exact=True, arrays_checked=arrays, prefix_s=old["elapsed_s"],
                prefix_decisions=old["decisions"], prefix_states=old["decisions"]+1,
                prefix_waypoints=old["reached_waypoints"], added_s=new["elapsed_s"]-old["elapsed_s"],
                added_waypoints=new["reached_waypoints"]-old["reached_waypoints"], terminal=new["terminal"],
                old_compact_sha256=old["compact_sha256"], new_compact_sha256=new["compact_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_path", type=Path)
    parser.add_argument("new_path", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_repeat(args.old_path, args.new_path), indent=2, allow_nan=False))
