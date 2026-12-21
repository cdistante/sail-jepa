"""Reproduce the 150 s prefix controls for a new extension, without editing prior runs."""
from pathlib import Path
import tempfile
from unittest.mock import patch

from scripts import sail_peer_reruns as reruns
from scripts.sail_peer_all17 import TRIO, read, require, sha, write_once


def main():
    root = reruns.ROOT
    require(not (root / "final_audit.json").exists(), "Already sealed")
    require(read(reruns.OLD / "final_audit.json")["complete"], "Audit the original matrix first")
    plan = reruns.make_plan()
    scope = read(Path("benchmarks/matched_control_1120/scope.json"))
    write_once(root / "scope.json", scope)
    jobs = reruns.eligible(plan)
    require(len(jobs) == scope["previous_eligible"], "Different parent stopping pattern")
    # These three short controls preceded the exclusion and never enter the results.
    case = ("2026-11-26", "nominal", "current_route/rotta_corfu_nord.gpx")
    trials = []
    with tempfile.TemporaryDirectory(dir=root) as directory:
        temp = Path(directory)
        (temp / "plan.json").write_bytes((root / "plan.json").read_bytes())
        with patch.object(reruns, "ROOT", temp):
            for arm in TRIO:
                trials.append(reruns.execute(*jobs[(*case, arm)], stop=30))
    write_once(root / "replication.json", dict(plan_sha256=sha(root / "plan.json"), trials=trials))
    print("Verified three 150 s prefix checks. Comparison scope excludes Corfu North.")


if __name__ == "__main__":
    main()
