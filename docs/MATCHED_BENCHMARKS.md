# Verification and simulator replay

The paper uses the original v1 controller for the complete-system benchmark and independent mean-only refits for the matched comparison. The following table distinguishes the experiments.

| Study | Unit and population | What changes |
|---|---|---|
| [Plant mismatch](../benchmarks/plant_mismatch_340/) | 17 routes × 10 conditions × 2 systems | Complete controller, including solver policy and trim |
| [Factorial](../benchmarks/factorial_ablation/) | 17 routes × 4 treatments in weaker wind | Objective switch and physical trim |
| [Command ranking](../benchmarks/command_ranking/) | 408 archived states × 9 candidate commands | Physical, original JEPA and six paired refit predictions |
| [Matched control](../benchmarks/matched_control_1120/) | 160 route, launch and condition combinations × 7 executions | Zero correction, three JEPA refits and three supervised refits |

## Check reported tables on a laptop

Use Python 3.11 or later from the repository root. Download [S2](https://doi.org/10.5281/zenodo.25133616) and the companion S4–S6 archive linked in the repository README. Extract each before running the commands. Point S2 at the directory containing `evidence.json` and EXT at the directory containing `S4`, `S5`, `S6` and `verify.py`.

```bash
S2=/path/to/evidence
EXT=/path/to/extracted
python -m sailjepa evidence "$S2" > original-studies.json
python "$EXT/verify.py" "$EXT"
python -m scripts.verify_sail_matched "$EXT" > matched-studies.json
```

The first command checks the original matrix and factorial. The archive's verifier checks the data package. The last command independently derives ranking from the nine scores, validates ordered waypoint records against terminal times and the 40 m radius, and recomputes common-window roll and joint passage times. It reports the three held departure dates, the overlapping November 19 departure, the subset outside fitting and selection, and all 16 route omissions. These checks use the Python standard library. They do not reconstruct raw vessel motion.

## Rerun with external inputs

The code below uses the [scientific environment and external assets](REPRODUCE.md) plus the frozen teacher datasets, original model and 17-route mission snapshot with its compiled libraries, and extended marine fields through December 18, 2026. A fresh acquisition may differ. The public tables cannot substitute for these files. The simulator uses trusted local checkpoint and pickle files. Run only on inputs you trust in an isolated Linux checkout. Install ReportLab and DejaVu Sans for optional PDF generation.

The archived runners expect fixed relative paths under `runs/` and `data/`. Several source receipts also retain absolute paths from the originating environment. Restore the authorized inputs in a disposable copy with no prior outputs for the following commands. Preserve archived data separately. Start with the original 340-run experiment and its audit. The original paper checkpoint remains separate from the six newly fitted networks.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.train_sail_supervised_control --workers 3
python -m scripts.verify_sail_refits
python -m scripts.collect_sail_ranking --workers 3
python -m scripts.evaluate_sail_ranking --workers 3
python -m scripts.sail_peer_closedloop --workers 3
python -m scripts.report_sail_peer
python -m scripts.sail_peer_sensitivity
```

The training comparison pairs initialization, batch order and physical validation criteria across seeds 42–44. The supervised arm omits the combined latent losses. It retains the same physical and subgoal outputs. The pilot on Small Route is reused in the larger comparison.

The full archival sequence below first builds the historical 17-route parent using the initial weather record through December 6. The longer-window step selects 16 routes. The observed selection depends on the exact archived terminal states. The scripts intentionally stop on different counts or histories. They do not silently admit a different replication as the original result. Full simulations require substantial compute and storage.

```bash
python -m scripts.verify_sail_native_coverage
python -m scripts.reconstruct_sail_peer_native
python -m scripts.validate_sail_peer_all17
python -m scripts.run_sail_peer_all17 --workers 8
python -m scripts.verify_sail_peer_extended_environment --output data/marine/all_routes_20261119_20261218/route_audit.json
python -m scripts.prepare_sail_peer_extension
python -m scripts.sail_peer_16_baseline
python -m scripts.run_sail_peer_extension
```

The last runner audits all 13 recorded arrays over each prior weather-limited history. The original run required one isolated repeat. Review any discrepancy before using the separate replay and admission helpers. Never select by passage time. An accepted historical result must match the earlier trace exactly.

The coverage and report scripts use portable interpreter paths in this source release. Regenerated build metadata and reports can have different hashes. Frozen trajectory and input checks still apply. See [limitations](LIMITATIONS.md) for what the comparisons can support.
