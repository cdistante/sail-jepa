# SAIL-JEPA v1 in the control loop

**Research question.** When two admissible sailing commands have similar physical cost, can a latent motion forecast usefully change their order? The study measures forecast accuracy, command ranking and subsequent navigation separately.

## One decision aboard the simulated vessel

1. The guide selects a course and tack from the route, chart, wind and sailing polar. The calibrated six-degree-of-freedom Fossen predictor evaluates a local grid of reachable rudder and wingsail-flap angles. Depth, coverage, attitude and actuator checks restrict the candidates.
2. A causal multimodal encoder combines 16 samples over 75 s with local environmental and bathymetric grids. Training also supports traffic inputs. AIS is masked in the main route comparisons. The separate synthetic traffic replays use a shared deterministic guard.
3. For each screened command, a recurrent model predicts latent motion through four 5 s intervals. A jointly trained physical decoder maps these predictions to motion quantities. The original controller can include predicted dispersion in the score. Both learned arms of the matched comparison use only forecast means.
4. A local quadratic converts these scores into a [bounded change to the NMPC objective](MATHEMATICAL_INTERFACE.md). On a rejected fit the physical controller retains control. A guard may also request recovery or stop the mission when no candidate passes.
5. The accepted action is executed for 5 s, and the plant response becomes part of the next observation. The simulated plant can differ from the internal predictor. The simulator checks depth at integration substeps. An ordered waypoint counts only within 40 m at a control endpoint.

## What learns

The 128-dimensional representation has a short action-conditioned variational prediction branch and a longer route-conditioned branch. Future embeddings come from moving-average targets during training. The longer branch supplies auxiliary targets at scales of 10 minutes to 6 hours. It does not choose the tack in v1. Network weights stay fixed during a mission. The physical guide, solver and optional post-solve heel trim are distinct components.

## Source map

| Component | Module |
|---|---|
| Observation preparation and latent training | [Data](../world/sail_jepa_data.py), [model](../world/sail_jepa.py) |
| Screened grid, quadratic projection and solver | [Local fit](../world/sail_jepa_nmpc_revised.py), [final policy](../world/sail_jepa_nmpc_final.py) |
| Executed motion and mismatch | [Plant](../world/fossen_6dof.py), [perturbations](../world/plant_mismatch.py) |
| Matched training and ranking | [Refits](../scripts/train_sail_supervised_control.py), [same-state branches](../scripts/collect_sail_ranking.py), [ranking](../scripts/evaluate_sail_ranking.py) |
| Controlled navigation tests | [Run design](../scripts/sail_peer_all17.py), [longer weather record](../scripts/report_sail_peer_extension.py) |

See [experiment definitions and commands](MATCHED_BENCHMARKS.md) and [limits of inference](LIMITATIONS.md). Experimental v2 introduces additional sensors, residual targets and optional advice. It was evaluated separately.
