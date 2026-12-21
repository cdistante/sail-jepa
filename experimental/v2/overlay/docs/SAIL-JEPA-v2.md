# SAIL-JEPA v2 | Causal residual control experiment

This is a research implementation for the Fossen simulator. The original controller, manuscript experiments, GPX snapshots and 16-route replay queue remain separate. Use the paired v2 physical arm for comparison. It has no access to the true wave phase. The old point predictor and the v2 physical baseline have different information sets.

## One decision at time t

1. Sample each archived product at its last native validity time no later than t. Hold each product separately. The available archive cannot verify when each marine bulletin was issued or received. A vessel would also need a receipt-time check. Do not treat hindcast validity as proof of availability aboard.
2. Build a 16-row, 24-channel history at 5 s spacing. Collect 150 IMU rows at 10 Hz with 100 ms delivery delay. Use a backward difference of downward speed to simulate gravity-compensated vertical acceleration. Roll, pitch, acceleration and body rates have independent synthetic noise. The 5 s observations use idealized motion proxies including surge and sway. Estimating both velocities from real instruments remains an open problem.
3. At the 75 s warm-up boundary, fuse the telemetry, high-rate causal CNN and two 9 by 9 map encodings into a 64-dimensional latent state. The weather grid spacing is 5 km. The terrain spacing is 250 m. AIS is marked unavailable in this experiment. No future maps, true plant coefficients, hidden wave phase, vertical position or vertical speed enter the predictor. Simulator truth is used to synthesize measurements, evaluate safety and define offline labels.
4. Predict displacement, final heading and speed at a validated 300, 600 or 900 s horizon. The label is a fixed-bearing continuation with locally frozen forcing. It teaches the response to that policy. It does not identify an optimal tack. Select the horizon with the largest validation fraction of displacement bearings within 45°, counting only groups with at least 10 m of true displacement, and require at least ten such groups. The empirical hit rate is a gate, not a calibrated probability. The guide may prefer the second of its two eligible headings only during an established tack or gybe, away from recovery, dwell, boundaries and waypoint approach. The 500 m clearance and waypoint checks, depth, polar VMG, corridor, ray and chart checks still apply.
5. The common calibrated Fossen model predicts four 5 s stages per candidate, with zero oscillatory excitation and retained bulk wave drag. It ignores simulator phase, heave and vertical speed. The 3 by 3 grid uses reachable rudder and flap intervals, normalized independently. Near shallow water or shore it is narrowed around the screened physical command. During recovery the physical arm retains control.
6. Apply action-conditioned FiLM to each recurrent stage. The probe emits standardized residuals relative to the nominal trajectory, with separate physical uncertainty scales. The full forecast equals the nominal physical path plus this residual. The learned score correction is the change in the motion terms of the physical objective plus a learned critic. Effort and slew cancel for the same command. Only the correction is fitted to the grid. The physical objective is added exactly once.
7. Project the learned quadratic Hessian to the positive semidefinite cone, constrain the coefficient L1 norm to 0.12, then check the centered fit RMSE after scaling against 0.02. Require six independent safe basis rows. The primary projection centres the nine values and saturates each with a hyperbolic tangent. A separate exploratory projection uses a single positive gain for the whole grid and its fitted coefficients, chosen from the magnitude and norm limits alone. This preserves the relative spacing of inputs to the fit. Both use the same physical optimizer, best feasible grid warm start, 20-iteration IPOPT budget and verified fallback. A convex correction does not make the complete nonlinear problem convex. No stability or collision-avoidance theorem follows.
8. Execute the chosen action. Only then assimilate telemetry already available at t for the prediction issued at t minus 20 s. The first possible model-based command is at 75 s. The first mature update is at 95 s and can affect the decision at 100 s. Check all four executed commands against the issued held plan. On mismatch, replay the executed sequence using only the frozen issue-time inputs. Count replay updates separately from matched forecasts. This is causal online system identification, not a prospective score for a command sequence unknown at issue time.

The slow context is a bounded exponential estimate of observable signed residuals with a 1,200 s time constant. It resets for every mission. Missing measurements, large innovations, missing cycles and repeated degradation trigger rejection or rollback. The network weights and normalization remain frozen. This is a context adaptation method inspired by test-time learning, not an implementation of gradient-based AdaJEPA. An action-independent shift cancels from linear progress and heading differences after centering. Only nonlinear cross-track and roll penalties transmit this context into relative action scores. More updates alone cannot establish an improvement.

## Experimental design

- The main training set consists of 20 independent histories per route and day over five training routes and twelve days. Each history has nine 20 s branched actions and 36 comparisons. Training samples continuous combined perturbations in drag, roll stability, wing lift and wind. Validation and test use different fixed perturbation tuples. Historical command-ranking cases are excluded by exact state fingerprint.
- Offshore Validation Star supplies 180 validation groups. Offshore Final Star supplies 180 test groups on 26 November, 1 December and 6 December 2026. Within each date, the relationship between assigned horizon and scenario rotates across dates. Comparisons across these slices are descriptive. A second chronological fit uses only 19–23 November for training and 24 November for selection. It reuses the same final test groups.
- Paired seeds 42, 43 and 44 share the same initialization and group order within each JEPA versus supervised comparison. Both arms include the same residual head, IMU, FiLM, ranking, contrast and tactical supervision. The supervised arm omits the variational target, EMA alignment and latent regularization losses. Four one-seed variants remove IMU, FiLM, residual modeling, or the ranking bundle. The ranking bundle includes critic, branch contrast and Bradley–Terry loss. The absolute-state variant also changes physical features and output scales.
- Normalize with training data only. Train for 48 epochs and select by validation RMSE in training residual units plus half the pairwise disagreement rate. The training integrity check reads test shapes, finiteness and fingerprints. Neither training nor model selection uses test performance.
- Closed-loop pilots use seed 42, three dates and three scenarios with common guidance, solver and environmental fields. Only the fifth arm enables tactical changes. The five arms are physical, supervised, JEPA, JEPA with slow context, and JEPA with context and tactical advice. Physical heel trim and AIS are off for every arm. Each route uses a 3,600 s cap. Offshore Final Star is a first-hour test only. The native fields do not change validity timestamp inside these windows. The pilots test spatial variation and conditions across dates, not anticipation of future weather fronts.
- A waypoint counts only in sequence within 40 m at a 5 s endpoint. Use time comparisons only on jointly completed cases. Compare roll over the common observed prefix in each group, integrating piecewise-linear heel at 20 Hz. Timing is desktop controller plus sensor-buffer and adaptation work. It excludes environment lookup, plant propagation, initialization and real I/O.

## Reproduce from the project root

Use the repository Python environment, frozen route snapshot, precompiled calibrated CasADi kernels and the original marine archive through 6 December 2026. Choose a fresh output directory for an independent replication. The recorded GPU fits used a single RTX 3090. CPU training is supported. Small floating-point differences can alter long closed-loop trajectories.

The original route snapshot and protocol live under `runs/sail-jepa-final-20261210/missions/nominal`. Regenerating the data requires `runs/sail-peer-20261215/cases/cases.pt` and `cases.json` in the same folder to exclude the 408 previous states. The additional weather test uses `scripts/sail_peer_extended_replay.py` and the marine archive through 18 December. These dependencies remain in the base project. Some original source receipts record absolute file names. Keep these records unchanged and use a new study directory for replication on another machine.

The GitHub checkout supplies source files only. Run these commands after installing the v2 overlay in a disposable checkout. The named earlier inputs remain external.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=python
R=runs/sail-v2-20261219/study
"$PY" -m unittest discover -s tests -p 'test_sail*v2*.py' -v
"$PY" -m scripts.prepare_sail_v2 --out "$R/data" --train-per-cell 20 --held-per-date 60 --workers 2 --seed 421219
"$PY" -m scripts.train_sail_v2 --root "$R" --device cuda --epochs 48 --batch-size 48
"$PY" -m scripts.train_sail_v2 --root "$R/forward" --forward-from "$R" --device cuda --epochs 48 --batch-size 48
"$PY" -m scripts.compare_sail_v2_projection --root "$R" validation
for F in "$R" "$R/forward"
do
    "$PY" -m scripts.evaluate_sail_v2 --root "$F"
    "$PY" -m scripts.diagnose_sail_v2 --root "$F"
    "$PY" -m scripts.compare_sail_v2_projection --root "$F" test
done
"$PY" -m scripts.pilot_sail_v2 --root "$R" --workers 2
"$PY" -m scripts.pilot_sail_v2 --root "$R" --workers 2 --offshore
"$PY" -m scripts.compare_sail_v2_projection --root "$R" --workers 2 small
"$PY" -m scripts.compare_sail_v2_projection --root "$R" --workers 2 offshore
for P in pilot pilot-offshore scaled scaled-offshore
do
    "$PY" -m scripts.audit_sail_v2_pilot --pilot "$R/$P"
done
```

The scaled study was motivated by frequent fit vetoes in early primary pilot logs. Its gain was checked on validation data. The same test cases are reused, so this is exploratory evidence. The two projections are independent simulation runs with a process-local override in the exploratory runner. Use that runner in separate processes only. No overrides are installed by the default controller.

The full controller with a shared gain advanced 72.9 m more than physical NMPC on average in the first hour offshore. The mean paired differences were effectively zero on 26 November, +243.9 m on 1 December and −25.3 m on 6 December. All tactical proposals on Small Route were vetoed before scoring the alternative. In the shared-gain offshore arm, 1,836 of 6,345 proposals reached the final improvement test and none passed. The learned subgoal can influence a tack within the existing corridor. It cannot change the safety boundaries. The training label describes one heading-hold continuation and gives no direct comparison of outcomes on opposite tacks.

## Code map

| Path | Responsibility |
|---|---|
| `world/sail_jepa_v2.py` | Neural architecture, action pairs, EMA training and physical score |
| `world/sail_v2_online.py` | Delayed IMU, bounded context, rollback and tactical checks |
| `world/sail_v2_nmpc.py` | Phase-blind solver interface, issue-time snapshots and post-action commit |
| `world/sail_v2_scaled.py` | Separate shared-gain projection |
| `scripts/sail_v2_data.py` | Observation boundary and calibrated phase-blind prediction |
| `scripts/prepare_sail_v2.py` | GPX histories, randomized plants and branched labels |
| `scripts/train_sail_v2.py` | Split checks, paired training and checkpoint receipts |
| `scripts/evaluate_sail_v2.py` | Held-out forecast and command-ranking measures |
| `scripts/diagnose_sail_v2.py` | Analytic limits on grid changes and paired conditional intervals |
| `scripts/pilot_sail_v2.py` | Closed-loop runs, raw traces and resumption |
| `scripts/compare_sail_v2_projection.py` | Paired projection sensitivity with fixed weights |
| `scripts/audit_sail_v2_pilot.py` | Independent waypoint, roll, command and causality checks |

## Independent check of the wave signal

The primary result prompted a post hoc question. Can a linear observer recover the current single-wave phase from the IMU and from each frozen representation? The diagnostic in `scripts/probe_sail_v2_phase.py` reproduces the initial state by fingerprint. Phase is a ridge-regression label for this diagnostic only. It never enters the navigation networks, independent motion readouts or the online controller.

The follow-up module `world/sail_v2_wave.py` avoids passing all motion information through the bottleneck. It estimates two harmonic coefficients from delayed vertical acceleration, the four most recent GNSS fixes, and the available wave period and direction. It transports those coefficients using each candidate's predicted displacement and heading. A small ridge readout corrects only heave, roll and pitch. Its 12 features use deep-water dispersion for a single dominant component. All feature scales and weights are fitted on the original training groups with a fixed penalty of one. The seven fits cover the physical predictor and three seeds each of JEPA and supervised learning.

The 12 subsequent days (7–18 December 2026) are a new weather holdout on the same Offshore Final Star GPX. All 360 histories and 3,240 branches follow the original train, validation and test dates. They were scored after the readout was frozen. This additional experiment tests forecast accuracy and discrete grid ordering only. The new readout never steered the closed-loop pilots. The original controller objective contains only roll of the three corrected channels. Small changes in predicted roll need not change the selected command.

For an independent rerun, use the same fresh study directory as above with the additional extended archive mounted.

```bash
"$PY" -m scripts.probe_sail_v2_phase --study "$R" --workers 2
"$PY" -m scripts.evaluate_sail_v2_wave --root "$R" fit
"$PY" -m scripts.prepare_sail_v2_future --study "$R" --workers 2
"$PY" -m scripts.evaluate_sail_v2_wave --root "$R" test
"$PY" -m scripts.audit_sail_v2_wave --root "$R"
"$PY" -m scripts.summarize_sail_v2 --root "$R"
```

## Interpreting the original full-study archive (external)

The archive is an overlay for the original project. Its SHA-256 manifest covers the supplied files. It does not redistribute the upstream marine archive, the pre-existing source tree or the compiled solver dependencies.

- `study/evaluation/report.md` gives the main 20 s results, paired seed contrasts, correct tie handling and 5–15 minute displacement forecasts.
- `study/forward/evaluation/report.md` gives the same check under strict chronology with fewer training days. `study/evaluation/opportunities.json` contains the paired conditional intervals and the upper bound derived from the coefficient budget.
- `study/comparison.csv` and `study/comparison.json` combine the two projections over common exposure windows. The two physical traces have to be identical in all 18 paired conditions. The 180 episodes include these repeated controls. They are not independent voyages.
- `study/pilot`, `study/pilot-offshore`, `study/scaled` and `study/scaled-offshore` each contain 45 traces and a separate audit. Use the independent verifier after recording all episodes in a folder. The 5 s logs preserve each interval's minimum depth. Only the heel series is retained at 20 Hz.
- `study/evaluation/phase_probe.md` describes the retrospective encoder diagnosis. `study/wave-readout/report.md` and `study/wave-readout/paired_days.csv` describe the additional 12-day weather check. `study/wave-readout/audit.json` counts changes to the grid winner and the complete ordering separately.

The fixed-study rendering script contains text that describes this particular experiment. Review its narrative before reusing it for any other dataset or protocol.
