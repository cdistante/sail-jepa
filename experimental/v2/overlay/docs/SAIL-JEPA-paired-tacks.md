# Paired tactical guidance for SAIL-JEPA v2

The frozen main pilots showed no changes of tack from a single predicted subgoal. This addendum asks a narrower question. Does comparing two heading-conditioned continuations help the shared guide decide when to switch? The existing 180 trials and the separate v1 comparisons stay unchanged.

## Information boundary

Each tactical pair starts from the same historical state as one of the 1,560 v2 histories. A replay checks the original state fingerprint. The two requested headings have equal and opposite angles to archived wind, drawn from a balanced 50° to 150° grid. A nominal 3 by 3 shooting controller tracks each heading for 600 seconds. It gets measured motion and the public issue-time field held fixed. Only the simulated plant has access to hidden wave phase and the assigned mismatch. The labels are the two realized displacements after 90, 300 and 600 seconds. Requested headings can differ from realized headings, especially during a turn. Both branches must meet depth, attitude and validity checks. The protocol keeps unfavorable progress and failed turns in the sample.

Separate heads use a frozen seed-42 SAIL-JEPA encoder, a matched supervised encoder or directional features alone. The three heads have the same architecture and training order. They regress velocity relative to the archived surface current. Branch differences and pairwise progress ordering enter the training objective. All scales are fitted on training data. Validation selects the epoch and gives the fraction of correct decisions among pairs with an absolute 600 s progress gap of at least 24 m. This fraction is held constant for each head. It is an empirical thresholding weight, not a per-decision probability. The feature-only arm tests the role of the representation in forecasting. It does not navigate.

## Decision rule

The original polar guide selects the feasible headings. It retains mandatory recovery, dwell, chart, corridor and velocity checks. At an eligible decision, let g be the north/east vector to the target, c the signed cross-track offset, n the unit normal to the leg and w its allowed half-width. For each candidate heading h, let d(h,k) denote its predicted displacement at k seconds. The paired score in metres is

    U(h) = ‖g‖ − ‖g − d(h,600)‖
           − 0.5 mean_k max(0, |c + n · d(h,k)| − 0.8 w)

The controller needs at least 30 separated validation pairs and 70% agreement. It can switch only if the validation weight times the advantage of the second heading reaches 24 m. The projected alternative must advance toward the target and remain inside the corridor for the 90 s dwell. The predicted path is linearly interpolated every 5 s and screened alongside the original polar ray. Executed depth is checked at 20 Hz. These discrete checks provide no guarantee for continuous paths or physical deployment.

## Scope of the navigation comparison

All five arms start at 02:30 UTC on 7, 12 and 18 December under nominal, reduced and rotated wind, and increased drag conditions. A controller stops on reaching the first target of Offshore Final Star within 40 m at a five-second endpoint, or at the six-hour limit. These dates follow all model fitting and selection. The separate wave forecast experiment previously used different histories on those days. These are exploratory simulations on a familiar test route. Operational reception times for historical bulletins remain unavailable.

The reference is phase-blind calibrated NMPC. Both learned families share the same 20-minute slow context, grid projection, solver and environmental inputs. The paired option affects only the tactical recommendation. The controller checks, update delay and physical-command bounds remain common. The direct harmonic correction, physical flap trim and AIS are off. The paired predictor was trained on symmetric heading pairs using a simpler heading tracker under frozen forcing. Deployment uses the actual eligible polar pair, potentially asymmetric, a full nonlinear solver and subsequently updated weather. Those differences limit transfer.

Use joint arrivals for elapsed times. Compare roll over the shortest common observed duration per condition. A separate within-family comparison holds the other settings constant and records the first accepted recommendation. The verifier checks the identical prefix before that decision, causal input timestamps, the 20 s delay, actuator limits, bounded positive-semidefinite cost, command timing, projected utility, ordered arrivals and 20 Hz heel integrals.

## Reproduction

This is an add-on to the archived v2 project overlay. Keep the original study, base project, compiled simulation kernels, GPX snapshots and archives available as described in the main v2 documentation. The original source receipts include some absolute paths. For a fresh replication, retain the input study and place the add-on source and its design file in a clean checkout with no previous tack-pair outputs. The generator and fit refuse to overwrite the recorded experiments.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=python
T=runs/sail-v2-20261219/tack-pairs
"$PY" -m unittest discover -s tests -p 'test_paired_tack*.py' -v
"$PY" -m scripts.prepare_tack_pairs --workers 3
"$PY" -m scripts.fit_tack_pairs --stage fit
"$PY" -m scripts.fit_tack_pairs --stage evaluate
"$PY" -m scripts.pilot_tack_pairs --workers 3
"$PY" -m scripts.audit_tack_pairs
python3 scripts/render_tack_pairs.py "$T"
```

Rendering uses NumPy, ReportLab and DejaVu fonts. The first-leg protocol is in `design.json`. Inspect `fit/held_out.md` for the forecast test, `navigation/episodes.csv` for every navigation result and `navigation/pairs.csv` for the within-family changes. All differences in the last file use the paired variant minus its corresponding control. The final row-level traces contain the measured states, public field ages, both proposed paths when scored, actual commands, adaptation counters and native roll samples.
