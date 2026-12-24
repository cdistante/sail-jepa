# SAIL-JEPA

**Bounded latent cost augmentation for nonlinear predictive control of autonomous sailboats under plant mismatch**

[**Read the preprint**](https://arxiv.org/abs/2612.39384) · [PDF](https://arxiv.org/pdf/2612.39384) · [Cite this work](#citation) · [Costiera ablation](#costiera--learned-cost-ablation) · [Costiera S5](#costiera-s5) · [Taranto nominal](#taranto-nominal)

## SAIL-JEPA in 60 seconds

See how the controller ranks maneuvers, then follow I-BOAT in three simulations. At **00:16**, the Costiera runs diverge. At **00:30**, both controllers navigate Taranto’s 12 waypoints. At **00:41**, a shared safety filter handles a synthetic AIS ferry crossing.

https://github.com/user-attachments/assets/bf79b830-3b7b-4ee5-b8d4-6473b216eabe

[Original MP4](assets/replays/sail-jepa-overview.mp4) · [Time-coded video description](assets/replays/sail-jepa-overview.txt) · [Full navigation replays](#navigation-replays)

If you use SAIL-JEPA, its code or its benchmarks in your research, please cite [Distante (2026), arXiv:2612.39384](https://doi.org/10.48550/arXiv.2612.39384).

Can a motion forecast change a sailing decision when two physically admissible commands have very similar costs? SAIL-JEPA v1 predicts the effect of rudder and wingsail flap angles, then converts the forecast scores into a local correction to the NMPC objective. The physical model still computes trajectories and constraints. The simulated I-BOAT applies one command for 5 seconds and replans from the resulting observations.

[Code release v1.1-paper](https://github.com/cdistante/sail-jepa/releases/tag/v1.1-paper) · [Data and reports on Zenodo](https://doi.org/10.5281/zenodo.25504831) · [Matched benchmarks](docs/MATCHED_BENCHMARKS.md) · [Limitations](docs/LIMITATIONS.md) · [Navigation replays](#navigation-replays)

**Scope.** The paper evaluates v1 in six-degree-of-freedom simulation. The [experimental v2 overlay](experimental/v2/) and its [pre-release](https://github.com/cdistante/sail-jepa/releases/tag/v2.0-experimental) are separate from the paper implementation. Supplement S6 covers forecasts and limited pilots. The study has no sea-trial data.

## Architecture

### Closed-loop control with I-BOAT

![Closed-loop control with I-BOAT. Stacked weather maps, bathymetry and telemetry feed a variational forecast. A screened quadratic cost augments calibrated NMPC. The I-BOAT inset identifies the wingsail flap and stern rudder.](assets/sail-jepa-closed-loop.png)

The waypoint guide supplies the course. The controller scores candidate actions over 20 seconds, applies the selected rudder and flap for one 5-second step in the Fossen simulator, and uses the resulting observation in the next cycle.

### Inside SAIL-JEPA

![Internal SAIL-JEPA architecture. Four observation encoders feed a 128-dimensional latent state that drives the variational predictor and Physics Prober. The tactical head and training targets are shown in a separate offline branch.](assets/sail-jepa-model.png)

The Physics Prober decodes 13 motion quantities and propagates the forecast uncertainty to those outputs. The hierarchical tactical head supplies training supervision on 10-minute to 6-hour horizons in the evaluated controller.

## From prediction to control

The controller fits a local quadratic in independently normalized actuator coordinates. It projects the curvature onto the positive semidefinite cone and caps the coefficient norm. On the screened box the learned term can change a pairwise cost difference by at most **0.24**. This gives a test for whether the correction could reverse a physical preference at a particular decision. It does not guarantee closed-loop stability or make the entire nonlinear problem convex.

[Architecture](docs/ARCHITECTURE.md) · [Derivation and solver interface](docs/MATHEMATICAL_INTERFACE.md) · [Reproduce the five figures](figures/README.md)

![Costiera at 75 seconds. The physical cost, local affine correction and their sum explain why the preferred rudder angle changed.](figures/cost-landscape.png)

On Costiera in weaker, rotated wind, the physical cost preferred a rudder angle of 4.31°. The added term moved the solution to 4.98°. The ablation with the correction enabled reached both targets. The zero-correction run stopped with no feasible grid command. The first change illustrates how the objective acts. Later decisions also contributed to the arrival.

## Evidence for v1

| Experiment | Observation | Interpretation |
| --- | --- | --- |
| [340 complete-system runs](benchmarks/plant_mismatch_340/) | 168/170 v1 arrivals and 166/170 calibrated NMPC arrivals | Solver policy and physical heel trim also differed. |
| [68 factorial cells](benchmarks/factorial_ablation/) | One coastal route recovered with the correction | Cost and trim switches were varied separately. The two trim settings repeat the same recovery. |
| [408 common states](benchmarks/command_ranking/) | Pairwise agreement was 95.72% for physics and 94.01% for the original correction | The matched JEPA refits outscored supervised refits, but matching correction ranges reduced the gap to 0.41 percentage points. |
| [1,120 matched executions](benchmarks/matched_control_1120/) | 16 routes with three paired training seeds and one physical reference per case | The table below reports the 1,008 runs on held-out departure dates. The other 112 overlap training. |

| Objective | Completed | Ordered waypoints | Passage hours | Roll RMS |
| --- | ---: | ---: | ---: | ---: |
| Physical reference | 124/144 | 973/1,080 | 2,851.82 | 3.569° |
| SAIL-JEPA v1 refit | 366/432 | 2,901/3,240 | 2,839.67 | 3.561° |
| Supervised refit | 362/432 | 2,835/3,240 | 2,845.41 | 3.560° |

The reference uses the same screening and solver with the learned coefficients zeroed. Trim and AIS are off. Times sum seed averages over the 117 cases where all seven runs finished. Roll uses common intervals at 0.05 s resolution, including incomplete missions. Corfu North was excluded after the historical study began. It remains in the 17-route studies.

![Prediction, command ranking, matched score ranges and closed-loop completion on their respective evaluation sets.](figures/prediction-control.png)

**Route sensitivity.** The JEPA refit took 0.43% less time than the physical reference across shared arrivals, while the reference finished a larger fraction of missions. Restricting the comparison to ten routes outside fitting and checkpoint selection left 72 joint arrivals. JEPA then took 0.61% longer than physics and 1.35% less time than supervision. This post hoc split does not establish geographic independence.

<details>
<summary>Route outcomes, geographic split and leave-one-route-out sensitivity</summary>

![Route outcomes by launch date and condition. Gray cells give completion counts when at least one member stopped.](figures/route-heatmap.png)

![Completion and passage times split by route use during fitting and model selection.](figures/geographic-transfer.png)

![The signs of both pooled time contrasts depend on which routes are included.](figures/route-sensitivity.png)

</details>

## Experimental v2

The optional [v2 implementation](experimental/v2/) adds 10 Hz inertial history, residual prediction over a phase-blind physical baseline, command-conditioned features, paired ranking and delayed context updates. The direct inertial readout reduced heave and pitch errors on twelve later days in an open-loop experiment. It did not steer the navigation pilots. A single high-drag case accounted for the apparent first-leg time gain. There is no 16-route v2 comparison. Use the [frozen v1 tree](https://github.com/cdistante/sail-jepa/tree/v1.1-paper) to reproduce the paper protocol.

## Numerical verification and sensitivity

[Plant verification](verification/fossen/) · [Statistical checks](verification/matched/) · [Figure scripts](verification/figures/) · [Supplement S7](https://doi.org/10.5281/zenodo.25504831)

![Six-degree-of-freedom numerical checks for sailing equilibria, free roll and step refinement](verification/fossen/fossen-checks.png)

The nominal plant retained 66 steady sailing equilibria on two tacks. The free roll period approached 2.485 s as the integration step decreased, close to the 2.487 s linear damped period. At the mission step of 50 ms the four forced maneuvers differed from the 3.125 ms numerical reference by 18.8 mm horizontally and 5.2 mm in heave (RMS). These tests characterize the simulator. The vessel coefficients still require experimental identification.

| Diagnostic | Result | Interpretation |
|---|---|---|
| Original v1 grid ranking | 379 reversals in 14,688 pairs, with 64 corrections and 315 degradations | The realized 20 s loss uses the physical objective. Only 22 winning commands changed. |
| Matched passage time against physics | −0.43%, route resampling range −1.65% to +0.81% | Conditioning on 117 joint completions does not establish a general time gain. |
| Route overlap | Four of ten plans outside fitting and selection repeat exact training prefixes | After removing them, 42 jointly completed cases remain and JEPA took 0.62% longer than physics. |
| Host timing | 31 of 30,185,036 guidance and decision intervals exceeded 5 s | These occurred in the three-date comparison. The earlier 340 runs had no such overruns. |

Matched runs share the same branch rules. An accepted fit uses a 20-iteration limit, including the zero-correction reference. The physical solver can use 40 iterations during warm-up, recovery, failed fits or adaptive reference generation. Acceptance frequencies differ among models. The v1 packet uses ideal simulated heave and vertical velocity. Physical prediction also receives simulated wave phase. The neural map uses the last valid epoch, while archived point forcing is temporally interpolated.

## Navigation replays

These time-compressed I-BOAT simulations show recorded tracks and ordered waypoints over GEBCO bathymetry. Costiera S5 synchronizes seven runs per departure. The other replays also show wind, current, sea state, flap and rudder. Their 3D insets follow the simulated vessel state. The water surface and wake are illustrative.

### Costiera · Learned-cost ablation

**What changes when only the learned cost is switched on?** Both runs use the same weak, rotated wind, guidance, solver and forecast checks. The cost-off arm zeros the fitted coefficients. Physical trim never activates in either run.

- **00:01.5** in the video corresponds to 75 s of sailing. From the same state, the two runs select rudder angles of 4.31° and 4.98°. [See the cost surfaces](figures/cost-landscape.png).
- **00:11.4** shows the cost-off run stopping with no feasible grid command after 6 h 49 min 05 s, with 0/2 waypoints. The cost-on run continues and reaches 2/2 in 12 h 44 min 35 s.

The correction enabled a recovery on this departure. The stopped run has no passage time to compare. [MP4 file](assets/replays/costiera-learned-cost-ablation.mp4)

https://github.com/user-attachments/assets/4513c3c9-7a31-4da5-876e-6e9cf6eff8aa

### Costiera S5

**Does the recovery carry over to other departure dates?** This separate study compares the physical NMPC objective with three SAIL-JEPA refits and three supervised refits. All seven runs per date share the same guidance, solver policy and wind perturbation (−20% speed, −15° direction). Physical trim and AIS are off. Each panel shows the runs on the same simulated clock.

| Video time | Departure in 2026 | Physical NMPC | SAIL-JEPA | Supervised |
| --- | --- | ---: | ---: | ---: |
| 00:00 | 26 November | 1/1 | 3/3 | 3/3 |
| 00:11 | 1 December | 0/1 | 0/3 | 0/3 |
| 00:22 | 6 December | 1/1 | 2/3 | 3/3 |

Counts show runs reaching both waypoints. On 1 December all seven reached the 24-hour limit before the first target. On 6 December the SAIL-JEPA refit trained with seed 42 stopped after the first target when no feasible grid command remained. [Matched study](docs/MATCHED_BENCHMARKS.md) · [S5 data](https://doi.org/10.5281/zenodo.25504831) · [MP4 file](assets/replays/costiera-s5-matched.mp4)

https://github.com/user-attachments/assets/a800d9fa-f27c-4fea-951e-f3bdb7ced831

### Taranto nominal

Both systems reach **12/12 waypoints**. Final SAIL-JEPA finishes in **21 h 04 min 55 s** and calibrated NMPC in **22 h 08 min 10 s**. The passage is 1 h 03 min 15 s shorter (4.76%) with SAIL-JEPA. The comparison includes differences in solver policy and physical trim as well as the learned cost. The next replay shows a route where calibrated NMPC finishes first. [MP4 file](assets/replays/taranto-nominal.mp4)

https://github.com/user-attachments/assets/e583eb46-64f9-4603-b00e-893c8fb84846

### Offshore Final Star

#### Nominal controller comparison

Both controllers reach 16/16 waypoints. Calibrated NMPC finishes first in 128 h 24 min 50 s. Final SAIL-JEPA takes 131 h 16 min 05 s. This comparison varies solver policy and trim as well as the learned cost. [MP4 file](assets/replays/offshore-final-star-nominal.mp4)

https://github.com/user-attachments/assets/ce34edbc-ca96-4434-adae-73d4de0e3f2d

### AIS replays

Both controllers use the same deterministic traffic guard. The neural AIS input stays masked. These encounters illustrate how the guard reacts to received reports.

#### Small Route · Synthetic ferry encounter

Watch the encounter zoom around **00:15.6** (156 s simulated). Both controllers pass the synthetic ferry and reach 2/2 waypoints in 35 min 55 s. Minimum center separations are 76.42 m for calibrated NMPC and 76.49 m for SAIL-JEPA. [MP4 file](assets/replays/small-route-ais-ferry.mp4)

https://github.com/user-attachments/assets/2ab35695-0590-48f0-b53f-9fac6ef2cfc5

#### Otranto Survey · Synthetic crossing traffic

Both controllers reach 1/12 waypoints. At 155 s of simulated time the shared AIS guard stops both simulations because no candidate command passes the screen. [MP4 file](assets/replays/otranto-ais-crossing.mp4)

https://github.com/user-attachments/assets/e0393e3e-d53f-4828-84b4-b52983463464

<details>
<summary>Earlier standalone SAIL-JEPA checkpoints · Offshore Final Star and Naples</summary>

These earlier runs show why weather fine-tuning alone did not consistently shorten passages. They predate the v1 cost-augmented NMPC comparison.

#### Before and after weather fine-tuning

On Offshore Final Star, both checkpoints reach 16/16 waypoints under matched replay conditions. The original checkpoint takes 120 h 53 min 45 s and the fine-tuned checkpoint takes 139 h 22 min 10 s. [MP4 file](assets/replays/offshore-final-star-weather-fine-tuning.mp4)

https://github.com/user-attachments/assets/e6cd0f94-de95-4899-999b-8d518be192fa

#### Naples 8.8 NM · Weather fine-tuning

Both earlier standalone checkpoints reach 4/4 waypoints. Fine-tuning reduces the simulated time from 20 h 54 min 05 s to 15 h 32 min 25 s. [MP4 file](assets/replays/naples-8-8-nm-weather-fine-tuning.mp4)

https://github.com/user-attachments/assets/8398c5b8-2d7a-4cc9-876f-7f78b805022e

</details>

[Video checksums](assets/replays/SHA256SUMS.txt)

## Verify the results

The [version 1.2.0 dataset](https://doi.org/10.5281/zenodo.25504831) includes the unchanged S2 ZIP, the S4–S6 archive, the earlier reports and figure data, and the added S7 report and verification data. Data are licensed under CC BY 4.0. Code in this repository is licensed under MIT. Extract `SAIL-JEPA-S4-S6-data.zip` and run the following from the repository root with Python 3.11 or later.

```bash
EXT=/path/to/extracted
python "$EXT/verify.py" "$EXT"
python -m scripts.verify_sail_matched "$EXT" > matched-results.json
```

These checks recompute results from the public tables. A complete simulator replay requires additional archived assets. See the [experiment guide](docs/MATCHED_BENCHMARKS.md).

### Original S2 benchmark

Download and extract Supplement S2, the audited dataset for the 17-route simulation benchmark. Version 1.0.0 is available under CC BY 4.0. [Zenodo DOI 10.5281/zenodo.25133616](https://doi.org/10.5281/zenodo.25133616)

Use Python 3.11 or later and pass the extracted `evidence` directory to the CLI. These commands require no scientific Python dependencies, simulator assets or model checkpoint.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
sail-jepa evidence /path/to/supplement/evidence > evidence-summary.json
```

The command verifies all normalized supplement table hashes and checks the 17-route mission matrix, the weather-minus 2×2 factorial, and the reported ordered waypoint arrivals. It recomputes completion counts, time contrasts on jointly completed routes, and common-clock heel metrics. The raw simulator trace audits are separate and require the archived inputs.

## Run a local implementation check

Install the research dependencies in a dedicated environment. Ubuntu 24.04 with Python 3.12 and the package versions in `requirements-simulation.txt` matches the benchmark environment. The smoke check runs one 5-second Fossen step and executes the short-horizon and tactical SAIL-JEPA heads on a synthetic input using random initial weights.

```bash
python -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-simulation.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 sail-jepa smoke
```

Run the sealed benchmark entry points from a source checkout using the external replay assets and their local manifest. The public source archive contains code and figures. The replay manifest is supplied separately to authorized users of the underlying archive. Use `sail-jepa check-assets --manifest /path/to/local-manifest.json --list` to see its profiles. [Reproduce the experiments](docs/REPRODUCE.md)

## Implementation

| Source | Role |
| --- | --- |
| `world/sail_jepa.py` | Causal multimodal encoder, action-conditioned variational prediction, tactical head and physical readout |
| `world/sail_jepa_data.py` | Sensor histories, spatial weather and chart patches, optional AIS and training splits |
| `world/fossen_6dof.py` | Marine rigid-body dynamics and environmental forcing |
| `world/sail_jepa_nmpc_revised.py` | Chart-screened local forecast grid and bounded quadratic cost |
| `world/sail_jepa_nmpc_final.py` | Final controller, verified solver policy, guarded physical flap trim |
| `scripts/benchmark_sail_jepa_factorial.py` | Paired weather-minus benchmark with learned cost and physical trim switched independently |
| `sailjepa/` | Portable supplement analysis, asset hashing and the synthetic smoke check |

Record the Git commit when reproducing a result. The upstream module names `world`, `scripts`, and `config` are retained for archive compatibility. Use an isolated environment to avoid conflicts with packages of the same name. [Release and licensing notes](docs/RELEASE.md)

## Citation

Cosimo Distante (2026). [*SAIL-JEPA: Bounded Latent Cost Augmentation for Nonlinear Predictive Control of Autonomous Sailboats under Plant Mismatch*](https://arxiv.org/abs/2612.39384). arXiv preprint, cs.RO. [DOI 10.48550/arXiv.2612.39384](https://doi.org/10.48550/arXiv.2612.39384).

Use GitHub’s **Cite this repository** menu or copy the [BibTeX entry](CITATION.bib).

```bibtex
@article{distante2026sailjepa,
  author        = {Distante, Cosimo},
  title         = {{SAIL-JEPA}: Bounded Latent Cost Augmentation for Nonlinear Predictive Control of Autonomous Sailboats under Plant Mismatch},
  journal       = {arXiv preprint arXiv:2612.39384},
  year          = {2026},
  eprint        = {2612.39384},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2612.39384},
  url           = {https://arxiv.org/abs/2612.39384}
}
```

If you reuse the simulation tables, also cite the [Zenodo dataset, version 1.2.0](https://doi.org/10.5281/zenodo.25504831). For reproducible experiments, record the [paper release](https://github.com/cdistante/sail-jepa/releases/tag/v1.1-paper) or the exact commit you used.
