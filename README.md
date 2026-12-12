# SAIL-JEPA

SAIL-JEPA is a hierarchical, variational world model for simulated saildrone navigation. The Final controller uses its short-horizon action-conditioned forecast to score rudder and flap commands in a calibrated Fossen 6-DOF NMPC. The common waypoint and tacking guide, solver constraints, chart checks and physical heel trim stay in the deterministic control stack. This repository contains the research implementation and verification tools for the associated manuscript.

## Architecture

### Closed-loop control with I-BOAT

![Closed-loop control with I-BOAT. Stacked weather maps, bathymetry and telemetry feed a variational forecast. A screened quadratic cost augments calibrated NMPC. The I-BOAT inset identifies the wingsail flap and stern rudder.](assets/sail-jepa-closed-loop.png)

The waypoint guide supplies the course. The controller scores candidate actions over 20 seconds, applies the selected rudder and flap for one 5-second step in the Fossen simulator, and uses the resulting observation in the next cycle.

### Inside SAIL-JEPA

![Internal SAIL-JEPA architecture. Four observation encoders feed a 128-dimensional latent state that drives the variational predictor and Physics Prober. The tactical head and training targets are shown in a separate offline branch.](assets/sail-jepa-model.png)

The Physics Prober decodes 13 motion quantities and propagates the forecast uncertainty to those outputs. The hierarchical tactical head supplies training supervision on 10-minute to 6-hour horizons in the evaluated controller.

## Navigation replays

These time-compressed I-BOAT simulations show the GEBCO chart, ordered waypoints, wind, current, sea state, simulated flap angle and applied rudder. The 3D inset follows the logged vessel state. The water surface and wake are illustrative.

### Offshore Final Star

#### Nominal controller comparison

Both controllers reach 16/16 waypoints. Calibrated NMPC takes 128 h 24 min 50 s and Final SAIL-JEPA takes 131 h 16 min 05 s. [MP4 file](assets/replays/offshore-final-star-nominal.mp4)

https://github.com/user-attachments/assets/ce34edbc-ca96-4434-adae-73d4de0e3f2d

#### Before and after weather fine-tuning

Both earlier standalone SAIL-JEPA checkpoints reach 16/16 waypoints under matched replay conditions. The original checkpoint takes 120 h 53 min 45 s and the fine-tuned checkpoint takes 139 h 22 min 10 s. [MP4 file](assets/replays/offshore-final-star-weather-fine-tuning.mp4)

https://github.com/user-attachments/assets/e6cd0f94-de95-4899-999b-8d518be192fa

### AIS replays

The shared guard uses received contact reports. SAIL-JEPA keeps its neural AIS input masked.

#### Small Route · Synthetic ferry encounter

Both controllers pass the synthetic ferry and reach 2/2 waypoints in 35 min 55 s. Minimum center separations are 76.42 m for calibrated NMPC and 76.49 m for SAIL-JEPA. [MP4 file](assets/replays/small-route-ais-ferry.mp4)

https://github.com/user-attachments/assets/2ab35695-0590-48f0-b53f-9fac6ef2cfc5

#### Otranto Survey · Synthetic crossing traffic

Both controllers reach 1/12 waypoints. At 155 s the shared AIS guard stops both simulations because no candidate command passes the screen. [MP4 file](assets/replays/otranto-ais-crossing.mp4)

https://github.com/user-attachments/assets/e0393e3e-d53f-4828-84b4-b52983463464

<details>
<summary>More replays · Naples fine-tuning and Costiera ablation</summary>

#### Naples 8.8 NM · Weather fine-tuning

Both earlier standalone checkpoints reach 4/4 waypoints. Fine-tuning reduces the simulated time from 20 h 54 min 05 s to 15 h 32 min 25 s. [MP4 file](assets/replays/naples-8-8-nm-weather-fine-tuning.mp4)

https://github.com/user-attachments/assets/8398c5b8-2d7a-4cc9-876f-7f78b805022e

#### Costiera · Learned-cost ablation

In weaker, rotated wind, the cost-off run stops at 6 h 49 min 05 s with 0/2 waypoints. The cost-on run reaches 2/2 in 12 h 44 min 35 s. [MP4 file](assets/replays/costiera-learned-cost-ablation.mp4)

https://github.com/user-attachments/assets/4513c3c9-7a31-4da5-876e-6e9cf6eff8aa

</details>

[Video checksums](assets/replays/SHA256SUMS.txt)

## Verify the published results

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
