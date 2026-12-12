# SAIL-JEPA

SAIL-JEPA is a hierarchical, variational world model for simulated saildrone navigation. The Final controller uses its short-horizon action-conditioned forecast to score rudder and flap commands in a calibrated Fossen 6-DOF NMPC. The common waypoint and tacking guide, solver constraints, chart checks and physical heel trim stay in the deterministic control stack. This repository contains the research implementation and verification tools for the associated manuscript.

## Architecture

### Closed-loop control with I-BOAT

![Closed-loop control with I-BOAT. Stacked weather maps, bathymetry and telemetry feed a variational forecast. A screened quadratic cost augments calibrated NMPC. The I-BOAT inset identifies the wingsail flap and stern rudder.](assets/sail-jepa-closed-loop.png)

The waypoint guide supplies the course. The controller scores candidate actions over 20 seconds, applies the selected rudder and flap for one 5-second step in the Fossen simulator, and uses the resulting observation in the next cycle.

### Inside SAIL-JEPA

![Internal SAIL-JEPA architecture. Four observation encoders feed a 128-dimensional latent state that drives the variational predictor and Physics Prober. The tactical head and training targets are shown in a separate offline branch.](assets/sail-jepa-model.png)

The Physics Prober decodes 13 motion quantities and propagates the forecast uncertainty to those outputs. The hierarchical tactical head supplies training supervision on 10-minute to 6-hour horizons in the evaluated controller.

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
