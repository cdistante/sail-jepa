# Reproduce the experiments

Run these commands from the repository root in an isolated source checkout. The original measurements are simulations of the Fossen 6-DOF plant, driven by archived weather, current and wave fields. The model was trained offline on simulated responses. The normalized supplement reproduces table calculations using emitted data. The commands below run or re-audit the simulator when the external archives are available.

## Software environment

The benchmark ran on Ubuntu 24.04 x86-64, Python 3.12.3, PyTorch 2.7.1+cu126, CasADi 3.7.2 and GCC 13.3.0. The mission solver was CPU-based, compiled using `gcc -O3 -fPIC -shared` without `-ffast-math`. The archived compiled libraries carry the original build hashes. A fresh compiler invocation can change those hashes even when the predicted trajectories agree. Choose a new output directory when changing an input or build.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-simulation.txt
python -m pip install --no-deps .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

The CPU PyTorch index is sufficient for the smoke check and CPU simulator execution. The original build versions above are the reference for results quoted in the manuscript.

## Redraw manuscript figures

The source checkout includes the architecture diagram generator and the Corfù figure generator. The latter reads the normalized supplement. Both render vector PDF files with Matplotlib 3.10.7.

```bash
python -m pip install '.[plots]'
python plots/plot_architecture.py --output outputs/figures
python plots/plot_corfu.py --evidence /path/to/supplement/evidence --output outputs/figures
```

## Restore the sealed inputs

Use the local replay manifest supplied with your authorized archive. It lists input files and SHA-256 digests by purpose and is supplied separately from the public code archive. Copy the authorized archive files into the matching paths relative to your source checkout. Supply GPX paths under `current_route/` and `experiments/routes/`, plus the exact frozen route copies under the relevant `runs/…/route_snapshot/` directories. The `environment` profile identifies the required data files. They cover the 19 November–6 December 2026 UTC GFS wind windows, GEBCO bathymetry, coastline, and archived currents and waves. The Taranto replay also uses near-coast current fields. A fresh provider export can differ in grid, interpolation or checksum.

```bash
SAIL_JEPA_REPLAY_MANIFEST=/path/to/local-manifest.json
sail-jepa check-assets --manifest "$SAIL_JEPA_REPLAY_MANIFEST" --list
sail-jepa check-assets --manifest "$SAIL_JEPA_REPLAY_MANIFEST" --profile environment --root "$PWD"
sail-jepa check-assets --manifest "$SAIL_JEPA_REPLAY_MANIFEST" --profile matrix-rerun --root "$PWD"
git rev-parse HEAD
```

The verifier expects a JSON object with `schema_version` set to `1`, `profiles` mapping profile names to objects with a `groups` list, `groups` mapping group names to lists of relative asset paths, and `sha256` mapping each path to its lowercase SHA-256 digest. The supplement analysis and synthetic smoke check run independently of this manifest.

Original emitted protocols preserve absolute input and audit-source paths as well as relative run paths. The verifier accepts replay-root-relative paths, so the file bytes can be checked anywhere. Exact rerunning against the original frozen protocols requires that each absolute path in those protocols resolve to the original bytes, as it did in the experiment filesystem. On a differently located machine, use a mount with matching paths or regenerate the upstream protocols and rerun as a new study. The existing original-audit gates compare both hashes and recorded path identities. Editing the sealed protocols breaks their original provenance.

## Training and solver build

The published run used the warm-start checkpoint and cached teacher episodes recorded in the catalog. Training uses 75 seconds of causal history, short motion predictions at 5-second increments through 30 seconds, and archived tactical targets from 10 minutes through 6 hours. The dated training-star windows cover all 16 legs. Date groups for training, validation and testing are disjoint. The dedicated held-out dates are 26 November, 1 December and 6 December 2026 UTC. The final checkpoint was selected at step 400 of 600 using validation scores.

```bash
sail-jepa check-assets --manifest "$SAIL_JEPA_REPLAY_MANIFEST" --profile training --root "$PWD"
SAIL_JEPA_TRAIN_DIR=outputs/multiday
python -m scripts.prepare_sail_jepa_star_archive_days \
  --output-dir "$SAIL_JEPA_TRAIN_DIR/data" --workers 8
python -m scripts.retrain_sail_jepa_multiday \
  --output-dir "$SAIL_JEPA_TRAIN_DIR" --steps 600 --threads 2
```

Use the `training-cache` profile if reusing the original pre-generated dated windows. Copy the four files under the original `multiday/data/` directory to the new training directory’s `data/` subdirectory before invoking the retrainer. Keep that directory’s `model.pt` absent at launch. The archived teacher batches are PyTorch-serialized research inputs. Use only a trusted archive, verify its hashes before loading it, and keep the original teacher cache at `runs/sail-jepa-20261209/data/`. Use `teacher-traces` with `python -m scripts.train_sail_jepa --help` when rebuilding the base cache from teacher rollouts.

The calibrated graphs can be rebuilt separately using the eight fitted-damping source datasets in the `calibration` profile. The solver build below writes to a new directory and depends on a local GNU compiler. By design, the matrix runner uses the original frozen builds and promoted checkpoint paths for direct replay.

```bash
sail-jepa check-assets --manifest "$SAIL_JEPA_REPLAY_MANIFEST" --profile calibration --root "$PWD"
python - <<'PY'
from pathlib import Path
from world.jepa_dynamics_control import build_calibrated
from world.sail_jepa_nmpc_kernel import build_libraries

compiled = Path('outputs/compiled')
build_calibrated(compiled / 'physical', Path('runs/jepa-dynamics-weather-20261208/data'))
build_libraries(compiled / 'forecast', compiled / 'physical/residual.casadi')
PY
```

## Closed-loop mission matrix

The Final runner uses the 17 frozen routes, common guidance, a 5-second command cycle and a 40-metre ordered waypoint radius. The uncapped benchmark applies the recorded route-specific limits and uses the archived calibrated references where present. For a first execution with authorized frozen assets, use a capped development route.

```bash
python -m scripts.benchmark_sail_jepa_final \
  --output-dir outputs/final-smoke --variants weather_minus \
  --routes 'small route' --max-seconds 200 --workers 2
```

Run all 10 conditions and both controller arms, then independently rederive ordered arrivals and audit the raw traces.

```bash
sail-jepa check-assets --manifest "$SAIL_JEPA_REPLAY_MANIFEST" --profile matrix-rerun --root "$PWD"
python -m scripts.benchmark_sail_jepa_final --output-dir outputs/final-matrix --workers 7
python -m scripts.report_sail_jepa_final --study-dir outputs/final-matrix --no-figures --verify-trace-hashes
```

## Weather-minus factorial

The factorial runs the learned objective and the physical flap trim as two binary switches. Its objective-off treatments preserve forecast evaluation, eligibility, grid screening, solver and safety checks. They zero the six fitted objective coefficients at solver parameter packing, including physical-trim rescoring. Weather-minus perturbs the executed plant’s wind speed by ×0.8 and wind-from bearing by −15°. Forecast wind, archived waves and currents retain their original values.

The procedure reuses 34 independently audited objective-on traces from the complete trim study and launches 34 fresh objective-off runs. Restore the original Final matrix closure files and the objective-on study using the `factorial-rerun` profile. The independent audit reads both the archived objective-on and the new objective-off raw traces. For the original release, `factorial-archive` verifies its stored objective-off traces as well.

```bash
sail-jepa check-assets --manifest "$SAIL_JEPA_REPLAY_MANIFEST" --profile factorial-rerun --root "$PWD"
python -m scripts.benchmark_sail_jepa_factorial --output-dir outputs/factorial --workers 7
python -m scripts.report_sail_jepa_factorial --study-dir outputs/factorial
```

If a run is interrupted, repeat its benchmark command with `--resume`, keeping the output path and treatment arguments identical. The full runs take hours and produce large compressed traces. The supplement can be checked immediately without running these jobs.

The bundled source includes the original regression tests. Run `python -m unittest discover -s tests` from the source checkout after restoring the archived solver libraries. The package was checked by building and installing the wheel in an isolated directory, running the synthetic model and plant smoke test, running 38 regression tests with the original compiled libraries, and running both controllers for 200 seconds from a separate checkout with restored replay assets.
