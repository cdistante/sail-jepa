# Experimental SAIL-JEPA v2

The paper's primary controller is v1. This optional overlay introduces a 10 Hz IMU branch, a residual predictor relative to a phase-blind physical model, FiLM action conditioning, paired ranking and a bounded slow context. A separate experiment compares two tack-conditioned predictions. These prototypes are isolated from the default control stack.

## Try the source and tests

Use a disposable checkout of this repository with the [simulation environment](../../docs/REPRODUCE.md). From the repository root run

```bash
python experimental/v2/install_overlay.py --check
python experimental/v2/install_overlay.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p 'test_sail*v2*.py' -v
python -m unittest discover -s tests -p 'test_paired_tack*.py' -v
```

The installer stages the listed sources and the tactical design under the paths expected by the research scripts. It checks all destinations before writing, refuses conflicting files and can be repeated. The default v1 controller never imports the experimental modules. Tests needing the compiled Fossen graph skip when the archived libraries are absent. With the reference libraries restored, 37 v2 and 17 paired-tack tests pass.

## Study boundaries

The primary and exploratory projection studies comprise 180 trials. Half are one-hour Offshore Final Star windows. These measure progress, not arrivals. The tactical follow-up comprises 45 first-leg trials with a six-hour cap. An additional 27 v1 trials replay the pilot conditions. The longer first-leg comparison has five joint arrivals in nine cases. Omitting the one favorable higher-drag case removes the observed v2 time advantage.

The causal IMU harmonic readout is a separate open-loop diagnostic. At 20 s, the JEPA heave RMSE fell from 0.286 to 0.166 m and pitch RMSE from 1.331° to 0.965° over 12 later dates on the same route. This correction was not used to steer the pilots. The 20-minute adaptation updates a bounded context after the forecast matures, while network weights remain frozen.

## Additional resources

- [Protocol, architecture and commands](overlay/docs/SAIL-JEPA-v2.md)
- [Paired tactical guidance](overlay/docs/SAIL-JEPA-paired-tacks.md)
- [Direct comparison source](overlay/scripts/compare_sail_generations.py) and [audit](overlay/scripts/audit_sail_generations.py)

Full reruns require original simulator assets, historical GPX snapshots and forcing, compiled CasADi kernels and the ranking case cache. Direct comparison also requires the parent plan and audit, a matched seed-42 checkpoint, and all three v2 pilot protocols. The S6 tables in the companion data archive can be checked independently with its bundled verifier. Neither the tabular supplement nor this source overlay includes the raw simulation assets or model checkpoints.
