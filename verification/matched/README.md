# S7 checks for SAIL-JEPA v1

The script reproduces the post hoc command ranking, paired route resampling, exact route-prefix screen, completion counts and host timing checks. It does not execute new missions or change a controller. The original released checkpoint supplies S4 rankings. The refitted models with dispersion disabled supply S5 navigation results.

## Reproduce the checks

Use Python 3.10 or later with NumPy 1.22 or later. Download the unchanged S4–S6 archive and the S7 data from the paper's Zenodo deposit. The [earlier deposit](https://doi.org/10.5281/zenodo.25503247) also supplies the same S4–S6 archive. Leave the S4–S6 ZIP compressed. Place the two JSON files from S7 together with the script and the archive, or supply their paths.

    python3 verify_s7.py SAIL-JEPA-S4-S6-data.zip s7-observations.json > recomputed.json

Compare the results with s7-statistics.json. Integer counts should agree exactly. Allow for floating-point rounding in ratios and quantiles. The script checks the hashes of the four S4–S6 inputs against their original manifest and tests key counts. A changed input causes an error if it violates a check.

- The capped ranking diagnostic scales each accepted correction at a fixed state. Its unit of comparison is a within-state pair, with 36 dependent pairs per grid. It does not estimate the performance of a controller operated at a different cap.
- The paired bootstrap draws 16 routes with replacement 100,000 times using NumPy default_rng with seed 20261221. Full route blocks preserve the launch, scenario and training-seed dependence within a route. The reported percentiles describe sensitivity to the sampled routes under shared weather. Negative passage-time changes favor JEPA.
- Prefix detection compares the ordered pairs of GPX coordinates, including the initial point. Each unique parsed latitude and longitude pair has an integer ID shared across all 16 route snapshots. This preserves exact equality without publishing positions. The six remaining routes may still share areas, route segments or weather.
- Each observation row uses an S5 compact trace digest as its key. The columns array names the counters in order. The physical objective runs the original forecast gate and zeros the correction on accepted fits. The forecast branch counter therefore records a gate outcome, not the number of learned interventions. The solver fallback counter measures a different event. Deadline misses apply to guidance and decision on the simulation host only.

## Regenerate the observation file from the original archives

This optional step requires the original simulation project. It reads the admitted episode summaries in the initial and extended mission archives and the frozen GPX snapshots. Supply a fresh path for the output observation file.

    python3 verify_s7.py SAIL-JEPA-S4-S6-data.zip regenerated.json --extract-from /path/to/simulation-project > results.json

The exporter matches the admitted S5 digests, episode identifiers, elapsed times, terminal states and source GPX digests. It exports counters, stop reasons and route equality labels. Readers with the distributed data can verify the calculations from those observations. Rechecking the original timestamps and GPX files requires access to the local source archives.

The analysis script is distributed under the repository MIT license. The archived S7 observations and derived results are distributed under CC BY 4.0 with attribution to Cosimo Distante.
