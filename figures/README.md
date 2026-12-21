# SAIL-JEPA v1 figures and numerical extracts

These figures use the archived six-degree-of-freedom simulations. The 17-route command-ranking experiment, the Costiera example from the original factorial ablation, and the 16-route matched refits address different questions. None of the panels pools their observations. All five PDFs use embedded fonts and vector graphics. The PNG files are previews at 220 dpi.

## Reproduce the figures

Run the following command in this directory with NumPy and Matplotlib installed. The bundled CSV and JSON files suffice. The renderer optionally uses Ghostscript to subset fonts.

```bash
python render_figures.py
```

The figures were checked with NumPy 1.23.5 and Matplotlib 3.4.2. The renderer writes matching PDF and PNG files next to the script. Its public input consists of six numerical CSV files and one JSON fixture in `data/`. These extracts contain no gridded meteorological or bathymetric products.

Two optional scripts provide the provenance of the tables. They require the original research environment, including archived results, and are separate from plotting. Invoke them from the research project root. `extract_tables.py` checks the final audit, reads the 16-route paired ledger, the training comparison and command-ranking reports, and cross-checks the route sensitivity ledger and fitting split. `replay_cost.py` requires the compiled marine predictor, two original traces, the factorial verification record and the forcing archive. It verifies both trajectory hashes and the common history, rebuilds the Costiera state, checks the physical costs of all nine samples and both continuous commands to an absolute tolerance of 1e-9, then screens every sampled control. The original controller used nine commands for the fit. The denser mesh is a retrospective visualization.

## Captions

### Cost landscape · 7.10 × 4.35 in

Physical objective, fitted correction and combined objective at the first affected decision on Costiera, 75 s after departure under weaker, rotated wind. Panels (a–c) show the same 31 × 21 command mesh. The projected correction is affine in this example. Panel (b) multiplies the correction by 1,000. Panel (d) samples 211 rudder angles at the 15° flap limit, with dots marking the sampled minima. The displayed differences use the two unrounded logged solutions, whose flap angles were within 0.000012° of that limit. The change in objective preference is local to this decision.

### Prediction and control · 7.10 × 3.54 in

The matched refits are compared at four stages. Panel (a) reports the horizontal position RMSE at 20 s over 384 windows. Panel (b) measures agreement with simulated pairwise command orderings at 408 common states on 17 routes. Panel (c) restricts the analysis to 1,127 state–seed combinations where both fits passed and rescales the larger correction range to the smaller one. This post hoc diagnostic changes no mission. Panel (d) reports observed completion across 144 cases on 16 routes, using one physical run and three training seeds per learned method in each case.

### Route heatmap · 7.10 × 5.45 in

Passage time change for SAIL-JEPA relative to the physical objective across 16 routes, three departure dates in 2026 and nominal, weaker rotated wind and increased hydrodynamic damping conditions. The 117 joint completions show percentage differences after averaging the three SAIL-JEPA seeds. The colour scale saturates at ±10%. Grey cells show completion counts for physical NMPC, SAIL-JEPA and supervised prediction out of one, three and three executions. Stopping times are excluded from passage times.

### Geographic transfer · 7.10 × 3.54 in

Post hoc split by route use during fitting or checkpoint selection. Completion uses every execution. Time differences use sums of seed-averaged passage times on joint completions only. The six routes used for fitting or selection supplied 45 joint arrivals in 54 cases. The ten remaining routes supplied 72 in 90 cases. The full panel includes both groups. The route split does not establish independence of the weather fields or geographic areas.

### Route sensitivity · 7.10 × 4.96 in

SAIL-JEPA passage time relative to the physical objective and the supervised refit after omitting one route at a time. Each omission removes all dates and conditions for that route. The leading row and dashed lines show all routes. The joint column counts cases completed by all seven executions. Negative changes indicate shorter SAIL-JEPA times. These descriptive contrasts measure sensitivity to route composition.

## Calculation details

For a successful case, each learned time is the mean of seeds 42–44 and the physical time is the single reference. For a common set of completed cases the percentage change equals 100 times the ratio of summed SAIL-JEPA times to summed baseline times, minus 100. The separate 19 November benchmark, whose departure overlaps training, is excluded from all 16-route plots. Weather windows on the three later departures can overlap. The physical objective in these matched comparisons uses the same solver and screening policy with the learned correction zeroed. Physical heel trim and AIS are disabled.

The raw numerical extracts are in `data/cost-surface.csv`, `data/cost-slice.csv`, `data/costiera_fixture.json`, `data/prediction.csv`, `data/matched.csv`, `data/geography.csv` and `data/sensitivity.csv`. The two cost tables preserve the physical value, the fitted correction and their sum. Entries with unavailable transit times in `matched.csv` have blank travel-time fields.
