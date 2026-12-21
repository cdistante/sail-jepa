# Single-column artwork for SAIL-JEPA

All three plots are based on archived simulation outputs. They preserve the original comparison sets. The scripts use Python 3, NumPy and Matplotlib. The publication copies were tested with NumPy 1.23.5 and Matplotlib 3.4.2. The output PDFs use embedded TrueType fonts and vector graphics. The plotted values are unaltered by layout changes.

Run from a directory containing these scripts. Replace the three paths with the corresponding extracted data locations.

```sh
python plot_trim_effects.py --evidence path/to/S2/evidence --output figures
python plot_route_heatmap.py --input path/to/figure-data/data/matched.csv --output figures/route-heatmap.pdf
python plot_sail_jepa_ais.py --input path/to/S3/figure-inputs/small_ferry.json --no-ais-control path/to/S3/figure-inputs/small_no_ais.json --output figures/ais-replay.pdf
```

- The trim plot verifies the S2 factorial evidence against its manifest. Each contrast holds the learned-cost switch fixed and subtracts trim-off from trim-on. In panel (a), exposure is measured over a shared time window for all four treatments of each route. Panel (b) uses the 15 routes completed under all four treatments. The scales are symmetric logarithmic outside the central linear interval.
- The heat map reads the original matched-route figure extract. A coloured cell compares the mean of three JEPA passage times against the physical reference, conditional on all seven runs finishing. The grey cells give completion counts in the order physical, JEPA and supervised. The final, training and validation stars refer to the three offshore routes.
- The ferry chart reads the two normalized input files included in Supplement S3. The second panel shows a larger view of the first 215 seconds of the ownship tracks. The third panel uses logged 5 s separations and gives closest distances measured independently at simulation substeps.

The S2 and matched figure data are available in [Zenodo release 1.1.0](https://doi.org/10.5281/zenodo.25503247). The paired ferry inputs accompany Supplement S3 and are mirrored in the inputs directory of the [S7 data](https://doi.org/10.5281/zenodo.25504831).

For smaller PDF files, the final vector artwork was processed with Ghostscript, embedding font subsets. This optional step changes the PDF encoding and leaves the plotted measurements intact.

```sh
gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 -dSubsetFonts=true -dEmbedAllFonts=true -sOutputFile=small.pdf figure.pdf
```
