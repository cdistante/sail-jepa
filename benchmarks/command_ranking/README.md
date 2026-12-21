# Command ranking from shared states

Eight time strata on 17 routes in three conditions provide 408 common states. Each of the nine commands is held for 20 s in the simulator. The rank statistic discards realized ties within 1e-6 and gives half credit to predicted ties. Training seeds are averaged within a state. The offline ranking test does not replan during each 20 s branch.

- [Data collection](../../scripts/collect_sail_ranking.py)
- [Scoring](../../scripts/evaluate_sail_ranking.py)
- [Amplitude sensitivity](../../scripts/sail_peer_sensitivity.py)
- [S4 table verification](../../docs/MATCHED_BENCHMARKS.md)
