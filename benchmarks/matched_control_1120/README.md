# Matched navigation on 16 routes

The zero-cost arm passes through forecast screening, then removes the fitted correction. Both neural arms use forecast means only. All arms use the same guidance, solver policy, charts, weather and plant condition within a case. Physical trim and AIS are off. Small Route retains its one-hour cap. Corfu North was excluded after the historical study began. The original 17-route records remain unchanged.

| Cohort | Cases | Executions | Joint arrivals |
|---|---:|---:|---:|
| November 19, nominal, overlaps training | 16 | 112 | 16 |
| November 26, December 1 and December 6, three conditions | 144 | 1,008 | 117 |
| Subset of the second row outside fitting and selection | 90 | 630 | 72 |

The 16-route ledger includes 959 retained outcomes and 161 replacements of weather stops. The accepted repeats recovered another 1,060 waypoint arrivals. The final ledger contains 964 completions, 137 time limits, 12 guidance stops and 7 controller stops. All seven executions must finish before the scenario contributes to passage time. The roll window ends at the earliest termination, including incomplete missions.

- [Archived scope](scope.json)
- [Weather-extension audit](../../scripts/report_sail_peer_extension.py)
- [S5 table verification](../../docs/MATCHED_BENCHMARKS.md)
