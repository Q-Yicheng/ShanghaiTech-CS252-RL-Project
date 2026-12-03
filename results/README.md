# Result files

A row is a scenario or an independent training trajectory summary, as specified below. Scenario parameters are chosen simulator inputs. Deterministic solver grids are not independent sampled populations.

| File | Unit and meaning |
| --- | --- |
| oracle_grid.csv | System optimum for 21 strengths × 31 tariffs × five systems (network, first-expert locked, fixed A, fixed B, large) |
| thresholds.csv | Continuous-tariff break-even from signed-surplus bisection, and the threshold of the frozen free-tariff policy. A blank threshold with status never means no strict win |
| quality.csv | Per hard floor, system, tariff and objective. ratio maximizes efficiency; min_cost minimizes spending subject only to the hard-task floor. Feasibility and the maximum possible hard success are explicit |
| matched_quality.csv | Minimum expenditure subject to both the generalist's overall and hard success. Empty costs with feasible=0 denote impossibility, not zero cost |
| pricing.csv | Globally shared efficiency price versus maximizing each type's ratio separately, over 40 cases |
| cost_sensitivity.csv | Reoptimized large comparator under changed generalist call cost; analytic price crossings from policy-tree enumeration |
| skill_sensitivity.csv | Original slopes and constant-mean expert skill slopes at the same specialist contrast. A negative signed cutoff gives no strict win at a nonnegative tariff |
| online_pilot.csv | 2 main methods × 9 settings × 4 independent pilot seeds, measured at 3,000 tasks |
| online_runs.csv | 128 held-out runs at 200, 1,000, 3,000 and 8,000 tasks. Each row carries cumulative sampled totals and exact forward evaluation of its deployable policy |
| online_summary.csv | Mean and two-sided 95% Student-t interval half-width by mixture, method, checkpoint and metric |
| online_contrasts.csv | SC-WNPG minus comparator, differenced within the same seed before computing the mean and interval |
| online_transfer_runs.csv | 96 secondary runs; training starts from scratch using the frozen pilot settings at two boundary tariffs and one global/local pricing conflict |
| online_transfer_summary.csv | Seed summaries, oracle values and count of final policies strictly exceeding the large oracle |
| online_epoch_diagnostic.csv | Age of the most recent hard-type actor epoch for the 16 transfer SC-WNPG policies at tariff 0.85; replays the same runs |


All rates lie between 0 and 1 except efficiency (successful submissions per synthetic cost unit). Hard success is conditional on receipt of a hard task. In oracle tables, compute includes a unit submission charge, messages counts handoffs, cost is compute plus tariff times messages, and calls counts paid model calls. In online tables, communication_price is the external tariff. The price column is the learned internal cost price, averaged across types by their arrival probabilities for the local-price control. Seeds fix task, action, transition and outcome uniforms. Final-policy evaluation integrates out new trajectory randomness.

## Capacity, service and progress observability

| File | Rows | Unit and interpretation |
| --- | ---: | --- |
| bandwidth_thresholds.csv | 484 | Four contracts for each of 121 specialization and tariff pairs. Each feasible row gives the minimum expected message rate, attained service and cost. |
| bandwidth_frontier.csv | 132 | Optimal efficiency at an expected message cap, achieved overall and hard success, cost, and the dual price of capacity in signed reward units. |
| finite_window.csv | 16 | Exact optimal ratio when at most the specified integer number of messages can be used over a batch. Includes the expected-cap relaxation, truncation lower bound and expected excess per task. |
| finite_window_thresholds.csv | 21 | Minimum integer inventory required for efficiency parity, with signed surplus on the two sides of the threshold where available. |
| observation_grid.csv | 35,805 | Exact values for 21 specializations, 11 binary diagnostic error rates, 31 tariffs and five system/information combinations. |
| observation_thresholds.csv | 1,155 | Continuous price thresholds and their status for each specialization, diagnostic error and comparison system. |
| observation_actions.csv | 540 | Example deterministic type-conditional plans, including the first action and both diagnostic branches. |
| observation_cutoff.csv | 1 | Continuous diagnostic error threshold at specialization 0.5 and price 0.15 from a bracketed root solve. |

## Actor handover study

| File | Rows | Unit and interpretation |
| --- | ---: | --- |
| readout_runs.csv | 1,920 | 5 settings × 2 behavior learners × 64 seeds × 3 deployment readouts at 8,000 interactions. Readouts share their underlying history. |
| readout_summary.csv | 150 | Means, pointwise interval half-widths, lower-decile means and wins over the large oracle for each cell and metric. |
| readout_contrasts.csv | 150 | Within-history differences, paired intervals and counts of better, worse or tied outcomes. |
| readout_event_runs.csv | 192 | 2 learners × 32 separate seeds × 3 readouts in the hard-type reset diagnostic. The flag and episode identify whether and when a qualifying reset occurred. |
| readout_event_summary.csv | 12 | Event-conditioned effects on exact deployment efficiency and hard-task success. |

## Empirical workflow deployment study

| File | Rows or files | Unit and interpretation |
| --- | ---: | --- |
| decode_counts/*.npz | 10 files | Five regimes × two checkpoints. Each file contains the 64 seed IDs, state-action visits, observed terminal successes, transition counts, raw deployment probabilities, and realized total reward and cost. |
| decode_runs.csv | 1,920 rows | 5 regimes × 64 independent training seeds × 2 checkpoints × 3 readouts. Each policy is scored exactly on the true simulator. Predicted and evaluated efficiencies are recorded separately for fitted policies. |
| decode_summary.csv | 180 rows | Means and pointwise interval half-widths aggregated by regime, checkpoint, readout and metric. The efficiency win count refers to the fixed, optimized generalist. |
| decode_contrasts.csv | 180 rows | Paired seed-level comparison summaries, including sign counts and two-sided pointwise intervals. |

The two deployment cohorts use different fresh seed blocks. All procedures compared within a given cohort use the same underlying training paths. A win count refers to one regime, checkpoint and cohort. It counts learned policies that strictly exceed the generalist’s exact efficiency. Conditional diagnostic results refer to naturally observed reset events.

SHA-256 fingerprints for all distributed numerical CSVs and compressed observation snapshots are in [SHA256SUMS](SHA256SUMS). The paths are relative to the project root.
