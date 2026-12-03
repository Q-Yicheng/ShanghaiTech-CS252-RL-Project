# SI252 study protocol and research inventory

## Question

For identical arriving jobs, progress observations and up to two model calls, when do two small specialists communicating an intermediate result outperform a single generalist? Primary metric: expected successes per unit of expected total cost. Secondary metrics: success probability, conditional hard-task success, compute, expected handoffs and calls. A separate quality analysis holds a minimum hard-task success rate fixed for every system.

## Starting material

- COLD supplies the multi-task fractional scheduling objective, estimate-driven virtual queue, double optimism, and a strong previously evaluated learner.
- The supplied theory manuscript develops a finite-state denominator-weighted natural policy gradient, a realized-feedback contracted-feature cumulative actor (SC-WNPG), and a difference-replay acceleration. Their assumptions and distinct guarantees are documented in both reports.
- The experiment preview illustrates AgentFlow routing and its global price. The later symmetric comparison includes independent pilot/test instances across three simulated families and also reports settings in which COLD's cumulative efficiency is higher. Numbers quoted from these documents are historical.
- The two-call handoff simulator, reference systems, policy boundary, quality-constrained checks, learning runs and results under results/ belong to this course study.

## Execution order and interpretation

1. Specify costs, success probabilities, task distribution, information, hard per-task limits and stopping rights before comparative training. Probability/cost scales are illustrative design choices. A simplified sequential topology makes complete policy enumeration feasible.
2. Prove an efficiency boundary using signed surplus, then implement the exact Bellman and occupancy solutions. Compare the network to the generalist, each fixed expert and a strong type-aware router that locks its first expert. Study zero, finite and large communication prices.
3. Run deterministic counterfactual sweeps for specialization, communication price, generalist compute cost and hard-task prevalence. Report both ratio maximization with a quality floor and minimum cost at the same floor. Infeasibility is an outcome.
4. Train online routing policies on sampled episodes. Use held-out seeds and paired differences. Report learning-period realized efficiency and exact final-policy efficiency separately. A shared-price vs per-type comparison diagnoses allocation effects.
5. Check exact solver outputs against independent policy enumeration, LP policy recovery and monotonicity. Separate exact scenario comparisons from sampling uncertainty. Reconcile figures, tables, source and translated conclusions before rendering reports and slides.

This file records the study design, not an external preregistration. The particular illustrative regimes were inspected while building the simulator. No inference about deployed LLMs is claimed.

## Extension studies and decision sequence

The capacity analysis fixes two explicit contracts for the same optimized generalist. One matches successes per expected unit cost. The other matches both overall and conditional hard-task success without increasing expenditure. For each, minimize the rate of handoffs by policy-mixture LP. To evaluate a genuinely hard link quota, compute the optimal online allocation over an independent batch with remaining messages in the Bellman state. Check the expectation relaxation, the minimum whole-message threshold and a truncation lower bound against independent dynamic programming and occupancy calculations. A noisy observation study changes the common progress signal for both systems and includes prearranged expert schedules as controls.

The deployment revisions follow a separate sequence. The first transfer sweep and hard-type epoch-age diagnostic used the original exploratory seeds and suggested harm after actor resets. The epoch handover rule, controls and fixed-time endpoint were then fixed for a new block of 64 seeds. The fixed-time interval included zero. A subsequent block of 32 seeds examined policies immediately after naturally occurring hard-type resets. The event analysis answers a conditional question. Its estimates and the fixed-time results are reported separately. [Epoch handover protocol](READOUT_PROTOCOL.md)

After that assay, a second design used the recorded behavior learner counts to fit the workflow and replan before deployment. Its two checkpoints, pooled and unpooled estimators, metrics and additional seed range were fixed before running that cohort. The 64 new seeds in each of five regimes share their trajectories across readouts at both checkpoints. The primary endpoint is final efficiency at 8,000 tasks. The price-above-break-even regime is included alongside the favorable one. [Fitted deployment protocol](DECODE_PROTOCOL.md)

The reports give exact scenario optima and pointwise paired intervals across independent training seeds. The admission of each follow-up decision and the distinct seed blocks allow a reader to reconstruct which observations motivated the subsequent tests.
