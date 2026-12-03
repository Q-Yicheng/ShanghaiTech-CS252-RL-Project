# Fresh-seed deployment readout protocol

The discovery cohorts (pilot seeds 301–304, test seeds 901–916) motivated an archive of the last behavior actor before each determinant epoch change. The following rules and primary endpoint were frozen before generating the fresh test runs. This is an internal protocol, not a public preregistration.

- Leave every training action, estimator, queue and update unchanged. A deployment job of observed type m draws one policy for the entire job.
- At each type-specific determinant reset archive the last behavior policy used for that type before the reset. If n updates in the new epoch and N total visits of that type have completed, use the current deployable actor with probability min(1,n/ceil(sqrt(max(1,N)))); otherwise use the archived actor. With no archive use the current actor. Resolve pending boundaries before deployment; pending resets imply age zero. Observe no validation jobs.
- Controls: unmodified last deployable policy and a uniformly random checkpoint among eight equally spaced integer rounds from 6000 through 8000, inclusive. For COLD apply precisely the same reporting procedures, maintaining shadow count epochs with no reset of its actual planner.
- Frozen SC-WNPG and COLD parameters: K=8000, beta=0.1, effective step/temperature=50, V=10, unit ridge. All readouts reuse the very same training trajectory of their base algorithm.
- Paired independent seeds 24001 through 24064. Balanced hard probability .30 with strength .9 at tariffs .15, .85 and .90; rare hard probability .05 with strength .9 and tariff .15; pricing-conflict hard probability .50 with strength .5 and tariff .65. Easy types share remaining mass equally.
- Primary endpoint: paired final exact efficiency difference handover minus last for SC-WNPG at strength .9, price .85, ordinary mixture. Paired t interval with 63 degrees of freedom, two-sided 95%. Other readouts, quality, regimes, fractions exceeding the fixed single-large oracle and empirical lower-decile means are descriptive. Count any harm and avoid an across-regime superiority claim. Evaluation knows the simulator for scoring only.

## Secondary boundary-event diagnostic

After the fixed-time comparison, its many exact ties motivated a separate mechanism test. Before generating this additional cohort we fixed the balanced .85 scenario, 32 new seeds (32001–32032), the same SC and COLD parameters, and the first naturally triggered hard-type determinant doubling between the completion of episodes 6000 and 8000 inclusive. At that history compare raw, EHR and hard-type-only EHR at the same unmodified training state. Save the event time and records of runs without such an event. The event-conditioned effect addresses immediate reset damage rather than fixed-deployment superiority.
