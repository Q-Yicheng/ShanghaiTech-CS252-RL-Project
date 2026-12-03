"""Measure the age of each deployed SC actor in the post-hoc tariff .85 run."""
import csv
from pathlib import Path

import numpy as np

from learning import Learner
from run_learning import write, MIXES
from world import World


def main():
    out = Path(__file__).resolve().parents[1] / 'results'
    with (out/'online_transfer_runs.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if
                r['scenario'] == 'transfer_085' and r['method'] == 'SC-WNPG']
    first = rows[0]
    world = World(float(first['strength']), float(first['communication_price']),
                  probs=MIXES['balanced'])
    seeds = [int(r['seed']) for r in rows]
    K = int(first['episodes'])
    learner = Learner(world, 'SC-WNPG', seeds, K, float(first['beta']), float(first['step_size']))
    age = np.zeros((len(seeds),world.n_types),int)
    for k in range(K):
        m = (learner.uniforms[:,k,0,None] >= world.probs.cumsum()).sum(-1)
        ix = (learner.rows,m)
        reset = ((learner.logdet[ix]-learner.frozen_logdet[ix]) >= np.log(2)-1e-12).any(-1)
        age[ix] = np.where(reset, 1, age[ix]+1)
        learner.update(k)
    # A pending boundary resets the deployable policy before the next call.
    age[((learner.logdet-learner.frozen_logdet) >= np.log(2)-1e-12).any(-1)] = 0
    diagnostic = []
    for i, metric in enumerate(learner.final_metrics()):
        np.testing.assert_allclose(metric['ratio'], float(rows[i]['final_ratio']), atol=1e-12)
        diagnostic.append(dict(seed=seeds[i],price=world.price,episodes=K,
                               type_A_updates=age[i,0],type_B_updates=age[i,1],hard_updates=age[i,2],
                               final_ratio=metric['ratio'],hard_success=metric['hard_success']))
    write(out/'online_epoch_diagnostic.csv',diagnostic)


if __name__ == '__main__':
    main()
