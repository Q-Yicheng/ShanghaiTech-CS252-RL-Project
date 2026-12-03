"""Check observation-only readout, immutable training, occupancy and clock rules."""
import numpy as np

from learning import Learner
from readout import ArchiveLearner
from run_readout import conditional_moments
from world import World, evaluate


def check():
    W = World(.9,.85)
    for method in ('SC-WNPG','COLD'):
        args = (W,method,[712,713],300,.1,50.)
        reference, learner = Learner(*args), ArchiveLearner(*args)
        for k in range(300):
            reference.update(k)
            learner.update(k)
            if k%13:
                continue
            view = learner.readout()
            for attr in ['count','logits','queue','gamma','frozen_logdet','reward_sum','cost_sum']:
                np.testing.assert_array_equal(getattr(reference,attr),getattr(learner,attr))
            moments=conditional_moments(W,view.current)
            for i in range(2):
                e=evaluate(W,view.current[i])
                np.testing.assert_allclose(W.probs @ moments[i], [e['success'],e['compute'],e['messages']])
            if not np.all((view.current_weight >= 0) & (view.current_weight <= 1)):
                raise AssertionError('Mixture weights outside [0,1]')
        raw=reference.final_metrics()
        raw_policy=learner.readout().current
        for i,r in enumerate(raw):
            np.testing.assert_allclose(evaluate(W,raw_policy[i])['ratio'],r['ratio'])
        print(method,'preserved training and raw deployment')
    print('Forward conditional moments match independent scalar occupancy evaluation.')


if __name__ == '__main__':
    check()
