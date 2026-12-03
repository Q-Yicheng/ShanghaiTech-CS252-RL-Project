"""Archive-based deployment on immutable behavior-policy trajectories."""
from dataclasses import dataclass

import numpy as np

from learning import Learner, masked_softmax


@dataclass
class EpisodeHandover:
    """All policies have axes (training seed, type, state, action)."""
    current: np.ndarray
    archive: np.ndarray
    current_weight: np.ndarray

    def policy_for_task(self, run, task_type, rng):
        """Choose once before acting and keep this one policy until submission."""
        if rng.random() < self.current_weight[run, task_type]:
            return self.current[run, task_type]
        return self.archive[run, task_type]


class ArchiveLearner(Learner):
    """Record behavior policies without modifying the base algorithm's update."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shadow_logdet = np.zeros_like(self.logdet)
        shape = self.count.shape[:2]
        self.visits = np.zeros(shape, dtype=int)
        self.age = np.zeros_like(self.visits)
        self.has_archive = np.zeros(shape, dtype=bool)
        self.last_behavior = masked_softmax(np.zeros_like(self.logits), self.world.mask)
        self.archive = self.last_behavior.copy()

    def pending(self):
        # Same comparisons as the SC training algorithm. Shadow boundaries let
        # the COLD planner receive exactly the same readout architecture.
        return np.any(self.logdet - self.shadow_logdet >= np.log(2)-1e-12, axis=-1)

    def sample(self, types, policy, tape):
        ix = (self.rows, types)
        changed = self.pending()[ix]
        resets = (self.rows[changed], types[changed])
        self.has_archive[resets] = self.visits[resets] > 0
        self.archive[resets] = self.last_behavior[resets]
        self.shadow_logdet[resets] = self.logdet[resets]
        self.age[resets] = 0
        self.last_behavior[ix] = policy
        reward, cost, trace = super().sample(types, policy, tape)
        self.visits[ix] += 1
        self.age[ix] += 1
        return reward, cost, trace

    def readout(self):
        """Compute deployment view without triggering/mutating training resets."""
        pending = self.pending()
        if self.method == 'COLD':
            current = np.stack([self.plan(np.full(len(self.rows), m))[0]
                                for m in range(self.world.n_types)], axis=1)
        else:
            current = masked_softmax(np.where(pending[:,:,None,None],0.,self.logits),
                                     self.world.mask)
        active_archive = self.has_archive | (pending & (self.visits > 0))
        archive = np.where(pending[:,:,None,None],self.last_behavior,self.archive)
        age = np.where(pending,0,self.age)
        ramp = np.ceil(np.sqrt(np.maximum(1,self.visits)))
        weights = np.where(active_archive,np.minimum(1,age/ramp),1.)
        return EpisodeHandover(current, archive, weights)
