"""Deploy a learned empirical workflow model. No simulator probability tables enter this module."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from oracle import solve


@dataclass(frozen=True)
class WorkflowSpec:
    """Public support and billing rules for the two-call expert network."""
    states: tuple
    mask: np.ndarray
    price: float


def fit(spec, count, reward_sum, next_count, *, pooled):
    """Estimate a workflow from sufficient statistics of one training seed.

    The independent prior is Beta(1/2,1/2) for each Bernoulli group. The
    per-type arrival frequency is observable once at the initial state.
    """
    M,S,A = count.shape
    if spec.mask.shape != (S,A) or reward_sum.shape != count.shape or next_count.shape != (M,S,A,S+1):
        raise ValueError("Observation and workflow shapes differ")
    if np.any(count < 0) or np.any(reward_sum < 0) or np.any(reward_sum > count):
        raise ValueError("Invalid counts or successes")
    if not np.array_equal(next_count.sum(axis=-1), count):
        raise ValueError("Successor counts must include each submission's terminal marker")
    visits = count[:,0,:].sum(axis=1)
    if visits.sum() == 0:
        raise ValueError("No observed tasks")
    state_index = {t:i for i,t in enumerate(spec.states)}
    groups = {}
    entries = []
    for s,(h,j,last) in enumerate(spec.states):
        for a in np.flatnonzero(spec.mask[s]):
            if a == 0:
                successes = reward_sum[:,s,0]
                key = ('submit',j) if pooled else ('submit',s)
                successors = None
            else:
                lo = state_index[(h+1,j,a)]
                hi = state_index[(h+1,j+1,a)]
                successes = next_count[:,s,a,hi]
                if not np.array_equal(next_count[:,s,a,lo]+successes,count[:,s,a]):
                    raise ValueError("Observed successor contradicts workflow support")
                key = ('call',j,a) if pooled else ('call',s,a)
                successors = (lo,hi)
            if key not in groups:
                groups[key] = np.zeros((2,M))
            groups[key][0] += successes
            groups[key][1] += count[:,s,a]
            entries.append((s,a,last,key,successors))

    R = np.zeros_like(count, dtype=float)
    P = np.zeros((M,S,A,S))
    compute, B = np.zeros((S,A)), np.zeros((S,A))
    for s,a,last,key,successors in entries:
        k,n = groups[key]
        means = (k+.5)/(n+1.)
        if a == 0:
            R[:,s,a] = means
            compute[s,a] = 1.
        else:
            lo,hi = successors
            P[:,s,a,lo],P[:,s,a,hi] = 1.-means,means
            compute[s,a] = .45
            B[s,a] = float(last != -1 and last != a)
    model = SimpleNamespace(n_types=M, n_states=S, n_actions=A, R=R, P=P, compute=compute,
                            B=B, C=compute+spec.price*B, price=spec.price, mask=spec.mask,
                            probs=visits/visits.sum())
    members = np.concatenate([sums[1] for sums in groups.values()])
    return model, dict(groups=members.size, unvisited_groups=int((members==0).sum()),
                       minimum_visits=int(members.min()))


def decode_policy(spec,count,reward_sum,next_count,*,pooled):
    model, coverage = fit(spec,count,reward_sum,next_count,pooled=pooled)
    policy, predicted = solve(model)
    return policy, predicted['ratio'], coverage
