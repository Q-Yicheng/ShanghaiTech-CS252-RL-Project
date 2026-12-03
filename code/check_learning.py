"""Check the small-network learner against explicit historical ridge regression.

Run from any working directory with python code/check_learning.py.
"""
import numpy as np

from learning import Learner
from world import World


def replay_layer(world, layer, records):
    """Explicit one-hot design on feasible (state, action) pairs."""
    pairs = [(s, a) for s in layer for a in np.flatnonzero(world.mask[s])]
    lookup = {pair: i for i, pair in enumerate(pairs)}
    features = np.eye(len(pairs))
    indices = [lookup[(s, a)] for s, a, _, _, _ in records]
    design = features[indices]
    gram = features + design.T @ design
    return pairs, design, gram


def reference_policy(world, logits):
    policy = np.zeros_like(logits)
    for s, allowed in enumerate(world.mask):
        scores = logits[s, allowed] - logits[s, allowed].max()
        probs = np.exp(scores)
        policy[s, allowed] = probs / probs.sum()
    return policy


def check():
    world = World(strength=.8, price=.5)
    K, beta, alpha = 64, .12, 2.
    learner = Learner(world, 'SC-WNPG', [1234], K, beta, alpha)
    stages = [np.array([s for s, state in enumerate(world.states) if state[0] == h])
              for h in range(world.horizon)]
    histories = [[[] for _ in stages] for _ in range(world.n_types)]
    logits = np.zeros_like(world.R)
    frozen = {}
    last_det = np.zeros((world.n_types, world.horizon))
    queue = 0.
    cost_min, cost_max, V = 1., 1.9 + world.price, 10.
    eta = 1/cost_max
    price_bound = 2./cost_min + (cost_max-cost_min)/V * np.ceil(
        V/cost_min * (1/cost_min-1/cost_max))
    B0 = 1 + price_bound * world.C.max()
    rng = np.random.default_rng(1234)
    resets = 0
    lengths = set()
    for k in range(K):
        tape = rng.random(1 + 3 * world.horizon)
        m = int(np.searchsorted(world.probs.cumsum(), tape[0], side='right'))
        layers = [replay_layer(world, layer, histories[m][h]) for h, layer in enumerate(stages)]
        logdet = np.array([np.linalg.slogdet(gram)[1] for _, _, gram in layers])
        if m not in frozen or np.any(logdet >= last_det[m] + np.log(2) - 1e-12):
            frozen[m] = [np.sqrt(np.diag(np.linalg.inv(gram))) for _, _, gram in layers]
            last_det[m] = logdet
            logits[m] = 0.
            resets += 1
        pi = reference_policy(world, logits[m])
        q = queue / V
        scale = 1./(cost_max*eta*B0)
        values = np.zeros(world.n_states)
        Q = np.zeros_like(logits[m])
        for h in reversed(range(world.horizon)):
            pairs, X, gram = layers[h]
            records = histories[m][h]
            successors = np.array([values[sp] if sp >= 0 else (world.horizon-h-1)*scale
                                   for _, _, sp, _, _ in records])
            rewards = np.array([r for _, _, _, r, _ in records])
            costs = np.array([c for _, _, _, _, c in records])
            rhs = X.T @ (scale*(-rewards+q*costs) + successors)
            v = np.linalg.solve(gram, rhs)
            width = frozen[m][h]
            contraction = 1/(1 + np.exp(4*beta*np.log(np.e*K)*width - np.log(K)))
            scores = contraction * (scale + v - beta*width)
            for (s, a), score in zip(pairs, scores):
                Q[s, a] = score
            values[stages[h]] = (pi[stages[h]]*Q[stages[h]]).sum(axis=-1)
        policy, critic, *_ = learner.plan(np.array([m]))
        np.testing.assert_allclose(policy[0], pi, atol=1e-11)
        np.testing.assert_allclose(critic[0][world.mask], Q[world.mask], atol=1e-11)
        logits[m] -= alpha * Q

        state, total_r, total_c, loss = 0, 0., 0., 0.
        for h in range(world.horizon):
            a = int(np.searchsorted(pi[state].cumsum(), tape[1+3*h], side='right'))
            r = float(tape[2+3*h] < world.R[m, state, a])
            c = world.C[state, a]
            sp = (-1 if a == 0 else int(np.searchsorted(
                world.P[m, state, a].cumsum(), tape[3+3*h], side='right')))
            histories[m][h].append((state, a, sp, r, c))
            total_r += r
            total_c += c
            loss += scale*(1-r+q*c)
            if sp == -1:
                lengths.add(h+1)
                loss += (world.horizon-h-1)*scale
                break
            state = sp
        # Padding shifts every complete trajectory by the same constant.
        np.testing.assert_allclose(loss, scale*(world.horizon-total_r+q*total_c))
        eta = np.clip(eta+(V*total_r-queue*total_c)/(V**2*eta), 1/cost_max, 1/cost_min)
        queue = max(0., queue+total_c-1./eta)
        learner.update(k)
        np.testing.assert_allclose(learner.gamma[0, 0], eta, atol=1e-11)
        np.testing.assert_allclose(learner.queue[0, 0], queue, atol=1e-11)
    assert resets > world.n_types
    assert lengths == {1, 2, 3}
    print(f"{K} historical replay checks passed across {resets} initializations/resets "
          "and all three submission times.")


if __name__ == '__main__':
    check()
