"""Finite stochastic workflow with specialized draft and verification calls."""
import numpy as np

TYPE_NAMES = ("A-first", "B-first", "hard")
SYSTEMS = ("network", "locked", "A", "B", "large")
DEFAULT_PROBS = (0.35, 0.35, 0.30)
# Rows are task types, columns are observed progress levels before submission.
SUBMIT_SUCCESS = np.array([[0.04, 0.50, 0.95],
                           [0.04, 0.50, 0.95],
                           [0.02, 0.17, 0.98]])


class World:
    """Actions are submit, expert A, expert B, or the large generalist.

    All systems receive the same task, progress and two-call allowance.
    Node budget is at most two calls per task. In 'locked' the first choice
    selects the only node callable for the remainder of the task.
    """
    n_types, n_actions, horizon = 3, 4, 3

    def __init__(self, strength=0.8, price=0.5, system="network", probs=DEFAULT_PROBS):
        if not 0 <= strength <= 1 or price < 0 or system not in SYSTEMS:
            raise ValueError("Invalid specialization, price, or system")
        self.strength, self.price, self.system = strength, price, system
        self.probs = np.asarray(probs, dtype=float)
        if self.probs.shape != (3,) or np.any(self.probs <= 0) or not np.isclose(self.probs.sum(), 1):
            raise ValueError("Task mixture must have three positive probabilities summing to one")
        nodes = {"network": [1, 2], "locked": [1, 2], "A": [1],
                 "B": [2], "large": [3]}[system]
        self.states = [(0, 0, -1)]
        for h in (1, 2):
            self.states.extend((h, j, last) for j in range(h + 1) for last in nodes)
        index = {s: i for i, s in enumerate(self.states)}
        self.n_states = S = len(index)
        self.mask = np.zeros((S, 4), dtype=bool)
        self.R = np.zeros((3, S, 4))
        self.P = np.zeros((3, S, 4, S))
        self.compute = np.zeros((S, 4))
        self.B = np.zeros((S, 4))
        for s, (h, j, last) in enumerate(self.states):
            self.mask[s, 0] = True
            self.R[:, s, 0] = SUBMIT_SUCCESS[:, j]
            self.compute[s, 0] = 1.0
            if h == 2:
                continue
            for a in nodes:
                if system == "locked" and last != -1 and last != a:
                    continue
                self.mask[s, a] = True
                self.compute[s, a] = 0.72 if a == 3 else 0.45
                self.B[s, a] = float(last != -1 and last != a)
                for m in range(3):
                    first = 2 if m == 1 else 1
                    specialist = first if j == 0 else 3 - first
                    if a == 3:
                        progress = 0.83 if m < 2 else 0.78
                    else:
                        base = 0.52 if m < 2 else 0.45
                        progress = base + (0.44 if a == specialist else -0.37) * strength
                    self.P[m, s, a, index[(h+1, j+1, a)]] = progress
                    self.P[m, s, a, index[(h+1, j, a)]] = 1.0 - progress
        self.C = self.compute + price * self.B

    def step(self, m, s, a, rng):
        if not self.mask[s, a]:
            raise ValueError("Infeasible action")
        if a == 0:
            return -1, float(rng.random() < self.R[m, s, a]), self.C[s, a]
        sp = int(rng.choice(self.n_states, p=self.P[m, s, a]))
        return sp, 0.0, self.C[s, a]


def evaluate(world, policy):
    """Forward occupancy for one task; success is a probability, not a draw."""
    policy = np.asarray(policy)
    if policy.ndim == 2:
        policy = np.eye(world.n_actions)[policy]
    if policy.shape != world.R.shape or np.min(policy) < -1e-10 or not np.allclose(policy.sum(axis=2), 1):
        raise ValueError("Invalid policy probabilities")
    if np.max(policy * ~world.mask) > 1e-10:
        raise ValueError("Policy selected an infeasible action")
    visits = np.zeros((3, world.n_states))
    visits[:, 0] = 1
    for s in range(world.n_states):
        mass = visits[:, s, None] * policy[:, s]
        visits += np.einsum("ma,man->mn", mass, world.P[:, s])
    x = visits[:, :, None] * policy
    successes = (x * world.R).sum(axis=(1, 2))
    total = np.einsum("m,msa->sa", world.probs, x)
    compute = float((total * world.compute).sum())
    messages = float((total * world.B).sum())
    success = float(world.probs @ successes)
    cost = compute + world.price * messages
    return dict(ratio=success/cost, success=success, compute=compute, messages=messages,
                cost=cost, hard_success=float(successes[-1]), easy_a_success=float(successes[0]),
                easy_b_success=float(successes[1]), calls=float(total[:, 1:].sum()))
