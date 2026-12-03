"""Exact unconstrained and quality-constrained workflow oracles."""
import numpy as np
from scipy.optimize import linprog

from world import evaluate


def bellman(world, q):
    """Maximize the expected net return at one common cost price."""
    value = np.zeros((world.n_types, world.n_states))
    policy = np.zeros(value.shape, dtype=int)
    for s in reversed(range(world.n_states)):
        score = world.R[:, s] - q * world.C[s] + np.einsum("man,mn->ma", world.P[:, s], value)
        score[:, ~world.mask[s]] = -np.inf
        policy[:, s] = score.argmax(axis=1)
        value[:, s] = score.max(axis=1)
    return policy, value[:, 0]


def solve(world, tol=1e-12):
    """Dinkelbach iteration, with an explicit residual certificate."""
    q = 0.0
    for _ in range(100):
        policy, values = bellman(world, q)
        metrics = evaluate(world, policy)
        if abs(world.probs @ values) <= tol:
            return policy, metrics
        q = metrics["ratio"]
    raise RuntimeError("Dinkelbach iteration did not converge")


def local_prices(world):
    """Solve a conditional ratio for each type, then combine the policies."""
    policy = np.zeros((world.n_types, world.n_states), dtype=int)
    for m in range(world.n_types):
        q = 0.0
        for _ in range(100):
            candidate, residual = bellman(world, q)
            if abs(residual[m]) <= 1e-12:
                policy[m] = candidate[m]
                break
            # Each trial is evaluated under a point-mass task mixture.
            visits = np.zeros(world.n_states)
            visits[0] = 1
            reward = cost = 0.0
            for s, a in enumerate(candidate[m]):
                reward += visits[s] * world.R[m, s, a]
                cost += visits[s] * world.C[s, a]
                visits += visits[s] * world.P[m, s, a]
            q = reward / cost
        else:
            raise RuntimeError("Per-type iteration did not converge")
    return policy, evaluate(world, policy)


def quality_lp(world, floor=0, objective="ratio", overall_floor=0):
    """Constrain hard-task and overall success. Return None on certified infeasibility.

    Absolute minimum-cost runs use standard occupancy. Efficiency uses
    Charnes--Cooper normalization: cost(y)=1, flow(y)=t*initial mass.
    Recovered policies are always evaluated by independent forward recursion.
    """
    entries = [(m, s, a) for m in range(3) for s in range(world.n_states)
               for a in np.flatnonzero(world.mask[s])]
    n = len(entries)
    rows = 3 * world.n_states
    flow = np.zeros((rows, n))
    rewards = np.zeros(n)
    costs = np.zeros(n)
    hard = np.zeros(n)
    initial = np.zeros(rows)
    initial[::world.n_states] = world.probs
    for i, (m, s, a) in enumerate(entries):
        j = m * world.n_states
        flow[j + s, i] += 1
        flow[j:j+world.n_states, i] -= world.P[m, s, a]
        rewards[i] = world.R[m, s, a]
        costs[i] = world.C[s, a]
        if m == 2:
            hard[i] = rewards[i]
    floors = [-hard]
    bounds = [-floor * world.probs[2]]
    if overall_floor is not None:
        floors.append(-rewards)
        bounds.append(-overall_floor)
    if objective == "ratio":
        eq = np.column_stack((flow, -initial))
        eq = np.vstack((eq, np.r_[costs, 0]))
        result = linprog(np.r_[-rewards, 0], A_eq=eq, b_eq=np.r_[np.zeros(rows), 1],
                         A_ub=[np.r_[-hard, floor * world.probs[2]], np.r_[-rewards, overall_floor]],
                         b_ub=[0, 0], method="highs")
    elif objective == "min_cost":
        result = linprog(costs, A_eq=flow, b_eq=initial, A_ub=[-hard, -rewards],
                         b_ub=[-floor*world.probs[2], -overall_floor], method="highs")
    else:
        raise ValueError(objective)
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    occupancy = result.x[:n].clip(min=0)
    policy = np.zeros_like(world.R)
    for x, (m, s, a) in zip(occupancy, entries):
        policy[m, s, a] = x
    denom = policy.sum(axis=2, keepdims=True)
    np.divide(policy, denom, out=policy, where=denom > 1e-12)
    policy[:, :, 0] += (denom[:, :, 0] <= 1e-12)
    values = evaluate(world, policy)
    measured = -values["ratio"] if objective == "ratio" else values["cost"]
    if (abs(result.fun-measured) > 1e-7 or values["hard_success"] < floor-1e-7
            or values["success"] < overall_floor-1e-7):
        raise AssertionError("Recovered policy failed LP objective or quality constraint")
    return policy, values
