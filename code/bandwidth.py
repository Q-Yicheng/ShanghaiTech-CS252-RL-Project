"""Expected communication budgets on top of the two-call physical limit.

Compare two service contracts. "Efficiency" matches the optimized generalist's
ratio. "Matched" matches its overall and hard success within its total spend.
Each LP variable is an unconditional probability of a (type, contingent plan).
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from check_thresholds import all_policies, type_policies
from world import DEFAULT_PROBS, World
from oracle import solve
from run_oracles import write


@dataclass
class PlanTable:
    flows: np.ndarray
    reward: np.ndarray
    compute: np.ndarray
    messages: np.ndarray
    hard: np.ndarray

    @classmethod
    def network(cls, strength):
        plans = [type_policies("network", strength, m, .45, .72, 1.) for m in range(3)]
        types = np.repeat(np.arange(3), [len(p) for p in plans])
        reward, compute, messages = np.concatenate(plans).T
        return cls(np.equal.outer(np.arange(3), types).astype(float),
                   reward, compute, messages, reward * (types == 2))

    def optimize(self, objective, inequalities):
        mat, rhs = zip(*inequalities) if inequalities else (None, None)
        opt = linprog(objective, A_ub=mat, b_ub=rhs, A_eq=self.flows,
                      b_eq=DEFAULT_PROBS, method="highs")
        if opt.status == 2:
            return None
        if not opt.success:
            raise RuntimeError(opt.message)
        return opt


def capacity_threshold(table, benchmark, price, contract):
    bill = table.compute + price * table.messages
    if contract == "efficiency":
        conditions = [(benchmark["ratio"] * bill - table.reward, 0.)]
    elif contract in ("matched", "overall", "hard"):
        conditions = [(bill, benchmark["cost"])]
        if contract in ("matched", "overall"):
            conditions.append((-table.reward, -benchmark["success"]))
        if contract in ("matched", "hard"):
            conditions.append((-table.hard, -DEFAULT_PROBS[2] * benchmark["hard_success"]))
    else:
        raise ValueError(contract)
    opt = table.optimize(table.messages, conditions)
    if opt is None:
        return dict(feasible=0, min_messages=None, success=None, hard_success=None, cost=None)
    # For Ax=p, Gx<=h, an explicit dual lower bound is p*v+h*u,
    # where u<=0 and A^T*v+G^T*u <= b. Check feasibility and strong duality.
    G, h = map(np.array, zip(*conditions))
    v, u = opt.eqlin.marginals, opt.ineqlin.marginals
    assert np.max(u) <= 1e-9
    assert np.max(table.flows.T@v + G.T@u - table.messages) <= 1e-8
    np.testing.assert_allclose(np.dot(DEFAULT_PROBS, v) + h@u, opt.fun, atol=1e-8)
    return dict(feasible=1, min_messages=opt.fun, success=table.reward @ opt.x,
                hard_success=(table.hard @ opt.x)/DEFAULT_PROBS[2], cost=bill @ opt.x)


def ratio_at_capacity(table, price, cap, benchmark):
    bill = table.compute + price * table.messages
    q = 0.
    for _ in range(60):
        opt = table.optimize(q * bill - table.reward, [(table.messages, cap)])
        x = opt.x
        r, d = table.reward @ x, bill @ x
        if abs(r - q*d) < 1e-11:
            return dict(ratio=r/d, success=r, hard_success=table.hard@x/DEFAULT_PROBS[2],
                        messages=table.messages@x, cost=d,
                        surplus_at_large=(r-benchmark["ratio"]*d),
                        cap_dual_in_reward=-opt.ineqlin.marginals[0])
        q = r/d
    raise ArithmeticError("Capacity oracle failed to reach a zero surplus")


def hull_boundary(strength, price, rho_large):
    # Independent joint enumeration. Intersect its 2-D convex hull with
    # the zero-surplus line and select the leftmost feasible point.
    r, c, b = all_policies("network", strength)
    values = np.column_stack((b, r-rho_large*(c+price*b)))
    vertices = values[ConvexHull(values).vertices]
    candidates = [v[0] for v in vertices if v[1] >= -1e-12]
    for start, end in zip(vertices, np.roll(vertices,-1,axis=0)):
        if start[1]*end[1] < 0:
            frac = -start[1] / (end[1]-start[1])
            candidates.append(start[0] + frac*(end[0]-start[0]))
    return min(candidates) if candidates else None


def main():
    benchmark = solve(World(system="large"))[1]
    bounds, frontiers = [], []
    for iz in range(11):
        z = iz / 10
        table = PlanTable.network(z)
        for price in (0., .15, .30, .45, .60, .75, .85, .87, .90, 1., 1.2):
            thresholds = {}
            for contract in ("efficiency", "overall", "hard", "matched"):
                bound = capacity_threshold(table, benchmark, price, contract)
                bounds.append(dict(strength=z, price=price, contract=contract, **bound))
                thresholds[contract] = bound["min_messages"]
            ref = hull_boundary(z, price, benchmark["ratio"])
            efficient = thresholds["efficiency"]
            assert (efficient is None) == (ref is None)
            if ref is not None:
                np.testing.assert_allclose(ref, efficient, atol=1e-8)
            matched = thresholds["matched"]
            if matched is not None:
                assert efficient is not None and efficient <= matched + 1e-8
            if z != .9 or price not in (.15,.85,.90):
                continue
            prev = -np.inf
            capacities = {i/40 for i in range(41)}
            capacities.update(v for v in thresholds.values() if v is not None)
            for cap in sorted(capacities):
                row = ratio_at_capacity(table, price, cap, benchmark)
                assert row["ratio"] >= prev - 1e-9 and row["messages"] <= cap + 1e-9
                prev = row["ratio"]
                frontiers.append(dict(strength=z, price=price, cap=cap, **row))
    write("bandwidth_thresholds", bounds)
    write("bandwidth_frontier", frontiers)
    print(f"Verified {len(bounds)//4} bandwidth crossovers against independent convex hulls "
          f"and {len(frontiers)} cap-response optima.")


if __name__ == "__main__":
    main()
