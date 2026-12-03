"""Independent finite-inventory Bellman and state-occupancy LP cross-checks.

The reference calculations work directly with transition probabilities and
individual actions. They do not enumerate the one-task contingent-plan library.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

from bandwidth import PlanTable, capacity_threshold
from check_thresholds import type_policies
from oracle import solve
from window_budget import finite_batch, finite_ratio
from world import World


def expanded(w, horizon, stock, q):
    """Return optimal R-qD policy totals and largest pathwise message count."""
    @lru_cache(None)
    def start(jobs, tokens):
        if jobs == 0:
            return 0., 0., 0., 0
        conditional = [value(jobs, tokens, m, 0) for m in range(w.n_types)]
        expected = w.probs @ np.asarray(conditional)[:, :3]
        return (*expected, max(one[3] for one in conditional))

    @lru_cache(None)
    def value(jobs, tokens, m, s):
        best, best_net = None, -np.inf
        for a in np.flatnonzero(w.mask[s]):
            spent = int(w.B[s, a])
            if spent > tokens:
                continue
            if a == 0:
                future = start(jobs-1, tokens-spent)
                extra = future[:3]
                max_path = future[3]
            else:
                next_states = np.flatnonzero(w.P[m, s, a])
                descendants = [value(jobs,tokens-spent,m,sp) for sp in next_states]
                extra = w.P[m,s,a,next_states] @ np.asarray(descendants)[:, :3]
                max_path = max(child[3] for child in descendants)
            r, d, b = np.array([w.R[m,s,a], w.C[s,a], spent]) + extra
            candidate = r-q*d
            if candidate > best_net:
                best = (r,d,b,spent+max_path)
                best_net = candidate
        assert best is not None and best[3] <= tokens
        return best

    return start(horizon, stock)


def independent_ratio(w, jobs, tokens):
    """Bisection; each oracle call also verifies all reachable inventory edges."""
    lo, hi = 0., 1.
    for _ in range(42):
        mid = (lo+hi)/2
        r,d,_,_ = expanded(w, jobs, tokens, mid)
        if r-mid*d > 0:
            lo=mid
        else:
            hi=mid
    return (hi+lo)/2


def occupancy_cap(w, bench, contract):
    """Minimum E[B] meeting a service contract, on transient MDP occupancy."""
    states = w.n_states
    feas = [(m, s, a) for m in range(3) for s in range(states) for a in np.flatnonzero(w.mask[s])]
    idx = np.array(feas)
    m,s,a = idx.T
    eq = np.zeros((3*states, len(feas)))
    initial = np.zeros(3*states)
    initial[::states] = w.probs
    for col, (mt,st,ac) in enumerate(feas):
        base = mt*states
        eq[base+st,col] += 1
        eq[base:base+states,col] -= w.P[mt,st,ac]
    rewards, bills, msgs = w.R[m,s,a], w.C[s,a], w.B[s,a]
    if contract == "efficiency":
        inequalities = [bench["ratio"]*bills-rewards]
        rhs = [0.]
    else:
        inequalities = [bills, -rewards, -(m==2).astype(float)*rewards]
        rhs = [bench["cost"], -bench["success"], -w.probs[2]*bench["hard_success"]]
    result = linprog(msgs,A_eq=eq,b_eq=initial,A_ub=inequalities,b_ub=rhs,method="highs")
    if result.status == 2:
        return None
    assert result.success
    return result.fun


def main():
    large = solve(World(system="large"))[1]
    max_error = 0.
    batches = [(1,0),(1,1),(2,0),(2,1),(2,2),(3,1),(3,2),(3,3),(4,2)]
    trials = cap_trials = 0
    for z, lam in ((.5,.15),(.9,.15),(.9,.85),(1.,1.2)):
        w = World(z, lam)
        library = [type_policies("network",z,m,.45,.72,1.) for m in range(3)]
        for n,k in batches:
            q = finite_ratio(library,lam,n,k)[0]
            independent = independent_ratio(w,n,k)
            error = abs(q-independent)
            assert error < 1e-10
            max_error = max(max_error,error)
            for ref in (0., large["ratio"], 1.):
                orig_r, orig_d, orig_b = finite_batch(library,lam,n,k,ref)
                r,d,avg_b,worst_b = expanded(w,n,k,ref)
                assert worst_b <= k and avg_b <= k+1e-12
                assert orig_b[k] <= k+1e-12
                residual_error = abs((r-ref*d)-(orig_r[k]-ref*orig_d[k]))
                assert residual_error < 1e-10
                max_error = max(max_error,residual_error)
            trials += 1
        table = PlanTable.network(z)
        for contract in ("efficiency","matched"):
            cap = occupancy_cap(w,large,contract)
            tree_cap = capacity_threshold(table,large,lam,contract)["min_messages"]
            assert (tree_cap is None) == (cap is None)
            if cap is not None:
                assert abs(tree_cap-cap) < 1e-10
                if z == .9 and lam == .15:
                    print(f"{contract} = {cap:.10f} messages per task")
                max_error=max(max_error,abs(tree_cap-cap))
            cap_trials += 1
    print(f"{trials} finite-inventory ratio/root comparisons, {3*trials} surplus and "
          f"worst-case path checks, {cap_trials} independent occupancy LPs; max error {max_error:.3g}.")


if __name__ == "__main__":
    main()
