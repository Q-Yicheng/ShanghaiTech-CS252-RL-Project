"""Exact communication inventory over a finite batch of iid arriving jobs.

A request can use at most one message. The batch controller therefore needs
only the remaining number of jobs and the integer message inventory.
"""
import numpy as np
from scipy.stats import binom

from bandwidth import PlanTable, ratio_at_capacity
from check_thresholds import type_policies
from oracle import solve
from run_oracles import write
from world import DEFAULT_PROBS, World


def finite_batch(plans, price, jobs, tokens, q):
    """Optimal surplus at q, and the expected totals of its maximizing policy."""
    r0 = np.zeros(tokens+1)
    d0 = np.zeros(tokens+1)
    b0 = np.zeros(tokens+1)
    for _ in range(jobs):
        v = r0 - q*d0
        lag = np.maximum(np.arange(tokens+1)-1, 0)
        marginal = v-v[lag]
        totals = np.zeros((3,tokens+1))
        for weight, rows in zip(DEFAULT_PROBS, plans):
            reward, compute, msg = rows.T
            bill = compute + price*msg
            advantages = (reward-q*bill)[:,None] - msg[:,None]*marginal
            advantages[msg>0,0] = -np.inf
            a = advantages.argmax(axis=0)
            b = msg[a]
            totals[0] += weight*(reward[a] + r0 + b*(r0[lag]-r0))
            totals[1] += weight*(bill[a] + d0 + b*(d0[lag]-d0))
            totals[2] += weight*(b + b0 + b*(b0[lag]-b0))
        r0,d0,b0 = totals
    return r0,d0,b0


def finite_ratio(plans, price, jobs, tokens):
    q = 0.
    for _ in range(40):
        r,d,b = finite_batch(plans, price, jobs, tokens, q)
        residual = (r[-1]-q*d[-1])/jobs
        if abs(residual) < 1e-12:
            return q,r[-1]/jobs,d[-1]/jobs,b[-1]/jobs
        q = r[-1]/d[-1]
    raise ArithmeticError("Finite-horizon fraction did not converge")


def main():
    large = solve(World(system="large"))[1]
    z = .9
    plans = [type_policies("network", z, m, .45, .72, 1.) for m in range(3)]
    table = PlanTable.network(z)
    bounds, values = [], []
    for price in (.15,.85,.90):
        for jobs in (1,10,25,50,100,200,500):
            r,d,b = finite_batch(plans, price, jobs, jobs, large["ratio"])
            surplus = (r-large["ratio"]*d)/jobs
            assert np.all(np.diff(surplus) >= -1e-10)
            assert np.all(b <= np.arange(jobs+1)+1e-8)
            # With unlimited messages these must agree with the single-task affine oracle.
            expected = sum(p*np.max(v[:,0]-large["ratio"]*(v[:,1]+price*v[:,2]))
                           for p,v in zip(DEFAULT_PROBS,plans))
            np.testing.assert_allclose(surplus[-1],expected, atol=1e-10)
            admissible = np.flatnonzero(surplus >= -1e-12)
            first = int(admissible[0]) if len(admissible) else None
            bounds.append(dict(strength=z,price=price,jobs=jobs,min_tokens=first,
                               fraction=(first/jobs if first is not None else None),
                               surplus_before=(surplus[first-1] if first else None),
                               surplus_at=(surplus[first] if first is not None else None)))
            if price != .15 or jobs not in (10,50,100,200):
                continue
            for cap in (.15,.25,.50,.75):
                tokens = int(np.floor(cap*jobs+1e-12))
                fraction = tokens/jobs
                q,r,d,b = finite_ratio(plans,price,jobs,tokens)
                relax = ratio_at_capacity(table,price,fraction,large)
                p = min(1.,max(0.,relax["messages"]))
                n = np.arange(tokens+1,jobs+1)
                excess = float(np.dot(n-tokens,binom.pmf(n,jobs,p)))/jobs
                lower = relax["ratio"] - excess/relax["cost"]
                assert lower <= q+1e-10 and q <= relax["ratio"]+1e-10
                values.append(dict(strength=z,price=price,jobs=jobs,tokens=tokens,cap=fraction,
                                   ratio=q,success=r,cost=d,messages=b,expected_cap_ratio=relax["ratio"],
                                   truncation_lower=lower,excess_per_task=excess))
    write("finite_window_thresholds",bounds)
    write("finite_window",values)
    print(f"Checked {len(bounds)} finite-window thresholds and {len(values)} sandwich bounds.")


if __name__ == "__main__":
    main()
