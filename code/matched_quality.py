"""Minimum spend matching BOTH the large oracle's overall and hard success.

Each variable randomizes over feasible contingent plans for one observed type;
all constraints and objectives here are unconditional expectations per arrival.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from check_thresholds import type_policies
from oracle import solve
from world import DEFAULT_PROBS, World


def matched(kind, strength, lam, overall, hard):
    parts = [type_policies(kind, strength, m, .45, .72, 1.) for m in range(3)]
    reward, compute, messages = np.concatenate(parts).T
    types = np.repeat(np.arange(3), [len(part) for part in parts])
    mass = np.array(DEFAULT_PROBS)
    eq = np.equal.outer(np.arange(3), types).astype(float)
    spend = compute + lam * messages
    result = linprog(spend, A_eq=eq, b_eq=mass,
                     A_ub=-np.array([reward, reward*(types==2)]),
                     b_ub=[-overall, -hard*mass[2]], method="highs")
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    x = result.x
    realised, hard_rate = x@reward, x@(reward*(types==2))/mass[2]
    assert realised >= overall-1e-8 and hard_rate >= hard-1e-8
    return x@spend, realised, hard_rate, x@messages


def main():
    base = solve(World(system="large"))[1]
    path = Path(__file__).resolve().parents[1] / "results" / "matched_quality.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("strength","price","system","overall_floor","hard_floor","feasible",
                         "cost","success","hard_success","messages"))
        for z in (.5,.7,.9,1.):
            for lam in (0.,.15,.65,.9,1.2,1.5):
                for kind in ("network","locked","A","B","large"):
                    res = matched(kind, z, lam, base["success"], base["hard_success"])
                    values = res if res is not None else ("",)*4
                    writer.writerow((z,lam,kind,base["success"],base["hard_success"],int(res is not None),*values))
                    if kind == "large":
                        assert abs(values[0] - base["cost"]) < 1e-8
    print("Wrote", path.name)


if __name__ == "__main__":
    main()
