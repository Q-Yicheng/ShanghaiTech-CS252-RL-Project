"""Independent policy-tree calculation of thresholds and price sensitivity.

This implementation uses scalar probabilities from the stated simulator design.
It does not use its transition tensor, Bellman recursion, or occupancy evaluator.
"""
import csv
from itertools import product
from pathlib import Path

import numpy as np
from oracle import solve
from world import World

OUT = Path(__file__).resolve().parents[1] / "results"


def type_policies(kind, strength, task, small_cost, large_cost, setup, slopes=(.44, .37)):
    # A profile is (expected success, compute cost, expected handoff count).
    success = (0.02, 0.17, 0.98) if task == 2 else (0.04, 0.50, 0.95)
    nodes = {"network": ("A", "B"), "locked": ("A", "B"),
             "A": ("A",), "B": ("B",), "large": ("L",)}[kind]
    price = large_cost if kind == "large" else small_cost

    def advance(level, node):
        if node == "L":
            return 0.78 if task == 2 else 0.83
        first = "B" if task == 1 else "A"
        matched = (node == first) == (level == 0)
        return (0.45 if task == 2 else 0.52) + (slopes[0] if matched else -slopes[1]) * strength

    profiles = [(success[0], setup, 0.)]
    for first in nodes:
        # After observing failure/success, independently choose stop or a next call.
        next_nodes = (first,) if kind == "locked" else nodes
        for follow in product((None,) + next_nodes, repeat=2):
            reward, compute, messages = 0., setup + price, 0.
            p = advance(0, first)
            for level, prob in enumerate((1-p, p)):
                node = follow[level]
                if node is None:
                    reward += prob * success[level]
                else:
                    q = advance(level, node)
                    reward += prob * ((1-q)*success[level] + q*success[level+1])
                    compute += prob * price
                    messages += prob * (first != node)
            profiles.append((reward, compute, messages))
    return np.array(profiles)


def all_policies(kind, strength, large_cost=.72, small_cost=.45, setup=1., slopes=(.44, .37)):
    types = [type_policies(kind, strength, m, small_cost, large_cost, setup, slopes) for m in range(3)]
    return (.35*types[0][:, None, None] + .35*types[1][None, :, None]
            + .30*types[2][None, None, :]).reshape(-1, 3).T


def cutoffs(profiles, baseline):
    r, c, b = profiles
    surplus = r/baseline-c
    positive = b > 0
    oracle = np.max(surplus[positive]/b[positive]) if positive.any() else -np.inf
    if np.max(surplus[~positive]) > 1e-11:
        oracle = np.inf
    k = np.argmax(r/c)
    if b[k] > 0:
        fixed = surplus[k]/b[k]
    else:
        fixed = np.inf if surplus[k] > 1e-11 else -np.inf
    return oracle, fixed


def main():
    OUT.mkdir(exist_ok=True)
    discrepancies = []
    for kind in ("network", "locked", "A", "B", "large"):
        for strength in (0., .375, .65, .9, 1.):
            r, c, b = all_policies(kind, strength)
            for lam in (0., .15, .65, .90, 1.5):
                expected = np.max(r/(c+lam*b))
                _, direct = solve(World(strength, lam, kind))
                discrepancies.append(abs(expected-direct["ratio"]))
    assert max(discrepancies) < 1e-11
    out = []
    for cost in (.54, .63, .72, .81, .90):
        rl, cl, _ = all_policies("large", .9, large_cost=cost)
        benchmark = np.max(rl/cl)
        for z in (.5, .7, .9, 1.):
            profiles = all_policies("network", z)
            optimal, fixed = cutoffs(profiles, benchmark)
            r, c, b = profiles
            cheap = np.max(r/c)
            status = "all_prices" if optimal == np.inf else (
                      "no_strict_win" if optimal <= 0 else "finite")
            out.append((cost, z, benchmark, cheap, status, optimal, fixed))
    with (OUT / "cost_sensitivity.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("large_call_cost", "strength", "large_efficiency", "network_efficiency_free",
                         "boundary_type", "optimal_signed_cutoff", "free_policy_signed_cutoff"))
        writer.writerows(out)
    # Keep the matched-minus-mismatched gap (.81*z) while holding the
    # average of the two calls at its z=0 value for each task and stage.
    rl, cl, _ = all_policies("large", .9)
    baseline = np.max(rl/cl)
    with (OUT / "skill_sensitivity.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("skill_law", "strength", "large_efficiency", "free_efficiency",
                         "signed_cutoff", "network_efficiency_price_015"))
        for law, slopes in [("original", (.44, .37)), ("constant_mean", (.405, .405))]:
            for z in (.3, .5, .7, .9, 1.):
                r, c, b = profiles = all_policies("network", z, slopes=slopes)
                boundary, _ = cutoffs(profiles, baseline)
                writer.writerow((law, z, baseline, np.max(r/c), boundary, np.max(r/(c+.15*b))))
    print(f"Exhaustive adaptive policy trees vs. Bellman: {len(discrepancies)} comparisons, "
          f"max absolute error {max(discrepancies):.3g}.")
    for line in out:
        print(*line)


if __name__ == "__main__":
    main()
