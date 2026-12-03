"""Rebuild the structural experiments and exact comparison tables."""
import csv
from pathlib import Path

import numpy as np

from oracle import bellman, local_prices, quality_lp, solve
from world import SYSTEMS, World, evaluate


RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = tuple(evaluate(World(), np.zeros((3, World().n_states), dtype=int)))


def write(name, records):
    with (RESULTS / (name + ".csv")).open("w", newline="") as f:
        fields = list(dict.fromkeys(k for row in records for k in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def crossover(strength):
    """Find sup{lambda >= 0: best network ratio > large-model ratio}.

    The net-value residual at the comparator's ratio is positive exactly when
    network wins. Monotonicity permits bisection, including policy changes.
    """
    large_ratio = solve(World(strength, 0, "large"))[1]["ratio"]
    initial = World(strength, 0)
    frozen, at_zero = solve(initial)
    def advantage(lam):
        w = World(strength, lam)
        _, values = bellman(w, large_ratio)
        return float(w.probs @ values)
    record = dict(strength=strength, oracle_threshold=None, frozen_threshold=None, status="never")
    if advantage(0) <= 1e-12:
        return record
    if at_zero["messages"] <= 1e-12:
        record.update(status="always", frozen_threshold=float("inf"), oracle_threshold=float("inf"))
        return record
    threshold = (at_zero["success"]/large_ratio-at_zero["compute"])/at_zero["messages"]
    record["frozen_threshold"] = threshold
    # A frozen zero-price policy must tie the comparator exactly here.
    assert abs(evaluate(World(strength, threshold), frozen)["ratio"] - large_ratio) < 1e-9
    if solve(World(strength, 0, "locked"))[1]["ratio"] > large_ratio:
        record.update(status="always", oracle_threshold=float("inf"))
        return record
    lo, hi = 0.0, 1.0
    while advantage(hi) > 0:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if advantage(mid) > 0:
            lo = mid
        else:
            hi = mid
    record.update(status="crosses", oracle_threshold=(lo + hi)/2)
    assert threshold <= hi + 1e-9 and abs(advantage(hi)) < 1e-9
    return record


def main():
    RESULTS.mkdir(exist_ok=True)
    grid = []
    thresholds = []
    for st in range(21):
        strength = st/20
        thresholds.append(crossover(strength))
        last_ratio = np.inf
        for pr in range(31):
            price = pr/20
            ratios = {}
            for system in SYSTEMS:
                world = World(strength, price, system)
                policy, result = solve(world)
                ratios[system] = result["ratio"]
                assert abs(result["cost"]-(result["compute"]+price*result["messages"])) < 1e-10
                assert 0 <= result["messages"] <= 1+1e-10 and result["calls"] <= 2+1e-10
                grid.append(dict(strength=strength, price=price, system=system, **result))
            assert ratios["network"] <= last_ratio + 1e-10
            assert ratios["network"]+1e-10 >= ratios["locked"] >= max(ratios["A"],ratios["B"])-1e-10
            last_ratio = ratios["network"]
    write("oracle_grid", grid)
    write("thresholds", thresholds)
    quality = []
    # Include all physical quality ceilings in every system's sweep.
    quality_caps = {g: bellman(World(.9, 0, g), 0)[1][2] for g in ("network", "locked", "large")}
    floors = sorted({v/20 for v in range(18)} | {.62,.63,.64,.66,.72,.73} | set(quality_caps.values()))
    for price in (0.15, 0.9, 1.2):
        for system in ("network", "locked", "large"):
            world = World(.9, price, system)
            ratio0 = solve(world)[1]["ratio"]
            for objective in ("ratio", "min_cost"):
                prev = np.inf if objective == "ratio" else -np.inf
                for floor in floors:
                    solved = quality_lp(world, floor, objective)
                    record = dict(strength=.9, price=price, system=system, floor=floor,
                                  objective=objective, feasible=int(solved is not None), hard_ceiling=quality_caps[system])
                    if solved is not None:
                        result = solved[1]
                        if objective == "ratio":
                            assert result["ratio"] <= prev+1e-9
                            prev = result["ratio"]
                            if floor == 0:
                                assert abs(ratio0-result["ratio"]) < 1e-10
                        else:
                            assert result["cost"] >= prev-1e-9
                            prev = result["cost"]
                        record.update(result)
                    else:
                        record.update({k: None for k in METRICS})
                        prev = -np.inf if objective=="ratio" else np.inf
                    quality.append(record)
    write("quality", quality)
    pricing = []
    for strength in (.5,.9):
        for price in (.15,.65,.9,1.2):
            for p in (.1,.3,.5,.7,.9):
                world = World(strength, price, probs=((1-p)/2,(1-p)/2,p))
                shared = solve(world)[1]
                local = local_prices(world)[1]
                assert shared["ratio"]+1e-10 >= local["ratio"]
                for name, values in [("shared",shared),("local",local)]:
                    pricing.append(dict(strength=strength, price=price, hard_prob=p, method=name, **values))
    write("pricing", pricing)
    print(f"Validated {len(grid)} grid rows, {len(thresholds)} threshold rows, "
          f"{len(quality)} quality rows and {len(pricing)} shared/local rows.")


if __name__ == "__main__":
    main()
