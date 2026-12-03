"""Cross-check the quality frontiers by mixing complete deterministic hard-task trees."""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from check_thresholds import type_policies
from world import World
from oracle import quality_lp


def hard_vertices(plans, floor):
    """Candidate vertices of the policy-mixture simplex cut by one success floor."""
    tol = 1e-12
    vertices = [plan for plan in plans if plan[0] >= floor - tol]
    for first, second in combinations(plans, 2):
        low, high = sorted((first, second), key=lambda plan: plan[0])
        if low[0] < floor - tol and high[0] > floor + tol:
            weight = (floor - low[0]) / (high[0] - low[0])
            vertices.append((1 - weight) * low + weight * high)
    return np.asarray(vertices)


def main():
    path = Path(__file__).resolve().parents[1] / 'results' / 'quality.csv'
    with path.open(newline='') as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError('No quality-oracle rows available to cross-check')
    compared = infeasible = 0
    worst = 0.0
    for row in rows:
        strength, price, floor = map(float, (row['strength'], row['price'], row['floor']))
        easy_a, easy_b, hard = [
            type_policies(row['system'], strength, m, .45, .72, 1.) for m in range(3)
        ]
        candidates = hard_vertices(hard, floor)
        if not len(candidates):
            assert row['feasible'] == '0', (row, 'violates quality ceiling')
            infeasible += 1
            continue
        assert row['feasible'] == '1', (row, 'feasible policy mixture exists')
        combinations_all = (
            .35 * easy_a[:, None, None] + .35 * easy_b[None, :, None] +
            .30 * candidates[None, None, :]
        ).reshape(-1, 3)
        success, compute, messages = combinations_all.T
        cost = compute + price * messages
        if row['objective'] == 'ratio':
            estimate, reported = np.max(success / cost), float(row['ratio'])
        elif row['objective'] == 'min_cost':
            estimate, reported = np.min(cost), float(row['cost'])
        else:
            raise ValueError(row['objective'])
        error = abs(estimate - reported)
        assert error < 1e-10, (row, error)
        worst = max(worst, error)
        compared += 1
    print(f'{compared} feasible objectives checked, {infeasible} infeasible rows checked, '
          f'maximum absolute objective discrepancy {worst:.3g}.')

    # The matched-service table uses a plan-mixture LP. Independently recover
    # an optimal state-action occupancy and check both service constraints.
    with path.with_name("matched_quality.csv").open() as source:
        matched = list(csv.DictReader(source))
    for row in matched:
        world = World(float(row["strength"]), float(row["price"]), row["system"])
        overall, hard = float(row["overall_floor"]), float(row["hard_floor"])
        result = quality_lp(world, hard, "min_cost", overall_floor=overall)
        assert (result is not None) == bool(int(row["feasible"]))
        if result is not None:
            policy, metrics = result
            assert metrics["success"] >= overall-1e-8 and metrics["hard_success"] >= hard-1e-8
            assert abs(metrics["cost"] - float(row["cost"])) < 1e-9
    print(f"{len(matched)} matched-service records verified by a second LP representation.")


if __name__ == '__main__':
    main()
