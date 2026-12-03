"""Value of a potentially mistaken progress signal in the two-call experiment."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

from oracle import solve
from world import World

OUT = Path(__file__).resolve().parents[1] / "results"
SCHEME = {"network": "network", "locked": "locked", "large": "large",
          "scheduled": "network", "blind_locked": "locked"}
PRICES = np.arange(31) / 20
NOISE = np.arange(11) / 20
MIX = np.array([.35, .35, .30])


def branches(w, m, first):
    """Rows are true first outcomes x=0,1; each contains feasible actions."""
    rows = sorted(np.flatnonzero(w.P[m, 0, first]), key=lambda s: w.states[s][1])
    assert [w.states[s][1] for s in rows] == [0, 1]
    actions = np.flatnonzero(w.mask[rows[0]])
    assert np.array_equal(actions, np.flatnonzero(w.mask[rows[1]]))
    # Downstream triples exclude first call; every path pays the submit overhead.
    post = np.zeros((2, len(actions), 3))
    for x, s in enumerate(rows):
        for k, a in enumerate(actions):
            if a == 0:
                post[x, k] = [w.R[m, s, 0], w.compute[s, 0], 0]
            else:
                success = w.P[m, s, a] @ w.R[m, :, 0]
                post[x, k] = [success, 1.0 + w.compute[s, a], w.B[s, a]]
    return w.P[m, 0, first, rows], actions, post


def plans(w, m, eps, blind):
    """Enumerate conditional plans (a, b_0, b_1), with b_0=b_1 for schedules."""
    channel = np.array([[1-eps, eps], [eps, 1-eps]])
    profiles = [[w.R[m, 0, 0], 1., 0.]]
    keys = [(-1, 0, 0)]
    for a in np.flatnonzero(w.mask[0])[1:]:
        prior, actions, post = branches(w, m, a)
        conditional_mass = np.einsum("x,xy,xkd->ykd", prior, channel, post)
        for i, j in product(range(len(actions)), repeat=2):
            if blind and i != j:
                continue
            row = conditional_mass[0, i] + conditional_mass[1, j]
            row[1] += w.compute[0, a]
            profiles.append(row)
            keys.append((a, actions[i], actions[j]))
    return np.asarray(profiles), keys


def combine(w, eps, blind):
    types = [plans(w, m, eps, blind) for m in range(3)]
    a, b, h = [el[0] for el in types]
    profiles = (MIX[0] * a[:, None, None] + MIX[1] * b[None, :, None]
                + MIX[2] * h[None, None, :]).reshape(-1, 3)
    return profiles, types


def bayes_root(w, eps, price):
    """Independent posterior Bellman recursion and Dinkelbach net-return root."""
    channel = np.array([[1-eps, eps], [eps, 1-eps]])
    options = []
    for m in range(3):
        choices = []
        for a in np.flatnonzero(w.mask[0])[1:]:
            prior, _, post = branches(w, m, a)
            joint = prior[:, None] * channel
            py = joint.sum(axis=0)
            conditional = joint / py
            scores = np.einsum("xy,xkd->ykd", conditional, post)
            choices.append((w.compute[0, a], py, scores))
        options.append(choices)

    def residual(q):
        values = []
        for m, choices in enumerate(options):
            best = w.R[m, 0, 0] - q
            for cost, py, profiles in choices:
                r, c, b = np.moveaxis(profiles, 2, 0)
                result = -q*cost + py @ np.max(r-q*(c+price*b), axis=1)
                best = max(best, result)
            values.append(best)
        return MIX @ values

    lo, hi = 0.0, 1.0
    for _ in range(45):
        mid = (lo+hi)/2
        if residual(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def cutoff(profiles, baseline):
    r, c, b = profiles.T
    numerator = r / baseline - c
    if np.max(numerator[b == 0]) > 1e-11:
        return "always", float("inf")
    if not (b > 0).any():
        return "never", None
    boundary = np.max(numerator[b > 0]/b[b > 0])
    if boundary <= 0:
        return "never", None
    assert abs(np.max(r/(c+boundary*b))-baseline) < 1e-11
    return "crosses", boundary


def diagnostic_cutoff():
    """Certify the continuous diagnostic-error crossover for the moderate-skill case."""
    z, price = .5, .15
    lo, hi = .1, .5
    def values(system, epsilon):
        profiles, _ = combine(World(z, price, system), epsilon, False)
        r, c, b = profiles.T
        return r, c + price*b
    def efficiency(system, epsilon):
        r, d = values(system, epsilon)
        return np.max(r/d)

    reference = efficiency("large", hi)
    # Blackwell monotonicity then makes its envelope constant throughout [lo,hi].
    assert abs(efficiency("large", lo)-reference) < 1e-12
    assert efficiency("network", lo) > efficiency("large", 0)
    r_lo, d_lo = values("network", lo)
    r_hi, d_hi = values("network", hi)
    net_lo, net_hi = r_lo - reference*d_lo, r_hi - reference*d_hi
    assert net_lo.max() > 0 and net_hi.max() < 0
    keep = net_lo > 0
    crosses = lo + (hi-lo)*net_lo[keep]/(net_lo[keep]-net_hi[keep])
    threshold = crosses.max()
    assert abs(efficiency("network", threshold)-reference) < 1e-12
    return dict(strength=z, price=price, from_error=lo, to_error=hi,
                large_ratio=reference, noise_threshold=threshold)


def write(filename, rows):
    with (OUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    grid, regions, examples = [], [], []
    errors = []
    for z in np.arange(21)/20:
        prev = {}
        for eps in NOISE:
            large, _ = combine(World(z, 0, "large"), eps, False)
            large_ratio = np.max(large[:, 0]/large[:, 1])
            efficient = {}
            for label, system in SCHEME.items():
                blind = label in ("scheduled", "blind_locked")
                w = World(z, 0, system)
                profiles, types = combine(w, eps, blind)
                r, c, b = profiles.T
                ratios = r[:, None] / (c[:, None] + PRICES*b[:, None])
                best = np.argmax(ratios, axis=0)
                values = ratios[best, np.arange(len(PRICES))]
                if label in prev:
                    assert np.max(values - prev[label]) < 1e-11
                efficient[label] = prev[label] = values
                for idx, price in enumerate(PRICES):
                    i = best[idx]
                    y = float(values[idx])
                    grid.append(dict(strength=z, noise=eps, price=price, system=label, ratio=y,
                                     success=r[i], compute=c[i], cost=c[i]+price*b[i], messages=b[i]))
                    if z in (.5,.9,1.) and eps in (0,.1,.25,.5) and price in (.15,.65,.9):
                        trajectory = np.unravel_index(i, tuple(len(t[1]) for t in types))
                        for m, ti in enumerate(trajectory):
                            first, y0, y1 = types[m][1][ti]
                            examples.append(dict(strength=z, noise=eps, price=price, system=label,
                                                 task=m, first=first, if_y0=y0, if_y1=y1))
                status, threshold = cutoff(profiles, large_ratio)
                regions.append(dict(strength=z, noise=eps, system=label, status=status,
                                    threshold=threshold, large_ratio=large_ratio))
                if not blind:
                    if eps == 0:
                        # Original fully observable model, with an independently evaluated optimal policy.
                        for col in (0,3,18,30):
                            err = abs(values[col] - solve(World(z, PRICES[col], system))[1]["ratio"])
                            errors.append(err)
                    if z in (0,.5,.9,1) and eps in (0,.1,.25,.5):
                        for col in (0,13,30):
                            errors.append(abs(bayes_root(w, eps, PRICES[col])-values[col]))
            assert min(efficient["network"] - efficient["locked"]) > -1e-11
            assert min(efficient["network"] - efficient["scheduled"]) > -1e-11
            assert min(efficient["scheduled"] - efficient["blind_locked"]) > -1e-11
            if eps == .5:
                assert np.max(abs(efficient["scheduled"]-efficient["network"])) < 1e-11
                assert np.max(abs(efficient["blind_locked"]-efficient["locked"])) < 1e-11
    assert max(errors) < 1e-10
    write("observation_grid.csv", grid)
    write("observation_thresholds.csv", regions)
    write("observation_actions.csv", examples)
    write("observation_cutoff.csv", [diagnostic_cutoff()])
    print(f"{len(grid)} values, {len(regions)} boundary entries, "
          f"{len(errors)} cross-checks (max error {max(errors):.3g})")


if __name__ == "__main__":
    main()
