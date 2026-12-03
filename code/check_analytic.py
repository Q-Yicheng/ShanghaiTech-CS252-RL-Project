"""Validate the worked tariff and conditional-quality proofs against the exact oracles."""
import numpy as np

from oracle import bellman, quality_lp, solve
from world import World


def check_continuation_and_tariffs():
    strength = .9
    world = World(strength, .9)
    policy, outcome = solve(world)
    q = outcome['ratio']
    state = world.states.index((1, 1, 1))
    for m in range(world.n_types):
        gain = world.R[m, world.states.index((2, 2, 1)), 0] - world.R[m, state, 0]
        successors = [s for s, (_, progress, _) in enumerate(world.states) if progress == 2]
        advances = world.P[m, state, 1:3][:, successors].sum(axis=1)
        advantages = advances * gain - q * world.C[state, 1:3]
        assert policy[m, state] == np.argmax(np.r_[0., advantages])
    first = solve(World(strength, .15))[1]
    second = outcome
    r1, r2 = first['success'], second['success']
    b1, b2 = first['messages'], second['messages']
    c1, c2 = first['compute'], second['compute']
    switch = (r1*c2-r2*c1)/(r2*b1-r1*b2)
    for sign, target in ((-1, first), (1, second)):
        observed = solve(World(strength, switch + sign*1e-6))[1]
        assert abs(observed['messages']-target['messages']) < 1e-10
    slope = -(r2*b2)/(c2+.9*b2)**2
    delta = 1e-5
    empirical = (solve(World(strength, .9+delta))[1]['ratio']
                 - solve(World(strength, .9-delta))[1]['ratio'])/(2*delta)
    assert abs(slope-empirical) < 1e-8
    return switch


def check_quality_dual():
    network = solve(World(.9, .9))[1]['ratio']
    large = World(.9, .9, 'large')
    neutral = solve(large)[1]
    minimum = neutral['hard_success']
    arrival = large.probs[2]
    conditional_gain = (1-.78)*.78*(.17-.02)
    extra_spend = arrival*(1-.78)*.72
    d_slope = extra_spend/conditional_gain
    crossing = minimum + (neutral['success']-network*neutral['cost'])/(network*d_slope-arrival)
    for floor in (minimum, .63, crossing, .64, .65, minimum+conditional_gain):
        cost = neutral['cost'] + d_slope*(floor-minimum)
        success = neutral['success'] + arrival*(floor-minimum)
        q = success/cost
        mu = q * .72/(.78*(.17-.02)) - 1
        assert mu > 0
        feasible = quality_lp(large, floor)[1]
        np.testing.assert_allclose([q, cost, success], [feasible[k] for k in ('ratio', 'cost', 'success')],
                                   rtol=0, atol=1e-10)
        # Reweight the hard terminal reward, solve the unconstrained affine DP,
        # then subtract the dual floor charge. This verifies the upper bound too.
        tilted = World(.9, .9, 'large')
        tilted.R[2] *= 1+mu
        _, values = bellman(tilted, q)
        assert abs(tilted.probs @ values - mu*arrival*floor) < 1e-10
    assert abs(quality_lp(large, crossing)[1]['ratio'] - network) < 1e-10
    return crossing


if __name__ == '__main__':
    print(f'Active network policy crossover {check_continuation_and_tariffs():.9f}')
    print(f'Conditional-quality crossover {check_quality_dual():.9f}; '
          'primal and dual objectives agree.')
