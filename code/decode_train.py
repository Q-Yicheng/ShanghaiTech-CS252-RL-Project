"""Collect exactly the observations needed for fitted deployment, without oracle values."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np

from learning import Learner, masked_softmax
from run_readout import SCENARIOS
from world import World

SEEDS = np.arange(41001, 41065)
CHECKPOINTS = (1000, 8000)


def collect(job):
    name, out = job
    strength, price, hard = SCENARIOS[name]
    world = World(strength, price, 'network', ((1-hard)/2, (1-hard)/2, hard))
    learner = Learner(world, 'SC-WNPG', SEEDS, CHECKPOINTS[-1], .1, 50.)
    for k in range(1, CHECKPOINTS[-1]+1):
        learner.update(k-1)
        if k in CHECKPOINTS:
            pending = (learner.logdet - learner.frozen_logdet >= np.log(2)-1e-12).any(-1)
            raw = masked_softmax(np.where(pending[:,:,None,None], 0., learner.logits), world.mask)
            np.savez_compressed(out/f'{name}_{k}.npz', seeds=SEEDS,
                                count=learner.count.astype(np.int32),
                                rsum=learner.rsum.astype(np.int32),
                                next_count=learner.next_count.astype(np.int32),
                                raw=raw, observed_reward=learner.reward_sum,
                                observed_cost=learner.cost_sum)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    args.counts.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(collect, [(n,args.counts) for n in SCENARIOS]):
            print(name, flush=True)


if __name__ == '__main__':
    main()
