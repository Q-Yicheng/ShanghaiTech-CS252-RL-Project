"""Run the prospectively specified simulation comparison; see --help."""
import argparse
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import t

from learning import Learner
from world import World

METHODS = ("SC-WNPG", "COLD", "SC-local", "SC-no-price")
MIXES = {"balanced": (.35,.35,.30), "rare_hard": (.475,.475,.05)}
PILOT_SEEDS = range(301,305)
TEST_SEEDS = range(901,917)
CHECKPOINTS = (200,1000,3000,8000)
STRENGTH, PRICE = .9, .15


def run(job):
    method, beta, step_size, scenario, seeds, checks, strength, price, mix = job
    seeds = list(seeds)
    world = World(strength, price, probs=mix)
    learner = Learner(world, method, seeds, max(checks), beta, step_size)
    rows = []
    for k in range(1,max(checks)+1):
        learner.update(k-1)
        if k not in checks:
            continue
        estimates = learner.final_metrics()
        for i, e in enumerate(estimates):
            Q = learner.queue[i]/learner.V
            controller_price = np.dot(Q, world.probs) if len(Q)>1 else Q[0]
            rows.append(dict(scenario=scenario,method=method,seed=seeds[i],episodes=k,
                             strength=strength,communication_price=price,beta=beta,step_size=step_size,
                             cumulative_reward=learner.reward_sum[i],cumulative_cost=learner.cost_sum[i],
                             cumulative_ratio=learner.reward_sum[i]/learner.cost_sum[i],
                             final_ratio=e['ratio'],final_success=e['success'],hard_success=e['hard_success'],
                             compute=e['compute'],messages=e['messages'],
                             price=controller_price if method!='SC-no-price' else 0.))
    return rows


def write(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(xs):
    a = np.asarray(xs)
    return float(a.mean()), float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/len(a)**.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        grid = list(itertools.product(("SC-WNPG","COLD"),(.1,.6,1.2),(1.,10.,50.)))
        jobs = [(m,b,step,'balanced',PILOT_SEEDS,(3000,),STRENGTH,PRICE,MIXES['balanced']) for m,b,step in grid]
        pilot = [row for rows in pool.map(run,jobs) for row in rows]
        write(args.out/'online_pilot.csv',pilot)
        chosen = {}
        for method in ('SC-WNPG','COLD'):
            def score(pair):
                b,s = pair
                return np.mean([r['cumulative_ratio'] for r in pilot if
                                (r['method'],r['beta'],r['step_size'])==(method,b,s)])
            chosen[method] = max(((b,s) for m,b,s in grid if m==method),key=score)
        print('Held-out pilot choices:', chosen,flush=True)
        jobs = [(m,*(chosen[m] if m in chosen else chosen['SC-WNPG']),sc,TEST_SEEDS,CHECKPOINTS,STRENGTH,PRICE,MIXES[sc])
                for sc in MIXES for m in METHODS]
        runs = [row for rows in pool.map(run,jobs) for row in rows]
    write(args.out/'online_runs.csv',runs)
    summary, contrasts = [], []
    metrics = ('cumulative_ratio','final_ratio','final_success','hard_success','compute','messages','price')
    for sc,steps in itertools.product(MIXES,CHECKPOINTS):
        by_method = {m:sorted((r for r in runs if
                               (r['method'],r['scenario'],r['episodes'])==(m,sc,steps)),
                              key=lambda r:r['seed']) for m in METHODS}
        for m in METHODS:
            for metric in metrics:
                data = [r[metric] for r in by_method[m]]
                mean,halfwidth = stats(data)
                summary.append(dict(scenario=sc,episodes=steps,method=m,metric=metric,
                                    seeds=len(data),mean=mean,ci95_halfwidth=halfwidth))
                if m != 'SC-WNPG':
                    diffs = [ours[metric]-other[metric] for ours,other in
                             zip(by_method['SC-WNPG'],by_method[m],strict=True)]
                    mean,halfwidth = stats(diffs)
                    contrasts.append(dict(scenario=sc,episodes=steps,contrast='SC-WNPG minus '+m,
                                          metric=metric,seeds=len(data),mean=mean,ci95_halfwidth=halfwidth))
    write(args.out/'online_summary.csv',summary)
    write(args.out/'online_contrasts.csv',contrasts)


if __name__=='__main__':
    main()
