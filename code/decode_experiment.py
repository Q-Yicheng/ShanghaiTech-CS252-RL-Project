"""Score two empirical-policy decoders and the untouched raw SC policy on identical data."""
import argparse
from pathlib import Path

import numpy as np

from decode import WorkflowSpec, decode_policy
from decode_train import CHECKPOINTS, SEEDS
from oracle import solve
from run_learning import stats, write
from run_readout import SCENARIOS
from world import World, evaluate

METRICS = ('ratio','success','hard_success','cost','compute','messages')
READOUTS = ('last','unpooled','pooled')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1]/'results')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows,summary,differences = [],[],[]
    for sc,(z,price,hard) in SCENARIOS.items():
        mixture = ((1-hard)/2,(1-hard)/2,hard)
        world = World(z,price,'network',mixture)
        spec = WorkflowSpec(tuple(world.states),world.mask.copy(),price)
        oracle = solve(world)[1]['ratio']
        large = solve(World(z,price,'large',mixture))[1]['ratio']
        for k in CHECKPOINTS:
            with np.load(args.counts/f'{sc}_{k}.npz') as file:
                if not np.array_equal(file['seeds'], SEEDS):
                    raise ValueError("Unexpected seed grid")
                n,r,N,raw = (file[name] for name in ('count','rsum','next_count','raw'))
                cumulative = file['observed_reward']/file['observed_cost']
            if not np.all(n[:,:,0,:].sum((1,2))==k):
                raise ValueError("Missing initial state visit")
            group = {key:[] for key in READOUTS}
            for i,seed in enumerate(SEEDS):
                for name in READOUTS:
                    pred,coverage = '',dict(groups='',unvisited_groups='',minimum_visits='')
                    if name == 'last':
                        pi = raw[i]
                    else:
                        pi,pred,coverage = decode_policy(spec,n[i],r[i],N[i],pooled=name=='pooled')
                    scores = evaluate(world,pi)
                    if scores['ratio']>oracle+1e-10:
                        raise ValueError("Deployment efficiency exceeds the true optimal ratio")
                    row = dict(scenario=sc,episodes=k,seed=seed,readout=name,
                               **{m:scores[m] for m in METRICS},predicted_ratio=pred,**coverage,
                               network_oracle=oracle,large_oracle=large,cumulative_ratio=cumulative[i])
                    group[name].append(row)
                    rows.append(row)
            for name,rr in group.items():
                for metric in METRICS:
                    mean,ci=stats([r[metric] for r in rr])
                    summary.append(dict(scenario=sc,episodes=k,readout=name,metric=metric,
                                        mean=mean,ci95_halfwidth=ci,n=len(rr),
                                        beat_large=sum(r['ratio']>large+1e-12 for r in rr)))
            for a,b in (('pooled','last'),('unpooled','last'),('pooled','unpooled')):
                for metric in METRICS:
                    diff = np.array([x[metric]-y[metric] for x,y in zip(group[a],group[b],strict=True)])
                    mean,ci = stats(diff)
                    differences.append(dict(scenario=sc,episodes=k,readout=a,against=b,
                                            metric=metric,mean=mean,ci95_halfwidth=ci,
                                            higher=int((diff>1e-12).sum()),tied=int((abs(diff)<=1e-12).sum()),
                                            lower=int((diff < -1e-12).sum()), n=len(diff)))
            print(sc,k,[round(np.mean([r['ratio'] for r in group[a]]),5) for a in READOUTS], flush=True)
    write(args.out/'decode_runs.csv',rows)
    write(args.out/'decode_summary.csv',summary)
    write(args.out/'decode_contrasts.csv',differences)


if __name__ == '__main__':
    main()
