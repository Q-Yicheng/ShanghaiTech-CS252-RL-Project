"""Secondary conditional assay at the first late hard-type confidence boundary."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from readout import ArchiveLearner
from run_learning import stats, write
from run_readout import conditional_moments
from world import World

SEEDS = np.arange(32001,32033)
K = 8000


def run(method):
    world=World(.9,.85)
    learner=ArchiveLearner(world,method,SEEDS,K,.1,50.)
    seen=np.zeros(len(SEEDS),bool)
    rows=[]
    for k in range(1,K+1):
        before=learner.pending()[:,-1]
        learner.update(k-1)
        if k<6000:
            continue
        # Count a newly triggered boundary after completing this task, not a
        # prior waiting boundary from a type that has not been observed again.
        ix=np.flatnonzero(~seen & ~before & learner.pending()[:,-1])
        if len(ix)==0:
            continue
        view=learner.readout()
        raw=conditional_moments(world,view.current[ix])
        old=conditional_moments(world,view.archive[ix])
        a=view.current_weight[ix,:,None]
        assert np.all(a[:,-1]==0)
        handover=a*raw+(1-a)*old
        hard_only=raw.copy()
        hard_only[:,-1]=handover[:,-1]
        for name,moments in [('last',raw),('handover',handover),('hard_only',hard_only)]:
            success,compute,messages=np.einsum('m,bmv->vb',world.probs,moments)
            for t,i in enumerate(ix):
                rows.append(dict(method=method,seed=SEEDS[i],event_observed=1,event_episode=k,readout=name,
                                 final_ratio=success[t]/(compute[t]+world.price*messages[t]),hard_success=moments[t,-1,0]))
        seen[ix]=True
        if seen.all():
            break
    rows.extend(dict(method=method,seed=seed,event_observed=0,event_episode='',readout='',final_ratio='',
                     hard_success='') for seed in SEEDS[~seen])
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[r for group in pool.map(run,('SC-WNPG','COLD')) for r in group]
    write(args.out/'readout_event_runs.csv',rows)
    summary=[]
    for method in ('SC-WNPG','COLD'):
        samples={name:sorted([r for r in rows if r['method']==method and r['readout']==name],key=lambda r:r['seed'])
                 for name in ('last','handover','hard_only')}
        for name in samples:
            for metric in ('final_ratio','hard_success'):
                vals=np.array([r[metric] for r in samples[name]])
                baseline=np.array([r[metric] for r in samples['last']])
                mean,half=stats(vals-baseline)
                summary.append(dict(method=method,readout=name,metric=metric,seeds=len(SEEDS),
                                    observed=len(vals),mean=vals.mean(),delta_from_last=mean,paired_ci95_halfwidth=half,
                                    mean_event_episode=np.mean([r['event_episode'] for r in samples[name]])))
    write(args.out/'readout_event_summary.csv',summary)


if __name__=='__main__':
    main()
