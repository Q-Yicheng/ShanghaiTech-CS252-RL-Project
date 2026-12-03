"""Secondary, oracle-motivated tests with frozen parameters from the main pilot."""
import argparse
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from run_learning import TEST_SEEDS, run, write, stats, MIXES
from world import World
from oracle import solve, local_prices


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    args.add_argument('--workers',type=int,default=2)
    cfg=args.parse_args()
    with (cfg.out/'online_runs.csv').open() as f:
        primary={r['method']:(float(r['beta']),float(r['step_size'])) for r in csv.DictReader(f)}
    specs=[
        ('transfer_085',.9,.85,MIXES['balanced'],('SC-WNPG','COLD')),
        ('transfer_090',.9,.90,MIXES['balanced'],('SC-WNPG','COLD')),
        ('pricing_conflict',.5,.65,(.25,.25,.5),('SC-WNPG','SC-local'))]
    jobs=[(m,*primary[m],name,TEST_SEEDS,(8000,),s,p,mix)
          for name,s,p,mix,methods in specs for m in methods]
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        runs=[r for group in pool.map(run,jobs) for r in group]
    write(cfg.out/'online_transfer_runs.csv',runs)
    summary=[]
    for name,s,p,mix,methods in specs:
        W=World(s,p,'network',mix)
        net=solve(W)[1]['ratio']
        large=solve(World(s,p,'large',mix))[1]['ratio']
        local=local_prices(W)[1]['ratio']
        for m in methods:
            samples=[r for r in runs if r['method']==m and r['scenario']==name]
            for metric in ['cumulative_ratio','final_ratio','hard_success']:
                vals=[r[metric] for r in samples]
                mean,half=stats(vals)
                summary.append(dict(scenario=name,method=m,metric=metric,mean=mean,ci95_halfwidth=half,
                                    strength=s,communication_price=p,hard_prob=mix[-1],
                                    network_oracle=net,large_oracle=large,per_type_oracle=local,
                                    final_policy_beats_large=sum(r['final_ratio']>large for r in samples),
                                    seeds=len(samples)))
    write(cfg.out/'online_transfer_summary.csv',summary)


if __name__=='__main__':
    main()
