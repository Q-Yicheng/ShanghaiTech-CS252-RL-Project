"""Fresh-seed deployment comparison, fixed in READOUT_PROTOCOL.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from oracle import solve
from readout import ArchiveLearner
from run_learning import stats, write
from world import World

SEEDS = np.arange(24001,24065)
STEPS = 8000
SCENARIOS = {
    'cheap': (.9,.15,.30), 'boundary_low': (.9,.85,.30),
    'boundary_high': (.9,.90,.30), 'rare': (.9,.15,.05), 'conflict': (.5,.65,.50),
}
CHECKPOINTS = tuple(np.rint(np.linspace(.75*STEPS,STEPS,8)).astype(int))


def conditional_moments(world, policy):
    """Exact conditional successes, computation and handoffs for scoring only."""
    visits = np.zeros(policy.shape[:3])
    visits[:,:,0] = 1.
    for s in range(world.n_states):
        mass = visits[:,:,s,None] * policy[:,:,s]
        visits += np.einsum('bma,maj->bmj',mass,world.P[:,s])
    occupancy = visits[:,:,:,None]*policy
    success = (occupancy*world.R).sum((-1,-2))
    compute = (occupancy*world.compute).sum((-1,-2))
    messages = (occupancy*world.B).sum((-1,-2))
    return np.stack([success,compute,messages],axis=-1)


def run(job):
    scenario, method = job
    strength, price, hard = SCENARIOS[scenario]
    mix = ((1-hard)/2,(1-hard)/2,hard)
    world = World(strength,price,'network',mix)
    learner = ArchiveLearner(world,method,SEEDS,STEPS,.1,50.)
    checkpoints = []
    for step in range(1,STEPS+1):
        learner.update(step-1)
        if step in CHECKPOINTS:
            checkpoints.append(learner.readout().current)
    # Only this evaluation uses the true transition/reward parameters.
    view = learner.readout()
    current = conditional_moments(world,view.current)
    archive = conditional_moments(world,view.archive)
    a = view.current_weight[:,:,None]
    handover = a*current + (1-a)*archive
    tail = np.mean([conditional_moments(world,pi) for pi in checkpoints],axis=0)
    network = solve(world)[1]['ratio']
    large = solve(World(strength,price,'large',mix))[1]['ratio']
    raw_ratio = None
    rows = []
    for name, moments in [('last',current),('handover',handover),('tail8',tail)]:
        success,compute,messages = np.einsum('m,bmv->vb',world.probs,moments)
        cost = compute + price*messages
        ratios = success/cost
        if np.any(ratios>network+1e-9):
            raise ValueError('Evaluated policy exceeds network oracle.')
        if raw_ratio is None:
            raw_ratio = ratios.copy()
        if name=='handover':
            # Cross-check signed-surplus identity in the report.
            reward_diff = (1-a[:,:,0])*(archive[:,:,0]-current[:,:,0])
            cost_diff = (1-a[:,:,0])*((archive[:,:,1]+price*archive[:,:,2])-
                                      (current[:,:,1]+price*current[:,:,2]))
            surplus = ((reward_diff-raw_ratio[:,None]*cost_diff)*world.probs).sum(1)
            np.testing.assert_allclose(ratios-raw_ratio,surplus/cost,atol=1e-12)
        for i,seed in enumerate(SEEDS):
            rows.append(dict(scenario=scenario,method=method,readout=name,seed=seed,
                             episodes=STEPS,strength=strength,communication_price=price,
                             hard_probability=hard,final_ratio=ratios[i],final_success=success[i],
                             hard_success=moments[i,-1,0],compute=compute[i],messages=messages[i],
                             total_cost=cost[i],network_oracle=network,large_oracle=large,
                             cumulative_ratio=learner.reward_sum[i]/learner.cost_sum[i],
                             handover_archive_mass=world.probs @ (1-view.current_weight[i]),
                             hard_archive_mass=1-view.current_weight[i,-1]))
    return rows


def summaries(rows):
    summary, contrasts = [], []
    for sc in SCENARIOS:
        for method in ('SC-WNPG','COLD'):
            groups = {name:sorted((r for r in rows if (r['scenario'],r['method'],r['readout'])==
                                   (sc,method,name)),key=lambda r:r['seed'])
                      for name in ('last','handover','tail8')}
            for name,rr in groups.items():
                for metric in ('final_ratio','hard_success','final_success','compute','messages'):
                    vals = np.array([r[metric] for r in rr])
                    mean,ci = stats(vals)
                    # Lower-tail statistic: mean of lowest ceil(n/10) values.
                    bottom = np.sort(vals)[:int(np.ceil(len(vals)/10))].mean()
                    summary.append(dict(scenario=sc,method=method,readout=name,metric=metric,
                                        seeds=len(vals),mean=mean,ci95_halfwidth=ci,
                                        bottom_decile_mean=bottom,beat_large=sum(
                                            r['final_ratio']>r['large_oracle'] for r in rr)))
            for n1,n0 in (('handover','last'),('tail8','last'),('handover','tail8')):
                for metric in ('final_ratio','hard_success','final_success','compute','messages'):
                    diff = np.array([r[metric]-s[metric] for r,s in
                                     zip(groups[n1],groups[n0],strict=True)])
                    mean,ci = stats(diff)
                    contrasts.append(dict(scenario=sc,method=method,readout=n1,against=n0,
                                          metric=metric,mean=mean,ci95_halfwidth=ci,
                                          improved=sum(diff>1e-10),harmed=sum(diff< -1e-10),
                                          tied=sum(np.abs(diff)<=1e-10),seeds=len(diff)))
    return summary, contrasts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for group in pool.map(run,[(sc,m) for sc in SCENARIOS
                                             for m in ('SC-WNPG','COLD')]) for r in group]
    summary, contrasts = summaries(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    write(args.out/'readout_runs.csv',rows)
    write(args.out/'readout_summary.csv',summary)
    write(args.out/'readout_contrasts.csv',contrasts)


if __name__=='__main__':
    main()
