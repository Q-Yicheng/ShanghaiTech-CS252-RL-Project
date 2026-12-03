"""Checks against hand-counted fictitious data and the stored fresh-seed comparisons."""
import csv
from pathlib import Path

import numpy as np

from decode import fit, decode_policy
from world import World


class PublicRules:
    def __init__(self, states,mask,price):
        self.states,self.mask,self.price = states,mask,price

    def __getattr__(self,key):
        raise AssertionError(f"Attempted access to a nonpublic model field: {key}")


def check_fit():
    world = World()
    rules = PublicRules(tuple(world.states),world.mask.copy(),world.price)
    M,S,A = 3,len(rules.states),4
    n = np.zeros((M,S,A),int)
    r = n.copy()
    N = np.zeros((M,S,A,S+1),int)
    ix = {t:i for i,t in enumerate(rules.states)}
    # Two type-0 trajectories: failed A then successful A and submission;
    # successful A then submission. One type-1 request submits immediately.
    traces = [(0,[(1,(1,0,1),0),(1,(2,1,1),0),(0,None,1)]),
              (0,[(1,(1,1,1),0),(0,None,0)]),
              (1,[(0,None,1)])]
    for m,trace in traces:
        s=0
        for a,t,reward in trace:
            sp=ix[t] if t is not None else -1
            n[m,s,a]+=1
            r[m,s,a]+=reward
            N[m,s,a,sp]+=1
            s=sp
    snapshot=[x.copy() for x in (n,r,N)]
    for pooled in (True,False):
        model,coverage=fit(rules,n,r,N,pooled=pooled)
        np.testing.assert_allclose(model.probs,[2/3,1/3,0])
        # Pooled progress j=0, A succeeds on 2 of 3 trials. Unpooled
        # initial A succeeds once in 2 attempts.
        expected = 2.5/4 if pooled else 1.5/3
        np.testing.assert_allclose(model.P[0,0,1,ix[(1,1,1)]],expected)
        # On progress=1 pooled submission succeeds on 1/2. Unpooled
        # submission from stage-1 success has 0/1.
        expected = 1.5/3 if pooled else .5/2
        np.testing.assert_allclose(model.R[0,ix[(1,1,1)],0],expected)
        np.testing.assert_allclose(model.R[2,0,0],.5)
        assert coverage['groups'] == (21 if pooled else 63)
        assert coverage['minimum_visits'] == 0
        policy,_,_ = decode_policy(rules,n,r,N,pooled=pooled)
        assert rules.mask[np.arange(S),policy].all()
        for datum,old in zip((n,r,N),snapshot,strict=True):
            np.testing.assert_array_equal(datum,old)
    print('Guarded public API, Jeffreys estimates, empty groups, support and data immutability passed.')


def check_results():
    path=Path(__file__).resolve().parents[1]/'results'
    with (path/'decode_runs.csv').open() as f:
        rows=list(csv.DictReader(f))
    with (path/'decode_contrasts.csv').open() as f:
        contrasts=list(csv.DictReader(f))
    paired={(r['scenario'],r['episodes'],r['seed'],r['readout']):r for r in rows}
    assert len(paired)==len(rows)==5*2*64*3
    seeds=range(41001,41065)
    for r in contrasts:
        diff=[]
        for seed in seeds:
            key=(r['scenario'],r['episodes'],str(seed))
            a,b=paired[key+(r['readout'],)],paired[key+(r['against'],)]
            assert a['cumulative_ratio']==b['cumulative_ratio']
            diff.append(float(a[r['metric']])-float(b[r['metric']]))
        diff=np.array(diff)
        np.testing.assert_allclose(diff.mean(),float(r['mean']),atol=1e-14)
        assert (diff>1e-12).sum()==int(r['higher'])
        assert (diff< -1e-12).sum()==int(r['lower'])
        assert (abs(diff)<=1e-12).sum()==int(r['tied'])
    print(f'{len(rows)} readouts and {len(contrasts)} paired contrasts agree with their raw records.')


if __name__=='__main__':
    check_fit()
    check_results()
