"""Contrast department recurrence with shuffled dates and sequences in the same history."""
import numpy as np

from research.exp_ambiguous_baskets import forecasts
from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark, evaluate
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features, rerank


def contrasts(age,counts,horizon):
    state = counts.argmax(axis=1)
    fixed = forecasts(age,state[None,:],horizon)[0]
    # Use identical draws for equal-length histories, independently of labels.
    rng = np.random.default_rng(480+len(age))
    reps = 64
    indices = rng.random((reps,len(age)-1)).argsort(axis=1)
    shuffled = np.column_stack([np.full(reps,state[0]),state[1:][indices]])
    simulated = forecasts(age,shuffled,horizon)
    # Keep recency and the multiset of gaps exactly fixed while permuting gaps.
    timing = np.column_stack([np.zeros(reps),np.diff(age)[indices].cumsum(axis=1)])+age[0]
    typical = np.median(np.diff(age))
    band = lambda due: np.exp(-.5*((due-horizon/2)/22)**2)
    time_delta = []
    for k in (1,2,3):
        positions = np.arange(1,len(age)-k+1)
        match = np.all(state[positions[:,None]+np.arange(k)]==state[:k],axis=1)
        weights = match/(1+match.sum())
        for offset,dist in [(0,timing[:,positions]-timing[:,positions-1]-age[0]),
                            (1,typical-timing[:,positions-1])]:
            null = band(dist)@weights
            observed = fixed[3+3*(k-1)+offset]
            time_delta.extend([observed-null.mean(),null.std()])
    return np.r_[clock(age,counts,horizon),fixed[2:]-simulated[:,2:].mean(axis=0),
                 simulated[:,2:].std(axis=0),time_delta]


def run():
    c = load_cohorts()
    gates,controls = benchmark(c)
    raw = features(c,contrasts,(4,15)).add_prefix('coef_')
    baseline = raw.iloc[:,:12].join(matrices(c,(4,15))['receipt'])
    def recipe(extra):
        data = baseline.join(extra)
        return lambda past,ref,gate: rerank(data,c.target,past.index,past,gate)
    evaluate(c,{'departments':recipe(raw.iloc[:,12:30]),'gaps':recipe(raw.iloc[:,30:]),
                'both':recipe(raw.iloc[:,12:])},'sequence_null',gates,controls)


if __name__=='__main__':
    run()
