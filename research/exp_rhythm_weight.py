"""Estimate how much basket evidence matters at different levels of cadence regularity."""
import numpy as np
from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark, evaluate
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features, rerank


def profile(age, counts, horizon):
    gap = np.diff(age)
    typical = np.median(gap)
    spread = np.median(np.abs(gap-typical))
    # A clock with typical error close to half the forecast period gives little
    # information about which side of a quarter boundary the purchase falls on.
    tight = np.exp(-spread/(horizon/3))
    due = typical-age[0]
    middle = np.exp(-.5*((due-horizon/2)/(horizon/4))**2)
    return np.r_[clock(age,counts,horizon),2*tight-1,2*middle-1]


def run():
    c = load_cohorts()
    gates,controls = benchmark(c)
    bounds = (4,15)
    p = features(c,profile,bounds)
    core = p.iloc[:,:12].add_prefix('clock_').join(matrices(c,bounds)['receipt'])
    def trial(modifier):
        extra = core.mul(modifier,axis=0).add_prefix('conditional_')
        x = core.join(extra)
        return lambda past,ref,gate:rerank(x,c.target,past.index,past,gate)
    evaluate(c,{'regularity':trial(p.iloc[:,12]),'quarter_phase':trial(p.iloc[:,13]),
                'history_length':trial(p.iloc[:,11])},'rhythm_weight',gates,controls,export_trial=True)


if __name__=='__main__':
    run()
