"""Let basket evidence move customers across the boundary of their history-length group."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark, evaluate
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features


def run():
    c = load_cohorts()
    gates,controls = benchmark(c)
    bounds = (4,15)
    x = features(c,clock,bounds).add_prefix('clock_').join(matrices(c,bounds)['receipt'])
    def predict(past,control,gate,mode):
        fit = past.index.intersection(x.index)
        p = past.loc[fit]
        variance = (p*(1-p)).clip(lower=.025)
        model = Ridge(alpha=16).fit(x.loc[fit],(c.target.loc[fit]-p)/variance,
                                    sample_weight=variance*(.3+.7*expit((p-.55)*12)))
        ranks = gate.rank(ascending=False,method='first')
        extended = mode=='wide_band'
        eligible = ranks.between(750 if extended else 1501,10000 if extended else 7500)
        ids = gate.index[eligible].intersection(x.index)
        offset = model.predict(x.loc[ids])
        initial = logit(gate.loc[ids].clip(.001,.999))
        result = gate.copy()
        if mode=='cross_group':
            # Estimate the usual log-odds adjustment at this propensity on fit
            # rows, so a group-wide offset does not displace other customers.
            train_offset = model.predict(x.loc[fit])
            centers = np.linspace(0,1,51)
            w = np.exp(-.5*((p.to_numpy()[:,None]-centers)/.04)**2)
            expected = (train_offset@w)/w.sum(axis=0).clip(1e-8)
            free = initial+.7*(offset-np.interp(gate.loc[ids],centers,expected))
            # Retain half the incumbent's slot constraint.
            result.loc[ids] = expit(.5*free+.5*logit(control.loc[ids].clip(.001,.999)))
        else:
            weight = 1.25 if mode=='stronger' else .7
            adjusted = initial+weight*offset
            result.loc[adjusted.sort_values(kind='stable').index] = np.sort(gate.loc[ids].to_numpy())
        return result
    def recipe(mode):
        return lambda past,control,gate: predict(past,control,gate,mode)
    evaluate(c,{name:recipe(name) for name in ['stronger','wide_band','cross_group']},
             'basket_boundary',gates,controls)


if __name__=='__main__':
    run()
