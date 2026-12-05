"""Shrink changes of rank when past training samples disagree about basket evidence."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.linear_model import Ridge

from research.exp_basket_return import clock
from research.exp_family_revisits import benchmark,evaluate
from research.exp_phrase_gate import load_cohorts
from research.exp_similar_items import matrices
from research.exp_tempo_replay import features


def run():
    c = load_cohorts()
    gates,controls = benchmark(c)
    bounds = (4,15)
    x = features(c,clock,bounds).add_prefix('clock_').join(matrices(c,bounds)['receipt'])
    cache = {}
    def changes(past,gate):
        fit = past.index.intersection(x.index)
        p = past.loc[fit]
        var = (p*(1-p)).clip(lower=.025)
        w = var*(.3+.7*expit((p-.55)*12))
        y = (c.target.loc[fit]-p)/var
        slots = gate.index[gate.rank(ascending=False,method='first').between(1501,7500)].intersection(x.index)
        model=Ridge(alpha=16).fit(x.loc[fit],y,sample_weight=w)
        # Remove the local average feature vector, so uncertainty in a shared
        # intercept or a smooth calibration slope cannot masquerade as rank uncertainty.
        centers = np.linspace(0,1,51)
        smooth = np.exp(-.5*((p.to_numpy()[:,None]-centers)/.05)**2)
        centers_x = (smooth.T@x.loc[fit].to_numpy())/smooth.sum(axis=0)[:,None].clip(1e-8)
        typical = np.column_stack([np.interp(gate.loc[slots],centers,z) for z in centers_x.T])
        diff = x.loc[slots].to_numpy()-typical
        local = diff@model.coef_
        expected = typical@model.coef_+model.intercept_
        rng=np.random.default_rng(1024)
        draws=[]
        for _ in range(32):
            weight = w*rng.exponential(size=len(y))
            draws.append(Ridge(alpha=16).fit(x.loc[fit],y,sample_weight=weight).coef_)
        se = (diff@np.array(draws).T).std(axis=1,ddof=1)
        return slots,expected,local,se
    def recipe(mode):
        def predict(past,control,gate):
            if len(past) not in cache:
                cache[len(past)]=changes(past,gate)
            ids,expected,local,se=cache[len(past)]
            if mode=='uniform':
                factor=.65
            else:
                factor=local**2/(local**2+se**2+1e-8)
                if mode=='partial':
                    factor=.5+.5*factor
            raw=logit(gate.loc[ids].clip(.001,.999))+.7*(expected+local*factor)
            p=gate.copy()
            p.loc[raw.sort_values(kind='stable').index]=np.sort(gate.loc[ids].to_numpy())
            return p
        return predict
    evaluate(c,{key:recipe(key) for key in ['uniform','partial','adaptive']},
             'basket_uncertainty',gates,controls)


if __name__=='__main__':
    run()
