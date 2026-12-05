"""Estimate how much the neighbour forecast generalizes on earlier held-out customers."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold
from research.exp_elastic_histories import trial
from research.exp_personal_percentile_peers import space
from research.exp_phrase_gate import load_cohorts


def run():
    c = load_cohorts()
    n, z, _ = space(c)
    valid = n.ge(4).to_numpy()
    month = c.scoring_date.dt.month.to_numpy()
    calibration = {}
    slopes = []
    def predict(history, ref):
        probs = pd.concat([history, ref]).reindex(c.index).to_numpy()
        design = np.column_stack([z, 1.4*logit(probs.clip(.015, .985))])
        fit = c.index.get_indexer(history.index)
        fit = fit[valid[fit]]
        hold = c.index.get_indexer(ref.index)
        hold = hold[valid[hold]]
        def delta(f, q):
            dist, loc = cKDTree(design[f]).query(design[q], k=120, workers=4)
            neighbours = f[loc]
            weights = np.exp(-2*dist)
            prior = probs[neighbours]
            return ((weights*(c.target.to_numpy()[neighbours] - prior)).sum(axis=1)
                    / ((weights*prior*(1-prior)).sum(axis=1)+10))
        if not calibration:
            jan = fit[month[fit] == 1]
            for a, b in KFold(5, shuffle=True, random_state=98).split(jan):
                calibration.update(zip(jan[b], delta(jan[a], jan[b])))
        x = np.array([calibration[i] for i in fit])
        y = c.target.to_numpy()[fit]
        base = logit(probs[fit].clip(.001, .999))
        def reliability(mask):
            def loss(beta):
                p = base[mask] + beta*x[mask]
                return (np.logaddexp(0., p)-y[mask]*p).sum() + 2*(beta-.6)**2
            return minimize_scalar(loss, bounds=(0, 2), method='bounded').x
        shift = delta(fit, hold)
        idx = c.index[hold]
        pooled = reliability(np.ones(len(fit), dtype=bool))
        low = n.iloc[fit].to_numpy() <= 10
        short_weight, long_weight = reliability(low), reliability(~low)
        local = np.where(n.iloc[hold].to_numpy() <= 10, short_weight, long_weight)
        slopes.append((month[hold[0]], short_weight, long_weight))
        offsets = {'pooled_strength': pooled*shift, 'by_length': local*shift}
        if month[hold[0]] < 4:
            calibration.update(zip(hold, shift))
        methods = {}
        for name, correction in offsets.items():
            pred = ref.copy()
            pred.loc[idx] = expit(logit(probs[hold].clip(.001, .999)) + correction)
            methods[name] = pred
        return methods
    trial(c, predict, 'peer_reliability')
    print(pd.DataFrame(slopes, columns=['month', 'weight_4_to_10', 'weight_11_plus']).round(4).to_string(index=False))


if __name__ == '__main__':
    run()
