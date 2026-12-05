"""Transfer calibration errors among shoppers at comparable personal waiting-time percentiles."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.spatial import cKDTree
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_unseen_transitions import states


def space(c):
    b = states(c)
    g = b.groupby('customer_id', sort=False)
    n = g.size().loc[c.index]
    gap = g.age.diff()
    typical = gap.groupby(b.customer_id).median().reindex(c.index)
    recency = g.age.min().reindex(c.index)
    span = g.age.max().reindex(c.index) - recency
    ncat = g.department.nunique().reindex(c.index)
    z = np.column_stack([np.log(n), np.log1p(recency), np.arcsinh(((typical-recency-45)/25).fillna(0)),
                         np.log1p(span)/2, np.log(ncat)])
    # Smooth right-tail estimates avoid ties from same-day checkouts. Exclude
    # the terminal uncompleted gap from counts in the empirical distribution.
    horizon = (c.scoring_date + pd.DateOffset(months=3) - c.scoring_date).dt.days
    def tail(offset):
        boundary = b.customer_id.map(recency + offset)
        mass = expit((gap-boundary) / 7)
        return (mass.groupby(b.customer_id).sum().reindex(c.index) + 1) / (n + 1)
    survived = tail(-14)
    now = tail(0)
    end = tail(horizon)
    ranks = np.column_stack([survived, (now-end) / survived.clip(lower=.02), now])
    return n, z, ranks


def run():
    c = load_cohorts()
    n, z, ranks = space(c)
    def predict(history, ref):
        fit = c.index.get_indexer(history.index[n.loc[history.index] >= 4])
        query = c.index.get_indexer(ref.index[n.loc[ref.index] >= 4])
        probs = pd.concat([history, ref]).reindex(c.index).to_numpy()
        y = c.target.to_numpy()
        residuals = y - probs
        base = np.column_stack([z, 1.4*logit(probs.clip(.015, .985))])
        design = np.column_stack([base, 1.4*ranks])
        tree = cKDTree(design[fit])
        methods = {name: ref.copy() for name in ('percentile', 'stable', 'centred')}
        # Estimate each training month's average probability error near this
        # score. Only the excess local error transfers in the centred variant.
        centred = residuals.copy()
        grid = np.linspace(.015, .985, 101)
        for month in np.unique(c.scoring_date.iloc[fit].dt.month):
            rows = fit[c.scoring_date.iloc[fit].dt.month.to_numpy() == month]
            weights = np.exp(-.5 * ((probs[rows, None]-grid)/.04)**2)
            correction = (residuals[rows] @ weights) / (weights.sum(axis=0) + 25)
            centred[rows] -= np.interp(probs[rows], grid, correction)
        for start in range(0, len(query), 300):
            q = query[start:start+300]
            distance, candidates = tree.query(design[q], k=120, workers=4)
            neighbours = fit[candidates]
            w = np.exp(-2*distance)
            info = (w * (probs[neighbours]*(1-probs[neighbours]))).sum(axis=1) + 10
            grad = (w*residuals[neighbours]).sum(axis=1)
            err = np.sqrt(((w*residuals[neighbours])**2).sum(axis=1))
            shifts = {'percentile': grad, 'stable': np.sign(grad)*np.maximum(0, abs(grad)-err),
                      'centred': (w*centred[neighbours]).sum(axis=1)}
            for name, shift in shifts.items():
                methods[name].loc[c.index[q]] = expit(logit(probs[q].clip(.001, .999)) + .6*shift/info)
        return methods
    trial(c, predict, 'personal_percentile_peers')


if __name__ == '__main__':
    run()
