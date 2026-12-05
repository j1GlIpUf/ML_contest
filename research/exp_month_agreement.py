"""Estimate local forecast errors separately in each earlier monthly cohort."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.spatial import cKDTree
from research.exp_elastic_histories import trial
from research.exp_personal_percentile_peers import space
from research.exp_phrase_gate import load_cohorts


def predictor(c):
    n, z, _ = space(c)
    def predict(history, ref):
        fit = c.index.get_indexer(history.index[n.loc[history.index] >= 4])
        hold = c.index.get_indexer(ref.index[n.loc[ref.index] >= 4])
        p = pd.concat([history, ref]).reindex(c.index).to_numpy()
        design = np.column_stack([z, 1.4*logit(p.clip(.015, .985))])
        error = c.target.to_numpy() - p
        month = c.scoring_date.iloc[fit].dt.month.to_numpy()
        cohorts = [fit[month==m] for m in np.unique(month)]
        if len(cohorts) == 1:
            cohorts = np.array_split(np.random.default_rng(6921).permutation(fit), 2)
        offsets = []
        for source in cohorts:
            tree = cKDTree(design[source])
            distance, nbr = tree.query(design[hold], k=min(120, len(source)), workers=4)
            neighbours = source[nbr]
            w = np.exp(-2*distance)
            info = (w*p[neighbours]*(1-p[neighbours])).sum(axis=1) + 10
            offsets.append((w*error[neighbours]).sum(axis=1) / info)
        offsets = np.stack(offsets)
        mean = offsets.mean(axis=0)
        lower = np.maximum(0, offsets.min(axis=0)) + np.minimum(0, offsets.max(axis=0))
        corrections = {'cohort_mean': mean, 'agreement': lower, 'half_agreement': (lower+mean)/2}
        methods = {}
        for name, shift in corrections.items():
            pred = ref.copy()
            pred.loc[c.index[hold]] = expit(logit(p[hold].clip(.001, .999)) + .6*shift)
            methods[name] = pred
        return methods
    return predict


def run():
    c = load_cohorts()
    trial(c, predictor(c), 'month_agreement')


if __name__ == '__main__':
    run()
