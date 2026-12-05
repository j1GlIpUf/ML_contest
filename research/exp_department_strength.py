"""Estimate the uplift strength from strictly held-out earlier shoppers' forecasts."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.model_selection import KFold

from research.exp_department_exception import evaluate_increment, record_scores, supported_prediction
from research.exp_phrase_gate import load_cohorts
from research.exp_shared_department import profile


def run():
    c = load_cohorts()
    jan, record, original = record_scores(c, include_original=True)
    mask, x = profile(c)
    members = x.index[mask['dominant']]
    prior = pd.concat([jan, original[2], original[3]])
    before = pd.concat(original.values(), verify_integrity=True)
    strengths = {}
    def predict(history, ref):
        eligible = history.index.intersection(members)
        offsets = pd.Series(0., index=eligible)
        for train, valid in KFold(6, shuffle=True, random_state=91).split(eligible):
            a, b = eligible[train], eligible[valid]
            fitted = supported_prediction(c, prior.loc[a], prior.loc[b], members, x, weight=1.)
            offsets.loc[b] = logit(fitted.clip(.001, .999)) - logit(prior.loc[b].clip(.001, .999))
        logits = logit(prior.loc[eligible].clip(.001, .999))
        labels = c.target.loc[eligible]
        # A weak prior around the deployed strength prevents very small cohorts
        # of uplifted shoppers from dictating a large slope.
        def objective(coef):
            z = logits + coef * offsets
            return (np.logaddexp(0., z) - labels * z).sum() + (coef - .65) ** 2
        optimum = minimize_scalar(objective, bounds=(0, 3), method='bounded')
        assert optimum.success
        strengths[len(history)] = float(optimum.x)
        return supported_prediction(c, prior.loc[history.index], before.loc[ref.index],
                                    members, x, weight=optimum.x)
    evaluate_increment(c, jan, record, {'oof_strength': predict}, 'department_strength')
    print('Earlier-cohort size and fitted strength', strengths)


if __name__ == '__main__':
    run()
