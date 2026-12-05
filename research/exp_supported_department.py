"""Shrink a common-department adjustment using delete-group jackknife uncertainty."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from research.exp_family_revisits import benchmark, evaluate
from research.exp_personal_gap_states import OOF
from research.exp_phrase_gate import load_cohorts
from research.exp_shared_department import profile


def run():
    c = load_cohorts()
    gates, controls = benchmark(c)
    jan = pd.concat([pd.read_parquet(OOF / f'january_fold_{i}.parquet').quarters for i in range(5)])
    baseline = pd.concat([jan, controls[2], controls[3]])
    masks, x = profile(c)
    members = x.index[masks['dominant']]
    def recipe(only_raise):
        def predict(past, ref, gate):
            fit, hold = past.index.intersection(members), ref.index.intersection(members)
            def estimate(ids, alpha):
                p = baseline.loc[ids].clip(.001, .999)
                variance = (p * (1 - p)).clip(lower=.035)
                model = Ridge(alpha=alpha, fit_intercept=False).fit(x.loc[ids], (c.target.loc[ids] - p) / variance,
                                                                    sample_weight=variance)
                return model.predict(x.loc[hold])
            full = estimate(fit, 5)
            folds = KFold(8, shuffle=True, random_state=772)
            replicate = np.stack([estimate(fit[a], 5 * len(a) / len(fit)) for a, _ in folds.split(fit)])
            error = np.sqrt((len(replicate) - 1) * replicate.var(axis=0))
            stable = np.sign(full) * np.maximum(0, abs(full) - error)
            if only_raise:
                stable = stable.clip(min=0)
            pred = ref.copy()
            pred.loc[hold] = expit(logit(ref.loc[hold].clip(.001, .999)) + .65 * stable)
            return pred
        return predict
    evaluate(c, {'supported': recipe(False), 'supported_uplift': recipe(True)},
             'supported_department', gates, controls, export_trial=True)


if __name__ == '__main__':
    run()
