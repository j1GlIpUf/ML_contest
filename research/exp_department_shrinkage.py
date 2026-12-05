"""Re-estimate the existing department correction on past customers, retaining rank protection."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.model_selection import KFold

from research.exp_department_exception import record_scores, supported_prediction
from research.exp_department_extension import confirmation
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_pure_department_donor import predictor
from research.exp_shared_department import profile


def make_predictor(c):
    jan, supported, original = record_scores(c, include_original=True)
    mask, features = profile(c)
    members = features.index[mask['dominant']]
    prior = pd.concat([jan, original[2], original[3]])
    donor = predictor(c)

    def predict(history, ref):
        month = c.scoring_date.loc[ref.index[0]].month
        eligible = history.index.intersection(members)
        offsets = pd.Series(0., index=eligible)
        for train, valid in KFold(6, shuffle=True, random_state=91).split(eligible):
            a, b = eligible[train], eligible[valid]
            fitted = supported_prediction(c, prior.loc[a], prior.loc[b], members, features, weight=1.)
            offsets.loc[b] = logit(fitted.clip(.001, .999)) - logit(prior.loc[b].clip(.001, .999))
        logits = logit(prior.loc[eligible].clip(.001, .999))
        labels = c.target.loc[eligible]

        def loss(coef):
            z = logits + coef * offsets
            return (np.logaddexp(0., z) - labels * z).sum() + (coef - .65) ** 2

        optimum = minimize_scalar(loss, bounds=(0, 3), method='bounded')
        assert optimum.success
        base = original[month].loc[ref.index]
        base_logits = logit(base.clip(.001,.999))
        signal = (logit(supported[month].loc[ref.index].clip(.001,.999))-base_logits)/.65
        active = signal.abs() > 1e-12
        variants = {}
        # Taper movement toward the cross-fitted slope on the log scale.
        for name, fraction in [('quarter', .25), ('half', .5), ('full', 1.)]:
            coef = .825 * (optimum.x / .825) ** fraction
            adjusted = base.copy()
            adjusted.loc[active] = expit((base_logits+coef*signal).loc[active])
            donor_scores = donor(history,adjusted)['combined']
            inside = adjusted.nlargest(round(.15*len(ref)), keep='first').index
            ordered = donor_scores.loc[inside].sort_values(kind='stable').index
            adjusted.loc[ordered] = np.sort(adjusted.loc[inside].to_numpy())
            variants[name] = adjusted
        print(f'Month {month}: prior-customer fitted strength {optimum.x:.3f}', flush=True)
        return variants

    return predict


def run():
    c = load_cohorts()
    trial(c,make_predictor(c),'department_shrinkage',reference=confirmation)


if __name__ == '__main__':
    run()
