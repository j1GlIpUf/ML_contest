"""Audit the checkout candidate and previous public reversal under April covariate shift."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from research.exp_april_shift import weighted_ap
from research.exp_department_exception import receipts_by_category, record_scores, supported_prediction
from research.exp_department_streak import features as streak_features
from research.exp_personal_gap_states import RESULTS, score
from research.exp_phrase_gate import load_cohorts
from research.exp_shared_department import profile
from research.exp_split_checkout import checkout_features
from research.paired_validation import public_sized_comparison


def covariates(c):
    r = receipts_by_category(c)
    b = r.groupby(['customer_id', 'age', 'order_id']).agg(units=('paid_price', 'size'),
                value=('paid_price', 'sum'), discount=('discount_percent', 'mean')).reset_index()
    g = b.groupby('customer_id', sort=False)
    z = g.agg(orders=('age', 'size'), days=('age', 'nunique'), recency=('age', 'min'),
              history=('age', 'max'), spend=('value', 'mean'), units=('units', 'mean'),
              discounts=('discount', 'mean'))
    z['gap'] = g.age.diff().groupby(b.customer_id).median()
    z['categories'] = r.groupby('customer_id').category.nunique()
    return z


def transport(source, april):
    x = pd.concat([source, april], verify_integrity=True)
    label = np.r_[np.zeros(len(source)), np.ones(len(april))]
    prob = np.zeros(len(x))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=582).split(x, label):
        m = LGBMClassifier(n_estimators=100, num_leaves=12, min_child_samples=100,
                           n_jobs=4, reg_lambda=12, verbosity=-1, random_state=582)
        m.fit(x.iloc[a], label[a])
        prob[b] = m.predict_proba(x.iloc[b])[:, 1]
    odds = prob[:len(source)] / (1 - prob[:len(source)])
    return np.clip(odds, .2, 5), roc_auc_score(label, prob)


def run():
    c = load_cohorts()
    jan, record, original = record_scores(c, include_original=True)
    mask, phase = profile(c)
    steady = phase.index[mask['dominant']]
    recent, clocks = streak_features(c)['clock_change']
    n, valid, x = checkout_features(c)
    focus = n.index[valid & n.between(4, 7)]
    dom = covariates(c).join(x)
    historical, old_history = jan, jan
    rows = []
    for month in (2, 3):
        base, old = record[month], original[month]
        weights, auc = transport(dom.loc[base.index], dom.loc[record[4].index])
        y = c.target.loc[base.index]
        checkout = np.minimum(base, supported_prediction(c, historical, base, focus, x, direction='signed'))
        failed = supported_prediction(c, old_history, old, steady, phase, weight=.825)
        switched = supported_prediction(c, historical, base, recent, clocks, direction='signed')
        idx = base.index.intersection(recent)
        failed.loc[idx] = switched.loc[idx]
        for name, pred, report, variant in [('checkout', checkout, 'split_checkout', 'short_medium'),
                                             ('previous', failed, 'department_clocks', 'persistent_and_recent')]:
            expected = pd.read_csv(RESULTS / f'{report}.csv').query('variant == @variant and month == @month').iloc[0]
            ap, k = score(y, pred)
            assert abs(ap - expected.ap20) < 1e-12 and k == expected.buyers
            sim = public_sized_comparison(y, base, pred, repetitions=2400, seed=804)
            w_base = weighted_ap(y, base, weights)
            w_new = weighted_ap(y, pred, weights)
            rows.append(dict(month=month, candidate=name, delta=ap-score(y, base)[0], weighted_base=w_base,
                             weighted_ap=w_new, weighted_delta=w_new-w_base, domain_auc=auc,
                             subset_p025=sim['delta_p025'], subset_p975=sim['delta_p975'],
                             subset_win=sim['fraction_improved']))
        historical = pd.concat([historical, base])
        old_history = pd.concat([old_history, old])
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / 'checkout_transfer.csv', index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    run()
