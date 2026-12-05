"""Average clock disagreement over feasible levels of same-day consolidation."""
from math import comb

import numpy as np
import pandas as pd
from scipy.special import expit
from research.exp_department_exception import evaluate_increment, record_scores, supported_prediction
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts
from research.exp_split_checkout import checkout_features


def partial_features(c):
    n, valid, x = checkout_features(c)
    members = n.index[valid & n.between(4, 7)]
    raw = pd.read_parquet(ROOT / 'orders.parquet', columns=['customer_id', 'order_id', 'order_date']).drop_duplicates('order_id')
    raw = raw[raw.customer_id.isin(members)].copy()
    raw['age'] = (raw.customer_id.map(c.scoring_date) - pd.to_datetime(raw.order_date)).dt.days
    raw = raw[raw.age >= 14].sort_values(['customer_id', 'age', 'order_id'])
    horizons = (c.scoring_date + pd.DateOffset(months=3) - c.scoring_date).dt.days
    records = []
    for customer, orders in raw.groupby('customer_id', sort=False):
        age = orders.age.to_numpy()
        gaps = np.diff(age)
        positive = gaps[gaps > 0]
        zeros = len(gaps) - len(positive)
        horizon = horizons.loc[customer]
        due = np.array([np.median(np.r_[positive, np.zeros(k)]) - age[0] for k in range(zeros + 1)])
        centered = abs(90 * due / horizon - 45)
        outside = expit((centered[-1] - 40) / 6)
        conflict = expit((30 - centered) / 6) * outside
        # Independently keeping each zero interval with probability 1/2
        # gives a binomial weight for the number of zeros retained.
        mass = np.array([comb(zeros, k) for k in range(zeros + 1)]) / 2**zeros
        records.append((customer, mass @ conflict, conflict[:-1].max(), (len(age) % 2) * conflict[0]))
    extra = pd.DataFrame(records, columns=['customer_id', 'mean', 'peak', 'odd']).set_index('customer_id')
    return members, x.loc[members].join(extra)


def run():
    c = load_cohorts()
    jan, record = record_scores(c)
    ids, x = partial_features(c)
    def recipe(block):
        def predict(history, ref):
            signed = supported_prediction(c, history, ref, ids, block, direction='signed')
            return np.minimum(signed, ref)
        return predict
    evaluate_increment(c, jan, record, {'consolidation': recipe(x.drop(columns='odd')),
                                        'order_parity': recipe(x)}, 'partial_checkout')


if __name__ == '__main__':
    run()
