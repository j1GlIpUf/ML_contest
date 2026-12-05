"""Measure overprediction when only the distinct-shopping-day clock points into the quarter."""
import numpy as np
import pandas as pd
from scipy.special import expit
from research.exp_department_exception import evaluate_increment, record_scores, supported_prediction
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts


def checkout_features(c):
    b = pd.read_parquet(ROOT / 'orders.parquet', columns=['customer_id', 'order_id', 'order_date']).drop_duplicates('order_id')
    b['age'] = (b.customer_id.map(c.scoring_date) - pd.to_datetime(b.order_date)).dt.days
    b = b[b.age >= 14].sort_values(['customer_id', 'age', 'order_id'])
    daily = b.drop_duplicates(['customer_id', 'age'])
    def clock(receipts):
        g = receipts.groupby('customer_id', sort=False)
        return g.age.diff().groupby(receipts.customer_id).median() - g.age.min()
    horizon = (c.scoring_date + pd.DateOffset(months=3) - c.scoring_date).dt.days
    order_phase = 90 * clock(b) / horizon
    day_phase = 90 * clock(daily) / horizon
    counts = b.groupby('customer_id').size()
    days = daily.groupby('customer_id').size()
    eligible = (days < counts) & (days >= 2)
    # Both terms are high only when combining orders on the same day turns
    # a forecast outside the central part of the quarter into one inside it.
    day_inside = expit((30 - (day_phase - 45).abs()) / 6)
    order_outside = expit(((order_phase - 45).abs() - 40) / 6)
    conflict = day_inside * order_outside
    x = pd.DataFrame({'conflict': conflict, 'early': conflict * (order_phase < 0),
                      'duplicate_fraction': conflict * (1 - days / counts)}, index=counts.index).fillna(0)
    return counts, eligible, x


def run():
    c = load_cohorts()
    jan, record = record_scores(c)
    n, valid, x = checkout_features(c)
    def recipe(low, high):
        ids = n.index[valid & n.between(low, high)]
        def predict(history, ref):
            signed = supported_prediction(c, history, ref, ids, x, direction='signed')
            return np.minimum(signed, ref)
        return predict
    evaluate_increment(c, jan, record, {'medium': recipe(4, 15), 'short_medium': recipe(4, 7),
                                        'all_lengths': recipe(2, n.max())}, 'split_checkout')


if __name__ == '__main__':
    run()
