"""Estimate a clock after a shopper settles into a consecutive run of one department."""
import numpy as np
import pandas as pd

from research.exp_department_exception import (clock_basis, evaluate_increment, receipts_by_category,
                                               record_scores, supported_prediction)
from research.exp_phrase_gate import load_cohorts


def features(c):
    raw = receipts_by_category(c)
    keys = ['customer_id', 'age', 'order_id']
    counts = raw.groupby(keys + ['category']).size().unstack(fill_value=0)
    b = counts.idxmax(axis=1).rename('department').reset_index()
    group = b.groupby('customer_id', sort=False)
    first = group.department.transform('first')
    # A same-day mixed purchase has no observable within-day order. Exclude that
    # cutoff day entirely when defining the start of the new streak.
    different = b[b.department != first].groupby('customer_id').age.min()
    recent = b[b.age < b.customer_id.map(different)].copy()
    levels = recent.groupby('customer_id').agg(n=('age', 'size'), days=('age', 'nunique'))
    ids = levels.index[(levels.n >= 3) & (levels.days >= 2)]
    recent = recent[recent.customer_id.isin(ids)]
    local = clock_basis(c, recent)
    all_orders = clock_basis(c, b[b.customer_id.isin(ids)])
    joint = local.add_prefix('new_').join(all_orders.add_prefix('all_'))
    return {'recent_clock': (ids, local), 'clock_change': (ids, joint),
            'four_receipts': (ids[levels.n.loc[ids] >= 4], joint)}


def run():
    c = load_cohorts()
    jan, record = record_scores(c)
    def recipe(ids, x):
        return lambda history, ref: supported_prediction(c, history, ref, ids, x, direction='signed')
    variants = {name: recipe(ids, x) for name, (ids, x) in features(c).items()}
    evaluate_increment(c, jan, record, variants, 'department_streak')


if __name__ == '__main__':
    run()
