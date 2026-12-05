"""Estimate different clock errors before and after a shopper switches department."""
import numpy as np
import pandas as pd

from research.exp_department_exception import (clock_basis, evaluate_increment, receipts_by_category,
                                               record_scores, supported_prediction)
from research.exp_phrase_gate import load_cohorts


def design(c):
    keys = ['customer_id', 'age', 'order_id']
    raw = receipts_by_category(c)
    counts = raw.groupby(keys + ['category']).size().unstack(fill_value=0)
    b = counts.idxmax(axis=1).rename('department').reset_index()
    sizes = b.groupby(['customer_id', 'department']).size().unstack(fill_value=0)
    n = sizes.sum(axis=1)
    ids = n.index[(n >= 4) & (n - sizes.max(axis=1)).eq(1)]
    b = b[b.customer_id.isin(ids)].copy()
    keep = b.department.eq(b.customer_id.map(sizes.idxmax(axis=1)))
    special = b[~keep].set_index('customer_id').age
    recency = b.groupby('customer_id').age.min()
    latest = special.eq(recency).loc[ids]
    distance = np.exp(-(special - recency).loc[ids] / 60)
    general = clock_basis(c, b)
    primary = clock_basis(c, b[keep])
    base = general.add_prefix('all_').join(primary.add_prefix('primary_'))
    base['intercept'] = 1.
    local = base.join(base.mul(distance, axis=0).add_prefix('recent_'))
    return {'pooled': (ids, base), 'recency': (ids, local), 'latest': (ids[latest], base)}


def run():
    c = load_cohorts()
    jan, record = record_scores(c)
    def recipe(ids, x):
        return lambda history, ref: supported_prediction(c, history, ref, ids, x, direction='signed')
    variants = {name: recipe(ids, x) for name, (ids, x) in design(c).items()}
    evaluate_increment(c, jan, record, variants, 'exception_position')


if __name__ == '__main__':
    run()
