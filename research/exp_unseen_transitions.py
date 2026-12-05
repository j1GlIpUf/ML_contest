"""Re-estimate personal timing when no two department transitions have recurred."""
import numpy as np
import pandas as pd

from research.exp_department_exception import (clock_basis, evaluate_increment, receipts_by_category,
                                               record_scores, supported_prediction)
from research.exp_phrase_gate import load_cohorts


def states(c):
    raw = receipts_by_category(c)
    keys = ['customer_id', 'age', 'order_id']
    matrix = raw.groupby(keys + ['category']).size().unstack(fill_value=0)
    # Match the incumbent's receipt ordering and modal department.
    return matrix.idxmax(axis=1).rename('department').reset_index().sort_values(keys)


def blocks(c, b):
    g = b.groupby('customer_id', sort=False)
    n = g.size()
    latest = g.department.transform('first')
    b = b.assign(pair=b.department + '/' + g.department.shift(-1))
    max_pair = b.groupby(['customer_id', 'pair']).size().groupby(level=0).max()
    new = b.department.eq(latest).groupby(b.customer_id).sum().eq(1)
    no_pair = (n >= 4) & max_pair.eq(1)
    ids = n.index[no_pair]
    x = clock_basis(c, b[b.customer_id.isin(ids)]).add_prefix('phase_')
    inputs = x.copy()
    inputs['constant'] = 1.
    inputs = inputs.join(x.mul(new.loc[ids], axis=0).add_prefix('novel_'))
    return {'unseen_pairs': (ids, x, 'signed'), 'uplift': (ids, x, 'raise'),
            'novel_last': (ids, inputs, 'signed')}


def run():
    c = load_cohorts()
    jan, record = record_scores(c)
    def recipe(ids, x, direction):
        return lambda history, ref: supported_prediction(c, history, ref, ids, x, direction=direction)
    variants = {name: recipe(*args) for name, args in blocks(c, states(c)).items()}
    evaluate_increment(c, jan, record, variants, 'unseen_transitions')


if __name__ == '__main__':
    run()
