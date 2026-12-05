"""Measure whether a time interval following a large basket has a different predictive value."""
import numpy as np
import pandas as pd
from research.exp_department_exception import receipts_by_category, supported_prediction
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts


def weighted_periods(b, weights):
    v = b.loc[b.gap.notna(), ['customer_id','gap']].copy()
    v['mass'] = weights.loc[v.index].astype(int)
    v = v.sort_values(['customer_id','gap'])
    g = v.groupby('customer_id',sort=False)
    running = g.mass.cumsum()
    total = g.mass.transform('sum')
    # Exact median of the replicated intervals, including both middle
    # observations for even totals. Unit weights recover the normal median.
    left = v[running >= (total+1)//2].groupby('customer_id').gap.first()
    right = v[running >= total//2+1].groupby('customer_id').gap.first()
    return (left+right)/2


def features(c):
    raw = receipts_by_category(c)
    keys = ['customer_id','age','order_id']
    b = raw.groupby(keys).agg(units=('product_id','size'), groups=('category2','nunique')).reset_index()
    b = b.sort_values(keys,ascending=[True,False,True])
    g = b.groupby('customer_id',sort=False)
    b['gap'] = -g.age.diff()
    n = g.size()
    age = g.age.min()
    typical = g.gap.median()
    h = (c.scoring_date + pd.DateOffset(months=3) - c.scoring_date).dt.days.reindex(age.index)
    def phases(period):
        day = (90*(period.reindex(n.index)-age)/h).to_numpy()[:,None]
        return np.nan_to_num(np.exp(-.5*((day-np.array([0,20,45,70,90]))/np.array([9,14,22,14,9]))**2))
    baseline = phases(typical)
    pieces = {}
    for key in ['units','groups']:
        for side, w in [('before',g[key].shift()), ('after',b[key])]:
            period = weighted_periods(b,w)
            pieces[key+'_'+side] = pd.DataFrame(phases(period)-baseline,index=n.index).add_prefix(key+'_'+side+'_')
    return n,pieces


def run():
    c = load_cohorts()
    n, pieces = features(c)
    ids = n.index[n.between(3,15)]
    def predict(history,ref):
        blocks = {'units': pieces['units_before'].join(pieces['units_after']),
                  'groups': pieces['groups_before'].join(pieces['groups_after'])}
        return {key:supported_prediction(c,history,ref,ids,block,direction='signed') for key,block in blocks.items()}
    trial(c,predict,'weighted_order_gaps')


if __name__ == '__main__':
    run()
