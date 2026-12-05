"""Estimate posterior support for a shopper's median interval landing inside the quarter."""
import numpy as np
import pandas as pd
from scipy.special import betainc,expit
from research.exp_department_exception import receipts_by_category,supported_prediction
from research.exp_elastic_histories import trial
from research.exp_phrase_gate import load_cohorts
from research.exp_precision_buffer import baseline,order_band


def features(c):
    raw = receipts_by_category(c)
    keys = ['customer_id','age','order_id']
    v = raw.groupby(keys+['category']).size().unstack(fill_value=0)
    b = v.idxmax(axis=1).rename('cat').reset_index().sort_values(keys)
    g = b.groupby('customer_id',sort=False)
    n = g.size()
    age = g.age.min()
    h = (c.scoring_date+pd.DateOffset(months=3)-c.scoring_date).dt.days.loc[n.index]
    due = (g.age.diff().groupby(b.customer_id).median()-age)*90/h
    b['gap'] = g.age.diff()
    gaps = b.dropna(subset=['gap'])
    ids = n.index[n.ge(4)]
    times = (gaps.gap-gaps.customer_id.map(age))*90/gaps.customer_id.map(h)
    def before(boundary):
        successes = pd.Series(expit((boundary-times)/4),index=gaps.index).groupby(gaps.customer_id).sum().loc[ids]
        # With a Jeffreys prior, the mass above 1/2 is the posterior
        # probability that the population median is below this boundary.
        return pd.Series(betainc(n.loc[ids]-.5-successes,.5+successes,.5),index=ids)
    x = {}
    for name,lo,hi in [('whole',0,90),('middle',15,75),('centre',29,61)]:
        prob = before(hi)-before(lo)
        prior = expit((due.loc[ids]-lo)/5)*expit((hi-due.loc[ids])/5)
        x[name+'_correct'] = prob-prior
        x[name+'_variance'] = prob*(1-prob)
    return pd.DataFrame(x),g.cat.nunique().eq(1)


def run():
    c = load_cohorts()
    jan,record,_ = baseline(c)
    x,stable = features(c)
    def predict(history,ref):
        groups = {'stable':x.index[stable.loc[x.index]], 'switching':x.index[~stable.loc[x.index]],'all':x.index}
        preds = {}
        for name,ids in groups.items():
            direct = supported_prediction(c,history,ref,ids,x,direction='signed')
            preds[name] = order_band(ref,direct,.07,.27)
        return preds
    trial(c,predict,'median_evidence',reference=lambda _: (jan,record))


if __name__ == '__main__':
    run()
