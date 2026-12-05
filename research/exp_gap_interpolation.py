"""Measure whether a central gap is supported by observed intervals or interpolated across a void."""
import numpy as np
import pandas as pd
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts


def features(c):
    raw = pd.read_parquet(ROOT / 'orders.parquet', columns=['customer_id','order_id','order_date']).drop_duplicates('order_id')
    raw['age'] = (raw.customer_id.map(c.scoring_date)-pd.to_datetime(raw.order_date)).dt.days
    b = raw[raw.age>=14].sort_values(['customer_id','age','order_id'])
    g = b.groupby('customer_id',sort=False)
    n = g.size()
    ids = n.index[(n>=3)&(n%2==1)&(g.age.nunique()==n)]
    b = b[b.customer_id.isin(ids)]
    g = b.groupby('customer_id',sort=False)
    gaps = g.age.diff().groupby(b.customer_id)
    lower = gaps.quantile(.5,interpolation='lower').loc[ids]
    upper = gaps.quantile(.5,interpolation='higher').loc[ids]
    middle = (upper+lower)/2
    latest = g.age.min().loc[ids]
    date = c.scoring_date.loc[ids]
    horizon = (date+pd.DateOffset(months=3)-date).dt.days
    def profile(period):
        day = (90*(period-latest)/horizon).to_numpy()[:,None]
        return np.exp(-.5*((day-np.array([0,20,45,70,90]))/np.array([9,14,22,14,9]))**2)
    mid = profile(middle)
    left,right = profile(lower),profile(upper)
    void = pd.DataFrame(mid-(left+right)/2,index=ids).add_prefix('mid_')
    skew = pd.DataFrame(right-left,index=ids).add_prefix('skew_')
    contrast = void.join(skew)
    return n.loc[ids],contrast


def run():
    c = load_cohorts()
    n,x = features(c)
    def predict(history,ref):
        variants = {'three_orders':n.index[n==3], 'five_plus':n.index[n>=5], 'pooled':n.index}
        return {key:supported_prediction(c,history,ref,ids,x,direction='signed') for key,ids in variants.items()}
    trial(c,predict,'gap_interpolation')


if __name__ == '__main__':
    run()
