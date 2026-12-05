"""Estimate how long the last basket lasts from the customer's completed purchase intervals."""
import numpy as np
import pandas as pd
from scipy.special import expit
from research.exp_department_exception import supported_prediction
from research.exp_elastic_histories import trial
from research.exp_personal_gap_states import ROOT
from research.exp_phrase_gate import load_cohorts


def data(c):
    raw = pd.read_parquet(ROOT / 'orders.parquet')
    raw['age'] = (raw.customer_id.map(c.scoring_date)-pd.to_datetime(raw.order_date)).dt.days
    daily = raw[raw.age >= 14].groupby(['customer_id', 'age']).agg(
        spend=('paid_price', 'sum'), units=('product_id', 'size'),
        discount=('discount_percent', 'mean')).reset_index().sort_values(['customer_id','age'], ascending=[True,False])
    g = daily.groupby('customer_id', sort=False)
    daily['gap'] = daily.age - g.age.shift(-1)
    daily['log_gap'] = np.log1p(daily.gap)
    daily['spend'] = np.log1p(daily.spend)
    daily['units'] = np.log(daily.units)
    daily['discount'] /= 35
    return daily


def design(c, b, fit_ids):
    closed = b[b.gap.notna()].copy()
    cols = ['spend', 'units', 'discount']
    g = closed.groupby('customer_id', sort=False)
    # Within-customer regression separates a big order for a given shopper
    # from high spenders having a different usual frequency.
    x = (closed[cols] - g[cols].transform('mean')).to_numpy()
    y = (closed.log_gap-g.log_gap.transform('mean')).to_numpy()
    owner = c.index.get_indexer(closed.customer_id)
    fit = closed.customer_id.isin(fit_ids)
    latest = b.groupby('customer_id', sort=False).tail(1).set_index('customer_id').loc[c.index]
    usual = g[cols].mean().reindex(c.index)
    discrepancy = np.nan_to_num((latest[cols]-usual).to_numpy()).clip(-3,3)
    typical = g.gap.median().reindex(c.index).fillna(0).to_numpy()
    horizon = (c.scoring_date + pd.DateOffset(months=3) - c.scoring_date).dt.days.to_numpy()
    recency = latest.age.to_numpy()
    def phase(period):
        day = 90 * (period-recency) / horizon
        return np.column_stack([np.exp(-.5*((day-center)/width)**2)
                                for center,width in [(0,10),(22,18),(45,24),(68,18),(90,10)]])
    base = phase(typical)
    frames = {}
    for name, width in [('value',1), ('basket',len(cols))]:
        a = x[:, :width]
        global_coef = np.linalg.solve(a[fit].T@a[fit]+np.eye(width)*15, a[fit].T@y[fit])
        # Each customer's slope has a ridge prior given by preceding cohorts.
        gram = np.broadcast_to(np.eye(width)*10, (len(c),width,width)).copy()
        cross = np.broadcast_to(10*global_coef, (len(c),width)).copy()
        for i in range(width):
            for j in range(width):
                gram[:,i,j] += np.bincount(owner, weights=a[:,i]*a[:,j], minlength=len(c))
            cross[:,i] += np.bincount(owner, weights=a[:,i]*y, minlength=len(c))
        slopes = np.linalg.solve(gram,cross[:,:,None])[:,:,0]
        shift = (slopes*discrepancy[:,:width]).sum(axis=1).clip(-1.3,1.3)
        new_period = np.expm1(np.log1p(typical)+shift).clip(0,1000)
        diff = phase(new_period)-base
        features = np.column_stack([diff,shift,shift*expit((recency-typical)/20)])
        frames[name] = pd.DataFrame(features,index=c.index)
    return frames


def run():
    c = load_cohorts()
    b = data(c)
    n = b.groupby('customer_id').size()
    ids = n.index[n >= 4]
    def predict(history, ref):
        frames = design(c,b,history.index)
        return {name: supported_prediction(c,history,ref,ids,features,direction='signed')
                for name,features in frames.items()}
    trial(c,predict,'basket_depletion')


if __name__ == '__main__':
    run()
