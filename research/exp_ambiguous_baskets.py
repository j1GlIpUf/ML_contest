"""Integrate uncertainty about each receipt's category when matching purchase histories."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from research.exp_personal_gap_states import ROOT, RESULTS, OOF, score
from research.paired_validation import compare_predictions


def forecasts(age, state, horizon):
    # A row is a simulated category history, newest receipt first.
    typical = np.median(np.diff(age))
    band = lambda day: np.exp(-.5*((day-horizon/2)/22)**2)
    pure = np.all(state == state[:, :1], axis=1)
    out = [pure, pure*band(typical-age[0])]
    for depth in (1, 2, 3):
        # Each earlier match has a known continuation by exactly one receipt.
        positions = np.arange(1, len(age)-depth+1)
        matches = np.ones((len(state),len(positions)), dtype=bool)
        for k in range(depth):
            matches &= state[:,positions+k]==state[:,k,None]
        count = matches.sum(axis=1)
        weight = matches/(count[:,None]+1)
        due = age[positions]-age[positions-1]-age[0]
        projected = typical-age[positions-1]
        out.extend([np.log1p(count), weight@band(due), weight@band(projected)])
    return np.column_stack(out)


def matrices(c):
    b = pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_id','order_date','product_id']).join(c.scoring_date,on='customer_id')
    b['age'] = (b.scoring_date-pd.to_datetime(b.order_date)).dt.days
    b = b[b.age>=14]
    n = b.groupby('customer_id').order_id.nunique()
    b = b[b.customer_id.isin(n[n.between(7,15)].index)].merge(pd.read_parquet(ROOT/'products.parquet',columns=['product_id','category']),on='product_id',validate='many_to_one')
    t = b.groupby(['customer_id','age','order_id','category']).size().unstack(fill_value=0).sort_index()
    ids, start = np.unique(t.index.get_level_values('customer_id'),return_index=True)
    ages = t.index.get_level_values('age').to_numpy()
    volume = t.to_numpy()
    dates = c.scoring_date.reindex(ids)
    horizon = (dates+pd.DateOffset(months=3)-dates).dt.days.to_numpy()
    rng = np.random.default_rng(246)
    hard,soft = [],[]
    for i, (a,z) in enumerate(zip(start,np.r_[start[1:],len(t)])):
        v = volume[a:z]
        age = ages[a:z]
        cum = v.cumsum(axis=1)/v.sum(axis=1,keepdims=True)
        rand = rng.uniform(size=(48,len(v),1))
        sample = (rand>=cum[None,:,:]).sum(axis=2)
        fixed = forecasts(age,v.argmax(axis=1)[None,:],horizon[i])[0]
        noisy = forecasts(age,sample,horizon[i])
        hard.append(fixed)
        soft.append(np.r_[noisy.mean(axis=0),noisy.std(axis=0),noisy.mean(axis=0)-fixed])
    return pd.DataFrame(hard,index=ids),pd.DataFrame(soft,index=ids)


def run():
    c = pd.read_csv(ROOT/'train.csv',parse_dates=['scoring_date']).set_index('customer_id')
    hard,soft = matrices(c)
    jan = [pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)]
    later = [pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').lightgbm_plain_half for m in (2,3)]
    base = pd.concat(jan+later).reindex(c.index)
    assert base.notna().all() and c.index.is_unique
    rows = []
    for m in (2,3):
        fit = c.index[c.scoring_date.dt.month<m].intersection(hard.index)
        hold = c.index[c.scoring_date.dt.month==m]
        ref = base.loc[hold]
        selected = ref.rank(ascending=False,method='first').between(1501,7500)
        ix = hold[selected].intersection(hard.index)
        for name,x in [('tail',None),('dominant',hard),('all_categories',soft)]:
            p = ref.copy()
            if x is not None:
                prior = base.loc[fit]
                var = (prior*(1-prior)).clip(lower=.025)
                model = Ridge(alpha=16).fit(x.loc[fit],(c.target.loc[fit]-prior)/var,
                                             sample_weight=var*(.3+.7*expit((prior-.55)*12)))
                adjusted = logit(ref.loc[ix].clip(.001,.999))+.7*model.predict(x.loc[ix])
                p.loc[adjusted.sort_values(kind='stable').index] = np.sort(ref.loc[ix].to_numpy())
            y = c.target.loc[hold]
            ap,buyers = score(y,p)
            lo,hi = compare_predictions(y,ref,p,repetitions=600)
            rows.append(dict(month=m,variant=name,ap20=ap,buyers=buyers,delta_vs_tail=ap-score(y,ref)[0],
                             ci_low=lo,ci_high=hi))
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS/'ambiguous_baskets.csv',index=False)
    print(report.to_string(index=False))


if __name__=='__main__':
    run()
