"""Learn a correction to held-out rankings from personal within/between-trip gaps."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr

from research.paired_validation import compare_predictions, public_sized_comparison

ROOT = Path(__file__).resolve().parents[1]
OOF = ROOT / 'research/oof'
RESULTS = ROOT / 'research/results'


def gap_states(b):
    g = b.groupby('customer_id', sort=False)
    ids = g.size().index
    group = g.ngroup().to_numpy()
    n = len(ids)
    age = b.age.to_numpy()
    rec = g.age.last().to_numpy()
    gap = -g.age.diff().to_numpy()
    valid = np.isfinite(gap)
    gap = np.nan_to_num(gap)
    lg = np.log1p(gap)
    count = np.bincount(group, weights=valid, minlength=n)
    horizon = (g.scoring_date.first() + pd.DateOffset(months=3) - g.scoring_date.first()).dt.days.to_numpy()

    def total(values):
        return np.bincount(group, weights=values, minlength=n)

    typical = g.age.diff().abs().groupby(group).median().fillna(45).to_numpy()
    core = {'orders': count+1, 'recency': rec, 'median': typical, 'due': typical-rec}
    out = {}
    # A two-component normal mixture on log(1 + gap). Fixed weak priors keep
    # customers with few intervals from collapsing to point estimates.
    prior = np.array([np.log(5.), np.log(65.)])
    mu = np.tile(prior, (n, 1))
    sd = np.full((n, 2), .85)
    weight = np.full(n, .5)
    for _ in range(12):
        z = (lg[:, None] - mu[group]) / sd[group]
        ll = -.5*z*z - np.log(sd[group])
        long = expit(ll[:, 1]-ll[:, 0]+logit(weight[group]))
        for j, resp in enumerate((1-long, long)):
            w = valid*resp
            mass = total(w)
            mu[:, j] = (total(w*lg)+1.5*prior[j])/(mass+1.5)
            var = (total(w*(lg-mu[group, j])**2)+1.5*(.85**2+(mu[:, j]-prior[j])**2))/(mass+1.5)
            sd[:, j] = np.sqrt(var.clip(.2**2))
        weight = (total(long*valid)+1)/(count+2)
    # Recompute memberships under the final parameters.
    z = (lg[:, None]-mu[group])/sd[group]
    ll = -.5*z*z-np.log(sd[group])
    long = expit(ll[:, 1]-ll[:, 0]+logit(weight[group]))
    last = np.r_[group[:-1]!=group[1:], True]
    prev = np.r_[0., long[:-1]]
    pair = valid & (g.cumcount().to_numpy() >= 2)
    start = (total(pair*(1-prev)*long)+2*weight)/(total(pair*(1-prev))+2)
    persist = (total(pair*prev*long)+2*weight)/(total(pair*prev)+2)
    next_long = np.where(count>0, (1-long[last])*start+long[last]*persist, weight)
    out.update(long_share=weight, next_long=next_long, last_long=long[last]*valid[last],
               separation=mu[:, 1]-mu[:, 0], after_short=start, after_long=persist)
    survival = []
    for j, label in enumerate(('short','long')):
        days = np.expm1(mu[:, j])
        out[label+'_days'] = days
        out[label+'_spread'] = sd[:, j]
        out[label+'_due'] = days-rec
        survival.append(np.stack([ndtr((mu[:, j]-np.log1p(t))/sd[:, j])
                                  for t in (rec-14, rec-1, rec+horizon-1)]))
    for key, w in [('mixture', weight), ('conditional', next_long)]:
        visible, blind, end = survival[0]*(1-w) + survival[1]*w
        out[key+'_hit'] = (blind-end)/np.maximum(visible, 1e-12)
        out[key+'_blind'] = (visible-blind)/np.maximum(visible, 1e-12)
    # Extract start/end and duration of trips using each customer's fitted
    # responsibilities. Gaps on the same date remain in the same trip.
    visits = {}
    for threshold in (.35, .65):
        split = (~valid) | ((long>=threshold)&(gap>0))
        episode = np.cumsum(split)
        sessions = b.groupby(episode, sort=False).agg(customer_id=('customer_id','first'),
                        begin=('age','first'), end=('age','last'), size=('age','size'))
        sg = sessions.groupby('customer_id', sort=False)
        sessions['idle'] = sg.end.shift()-sessions.begin
        sessions['period'] = -sg.begin.diff()
        sessions['duration'] = sessions.begin-sessions.end
        recent = sg.tail(1).set_index('customer_id')
        for name in ('idle','period','duration','size'):
            values = sg[name].median()
            visits[f'{threshold}_{name}'] = values
            visits[f'{threshold}_last_{name}'] = recent[name]
        for name, anchor in [('idle',rec),('period',recent.begin)]:
            due = sg[name].median()-anchor
            visits[f'{threshold}_{name}_due'] = due
            visits[f'{threshold}_{name}_center'] = abs(due-horizon/2)
        visits[f'{threshold}_count'] = sg.size()
    return (pd.DataFrame(core,index=ids),pd.DataFrame(out,index=ids),pd.DataFrame(visits,index=ids))


def score(y, pred):
    k = int(np.ceil(.2*len(y)))
    top = np.asarray(y)[np.argsort(-np.asarray(pred),kind='stable')[:k]]
    return (top @ (top.cumsum()/np.arange(1,k+1)))/min(k,int(y.sum())), int(top.sum())


def run():
    c = pd.concat([pd.read_csv(ROOT/f,parse_dates=['scoring_date']) for f in ('train.csv','test.csv')]).set_index('customer_id')
    b = pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_id','order_date']).drop_duplicates(['customer_id','order_id'])
    b = b.join(c.scoring_date,on='customer_id')
    b['age'] = (b.scoring_date-pd.to_datetime(b.order_date)).dt.days
    b = b[b.age>=14].sort_values(['customer_id','age','order_id'],ascending=[True,False,True])
    core, mix, visits = gap_states(b)
    blocks = {'core':core,'states':core.join(mix),'trips':core.join(visits),'both':core.join(mix).join(visits)}
    jan = [pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)]
    later = [pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').lightgbm_plain_half for m in (2,3,4)]
    prior = pd.concat(jan+later).reindex(c.index)
    assert c.index.is_unique and prior.notna().all() and set(c.index)==set(core.index)
    months = c.scoring_date.dt.month
    rows = []
    for month in (2,3):
        fit, ids = c.index[months<month], c.index[months==month]
        y = c.target.loc[ids]
        baseline = prior.loc[ids]
        for name, x in [('tail',None), *blocks.items()]:
            if x is None:
                pred = baseline
            else:
                data = lgb.Dataset(x.loc[fit],label=c.target.loc[fit],init_score=logit(prior.loc[fit].clip(.001,.999)))
                model = lgb.train(dict(objective='binary',verbosity=-1,num_threads=4,num_leaves=9,
                                       min_data_in_leaf=100,learning_rate=.045,lambda_l2=15,seed=42),data,num_boost_round=65)
                pred = expit(logit(baseline.clip(.001,.999))+.7*model.predict(x.loc[ids],raw_score=True,num_threads=4))
            ap, buyers = score(y,pred)
            low, high = compare_predictions(y,baseline,pred,repetitions=600)
            public = public_sized_comparison(y,baseline,pred,repetitions=600)
            rows.append(dict(month=month,variant=name,ap20=ap,buyers_top5000=buyers,
                             delta_vs_tail=ap-score(y,baseline)[0],ci_low=low,ci_high=high,
                             subset_win_rate=public['fraction_improved']))
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS/'personal_gap_states.csv',index=False)
    print(report[['month','variant','ap20','buyers_top5000']].to_string(index=False))


if __name__ == '__main__':
    run()
