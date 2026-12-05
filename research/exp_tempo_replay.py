"""Forecast continuations of a repeated basket sequence at the customer's current tempo."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from research.exp_ambiguous_baskets import forecasts
from research.exp_personal_gap_states import ROOT, RESULTS, OOF, score
from research.paired_validation import compare_predictions, public_sized_comparison


def replay(age, counts, horizon):
    shares = counts / counts.sum(axis=1,keepdims=True)
    fixed = forecasts(age,shares.argmax(axis=1)[None,:],horizon)[0]
    blocks = [[], []]
    # Match the latest receipts against earlier receipts. The log tempo prior
    # shrinks noisy ratios toward one, especially for same-day orders.
    for depth in (2,3,4):
        past = np.arange(1,len(age)-depth+1)
        span = np.arange(depth)
        windows = past[:,None]+span
        durations = age[windows]-age[past,None]
        latest = age[:depth]-age[0]
        similarity = np.minimum(shares[windows],shares[None,:depth]).sum(axis=2).mean(axis=1)
        scale = ((14+latest[-1])/(14+durations[:,-1])).clip(.25,4)
        # A historical continuation that extends into the blind interval is
        # never used: all source receipts already satisfy the snapshot cutoff.
        for scaled, values in enumerate(blocks):
            ratio = np.sqrt(scale) if scaled else np.ones_like(scale)
            error = np.abs(np.log1p(latest)-np.log1p(ratio[:,None]*durations)).mean(axis=1)
            w = similarity**depth * np.exp(-error)
            days = (age[past]-age[past-1])*ratio-age[0]
            mass = np.exp(-.5*((days-horizon/2)/22)**2)
            near_edge = np.exp(-.5*(np.minimum(abs(days),abs(days-horizon))/10)**2)
            values.extend([w.sum()/(1+len(past)), w@mass/(1+w.sum()),
                           w@near_edge/(1+w.sum()), (w*mass).max(),
                           w@np.log(scale)/(1+w.sum())])
    return np.r_[fixed,blocks[0],blocks[1]]


def features(c, builder=replay, order_range=(7,15)):
    b = pd.read_parquet(ROOT/'orders.parquet',columns=['customer_id','order_date','order_id','product_id']).join(c.scoring_date,on='customer_id')
    b['age'] = (b.scoring_date-pd.to_datetime(b.order_date)).dt.days
    b = b[b.age>=14]
    n = b.groupby('customer_id').order_id.nunique()
    b = b[b.customer_id.isin(n[n.between(*order_range)].index)].merge(pd.read_parquet(ROOT/'products.parquet',columns=['product_id','category']),on='product_id',validate='many_to_one')
    t = b.groupby(['customer_id','age','order_id','category']).size().unstack(fill_value=0).sort_index()
    ids, start = np.unique(t.index.get_level_values('customer_id'),return_index=True)
    ages,counts = t.index.get_level_values('age').to_numpy(),t.to_numpy()
    dates = c.scoring_date.loc[ids]
    horizon = (dates+pd.DateOffset(months=3)-dates).dt.days.to_numpy()
    frame = [builder(ages[a:z],counts[a:z],h) for a,z,h in zip(start,np.r_[start[1:],len(t)],horizon)]
    x = pd.DataFrame(frame,index=ids)
    return x


def rerank(x,labels,train_ids,base,ref):
    fit = train_ids.intersection(x.index)
    ix = ref.index[ref.rank(ascending=False,method='first').between(1501,7500)].intersection(x.index)
    prior = base.loc[fit]
    variance = (prior*(1-prior)).clip(lower=.025)
    model = Ridge(alpha=16).fit(x.loc[fit],(labels.loc[fit]-prior)/variance,
                                 sample_weight=variance*(.3+.7*expit((prior-.55)*12)))
    adjusted = logit(ref.loc[ix].clip(.001,.999))+.7*model.predict(x.loc[ix])
    p = ref.copy()
    p.loc[adjusted.sort_values(kind='stable').index] = np.sort(ref.loc[ix].to_numpy())
    return p


def run():
    c = pd.concat([pd.read_csv(ROOT/f,parse_dates=['scoring_date']) for f in ('train.csv','test.csv')]).set_index('customer_id')
    month = c.scoring_date.dt.month
    jan = [pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)]
    later = [pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').lightgbm_plain_half for m in (2,3,4)]
    base = pd.concat(jan+later).loc[c.index]
    assert c.index.is_unique and base.notna().all()
    x = features(c)
    blocks = {'dominant':x.iloc[:,:11], 'same_tempo':x.iloc[:,:26], 'adjusted_tempo':x}
    report = []
    for m in (2,3,4):
        hold = c.index[month==m]
        ref = base.loc[hold]
        for name,x in blocks.items():
            if m==4 and (name!=winner or not transfer):
                continue
            p = rerank(x,c.target,c.index[month<m],base,ref)
            if m==4:
                sample = pd.read_csv(ROOT/'sample_submission.csv')
                sample['score'] = sample.customer_id.map(p)
                assert set(sample.customer_id)==set(hold) and len(sample)==len(hold)==25000
                assert sample.columns.tolist()==['customer_id','score'] and sample.score.between(0,1).all()
                sample.to_csv(RESULTS/'tempo_replay_kaggle.csv',index=False)
                break
            y = c.target.loc[hold]
            ap,buyers = score(y,p)
            lo,hi = compare_predictions(y,ref,p,repetitions=600)
            stats = public_sized_comparison(y,ref,p,repetitions=600)
            report.append(dict(month=m,variant=name,ap20=ap,buyers=buyers,delta_vs_tail=ap-score(y,ref)[0],
                               ci_low=lo,ci_high=hi,subset_win_rate=stats['fraction_improved']))
        if m==2:
            winner = max(report,key=lambda row:row['ap20'])['variant']
        if m==3:
            transfer = all(r['delta_vs_tail']>0 for r in report if r['variant']==winner)
    result = pd.DataFrame(report)
    result.to_csv(RESULTS/'tempo_replay.csv',index=False)
    print(result.to_string(index=False))
    print('February choice',winner,'positive in both months',transfer)


if __name__=='__main__':
    run()
