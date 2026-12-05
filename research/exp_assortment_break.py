"""Rerank only 7–15-order customers by assortment change across long gaps."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit

from research.exp_personal_gap_states import ROOT, OOF, RESULTS, score
from research.paired_validation import compare_predictions, public_sized_comparison


def customer_changes(c):
    b = pd.read_parquet(ROOT/'orders.parquet').join(c.scoring_date,on='customer_id')
    b['age'] = (b.scoring_date-pd.to_datetime(b.order_date)).dt.days
    b = b[b.age>=14]
    n = b.groupby('customer_id').order_id.nunique().reindex(c.index)
    b = b[b.customer_id.isin(n[n.between(7,15)].index)].merge(pd.read_parquet(ROOT/'products.parquet'),on='product_id',validate='many_to_one')
    orders = b.groupby(['customer_id','order_id']).age.first().reset_index().sort_values(
        ['customer_id','age','order_id'],ascending=[True,False,True])
    g = orders.groupby('customer_id')
    orders['gap'] = -g.age.diff()
    orders['pos'] = g.cumcount()
    largest = orders.loc[g.gap.idxmax()].set_index('customer_id')
    result = []
    for label, split in [('break',largest.pos),('half',n//2)]:
        orders['recent'] = orders.pos.ge(orders.customer_id.map(split))
        v = b.merge(orders[['customer_id','order_id','recent']],on=['customer_id','order_id'],validate='many_to_one')
        pairs = orders.groupby(['customer_id','recent'])
        gaps = orders.gap.where(orders.pos.ne(orders.customer_id.map(split)))
        med = gaps.groupby([orders.customer_id,orders.recent]).median().unstack()
        age = g.age.min()
        z = pd.DataFrame({'share':pairs.size().unstack()[True]/n,'age':age,
                          'new_due':med[True]-age,'old_due':med[False]-age,
                          'pace_change':np.log1p(med[True])-np.log1p(med[False]),
                          'split_age':orders.loc[orders.pos.eq(orders.customer_id.map(split))].set_index('customer_id').age})
        z = z.loc[age.index]
        for field in ['category','category2','gender_product','brand']:
            cnt = v.groupby(['customer_id',field,'recent']).size().unstack(fill_value=0)
            shares = cnt.div(cnt.groupby(level=0).transform('sum'))
            z[field+'_overlap'] = shares.min(axis=1).groupby(level=0).sum()
            z[field+'_novel'] = shares[True].where(cnt[False]==0,0.).groupby(level=0).sum()
            z[field+'_concentration_change'] = (shares[True]**2-shares[False]**2).groupby(level=0).sum()
        result.append(z.add_prefix(label+'_'))
    return n,pd.concat(result,axis=1)


def run():
    c = pd.concat([pd.read_csv(ROOT/f,parse_dates=['scoring_date']) for f in ('train.csv','test.csv')]).set_index('customer_id')
    n,x = customer_changes(c)
    jan = [pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)]
    later = [pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').lightgbm_plain_half for m in (2,3,4)]
    base = pd.concat(jan+later).reindex(c.index)
    assert base.notna().all() and c.index.is_unique
    rank = base.groupby(c.scoring_date).rank(ascending=False,method='first')
    eligible = n.between(7,15)&rank.between(1501,7500)
    rows = []
    for m in (2,3,4):
        if m==4 and not promote:
            break
        hold = c.index[c.scoring_date.dt.month==m]
        fit = c.index[(c.scoring_date.dt.month<m)&n.between(7,15)]
        ids = hold[eligible.loc[hold]]
        p = base.loc[fit]
        for name, features in [('pace',x.filter(regex='_(share|age|due|change)$').filter(regex='^(?!.*concentration)')),
                               ('assortment',x)]:
            if m==4 and name!=winner:
                continue
            train = lgb.Dataset(features.loc[fit],label=c.target.loc[fit],init_score=logit(p.clip(.001,.999)),
                                weight=np.where(eligible.loc[fit],1.,.45))
            model = lgb.train(dict(objective='binary',verbosity=-1,num_threads=4,num_leaves=5,learning_rate=.04,
                                   min_data_in_leaf=100,lambda_l2=18,seed=843),train,num_boost_round=50)
            updated = logit(base.loc[ids].clip(.001,.999))+.65*model.predict(features.loc[ids],raw_score=True,num_threads=4)
            # Preserve score slots and all other customers' positions.
            ref = base.loc[hold]
            pred = ref.copy()
            pred.loc[updated.sort_values(kind='stable').index] = np.sort(ref.loc[ids].to_numpy())
            if m==4:
                sample = pd.read_csv(ROOT/'sample_submission.csv')[['customer_id']]
                sample['score'] = sample.customer_id.map(pred)
                assert sample.score.between(0,1).all() and sample.customer_id.is_unique and set(sample.customer_id)==set(pred.index)
                sample.to_csv(RESULTS/'assortment_break_kaggle.csv',index=False)
                break
            y = c.target.loc[hold]
            ap,buyers = score(y,pred)
            lo,hi = compare_predictions(y,ref,pred,repetitions=600)
            sim = public_sized_comparison(y,ref,pred,repetitions=600)
            rows.append(dict(month=m,variant=name,ap20=ap,buyers_top5000=buyers,delta_vs_tail=ap-score(y,ref)[0],
                             ci_low=lo,ci_high=hi,subset_win_rate=sim['fraction_improved']))
        if m==2:
            winner = max(rows,key=lambda r:r['ap20'])['variant']
        if m==3:
            promote = all(r['ap20']>{2:.7789071,3:.7852502}[r['month']]+.001 and r['subset_win_rate']>=.70
                          for r in rows if r['variant']==winner)
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS/'assortment_break.csv',index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    run()
