"""Estimate excess retailer-return rates following purchases in a product family."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import KFold

from research.exp_personal_gap_states import ROOT, OOF, RESULTS, score
from research.paired_validation import compare_predictions, public_sized_comparison


def observations(c):
    items = pd.read_parquet(ROOT/'orders.parquet').join(c.scoring_date,on='customer_id')
    items['date'] = pd.to_datetime(items.order_date)
    items['age'] = (items.scoring_date-items.date).dt.days
    items = items[items.age>=14].merge(pd.read_parquet(ROOT/'products.parquet',columns=['product_id','category2','brand','gender_product']),on='product_id',validate='many_to_one')
    b = items[['customer_id','age','date']].drop_duplicates().sort_values(['customer_id','age'],ascending=[True,False])
    g = b.groupby('customer_id')
    b['gap_next'] = b.age-g.age.shift(-1)
    b['gap_prev'] = -g.age.diff()
    b['stratum'] = (np.minimum(g.cumcount(),6)*20 + np.searchsorted([3,10,30,60,120,240],b.gap_prev.fillna(999))).astype(int)
    items['family'] = items.category2.fillna('?')+'/'+items.gender_product.fillna('?')
    items['brand_family'] = items.brand.fillna('?')+'/'+items.category2.fillna('?')
    return items[['customer_id','age','family','brand_family','product_id']].drop_duplicates().merge(
        b[['customer_id','age','date','gap_next','stratum']],on=['customer_id','age'],validate='many_to_one')


def encode(events, fit_ids, query_ids, cutoff):
    ref = events[events.customer_id.isin(fit_ids)]
    q = events[events.customer_id.isin(query_ids)]
    pieces = []
    for days in (30,90,180):
        # The complete next-purchase window must be observable both in that
        # customer's file and as of the query cohort's historical data cutoff.
        observed = ref[(ref.age>=days+14)&(ref.date<=cutoff-pd.Timedelta(days=days+14))].copy()
        observed['hit'] = observed.gap_next.le(days).astype(float)
        units = observed.drop_duplicates(['customer_id','age'])
        rate = units.groupby('stratum').hit.agg(['sum','size'])
        expected = (rate['sum']+10*units.hit.mean())/(rate['size']+10)
        observed['excess'] = observed.hit-observed.stratum.map(expected)
        for key in ['family','brand_family','product_id']:
            distinct = observed.drop_duplicates(['customer_id','age',key])
            agg = distinct.groupby(key).excess.agg(['sum','size'])
            risk = agg['sum']/(agg['size']+35)
            daily = q[['customer_id','age',key]].drop_duplicates().assign(
                risk=lambda a:a[key].map(risk).fillna(0.)).groupby(['customer_id','age']).risk.mean().reset_index()
            daily = daily.sort_values(['customer_id','age'])
            g = daily.groupby('customer_id')
            out = g.risk.agg(['first','mean','min','max'])
            out['recent'] = g.head(3).groupby('customer_id').risk.mean()
            pieces.append(out.add_prefix(f'{key}_{days}_'))
    return pd.concat(pieces,axis=1)


def run():
    c = pd.concat([pd.read_csv(ROOT/f,parse_dates=['scoring_date']) for f in ('train.csv','test.csv')]).set_index('customer_id')
    e = observations(c)
    jan = [pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)]
    later = [pd.read_parquet(OOF/f'tail_predictions_{m}.parquet').lightgbm_plain_half for m in (2,3,4)]
    base = pd.concat(jan+later).reindex(c.index)
    assert base.notna().all() and c.index.is_unique
    jan_ids = c.index[c.scoring_date.dt.month==1]
    pieces = [encode(e,jan_ids[tr],jan_ids[va],c.scoring_date.loc[jan_ids[va][0]]) for tr,va in KFold(4,shuffle=True,random_state=503).split(jan_ids)]
    rows = []
    for m in (2,3,4):
        if m==4 and not promote:
            break
        fit, hold = c.index[c.scoring_date.dt.month<m], c.index[c.scoring_date.dt.month==m]
        pieces.append(encode(e,fit,hold,c.scoring_date.loc[hold[0]]))
        x = pd.concat(pieces,verify_integrity=True)
        for name, subset in [('family',x.filter(regex='^family_')),('all',x)]:
            if m==4 and name!=winner:
                continue
            train = lgb.Dataset(subset.loc[fit],label=c.target.loc[fit],init_score=logit(base.loc[fit].clip(.001,.999)))
            model = lgb.train(dict(objective='binary',verbosity=-1,num_threads=4,num_leaves=7,learning_rate=.035,
                                   min_data_in_leaf=200,lambda_l2=40,seed=503),train,num_boost_round=45)
            ref = base.loc[hold]
            pred = expit(logit(ref.clip(.001,.999))+.6*model.predict(subset.loc[hold],raw_score=True,num_threads=4))
            if m==4:
                sample = pd.read_csv(ROOT/'sample_submission.csv')[['customer_id']]
                sample['score'] = sample.customer_id.map(pred)
                assert sample.score.between(0,1).all() and sample.customer_id.is_unique and set(sample.customer_id)==set(pred.index)
                sample.to_csv(RESULTS/'postpurchase_return_kaggle.csv',index=False)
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
    report.to_csv(RESULTS/'postpurchase_return.csv',index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    run()
