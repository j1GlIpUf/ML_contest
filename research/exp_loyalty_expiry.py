"""Use disclosed receipt discounts to learn a proxy for benefit level and simulate spending expiry."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold

from research.exp_family_revisits import benchmark,evaluate
from research.exp_personal_gap_states import ROOT,OOF
from research.exp_phrase_gate import load_cohorts
from research.exp_price_lattice import calibrated


def design(c):
    raw=pd.read_parquet(ROOT/'orders.parquet').join(c.scoring_date,on='customer_id')
    raw['date']=pd.to_datetime(raw.order_date)
    b=raw[(raw.scoring_date-raw.date).dt.days>=14].groupby(['customer_id','date']).agg(
        spend=('paid_price','sum'),orders=('order_id','nunique'),units=('product_id','size'),
        level=('loyalty_percent','max')).reset_index()
    # Queries are synthetic feature rows. They contribute no purchases or labels.
    query=c[['scoring_date']].reset_index().rename(columns={'scoring_date':'date'})
    end=query.assign(date=query.date+pd.DateOffset(months=3))
    z=pd.concat([b.assign(kind=0),query.assign(kind=1),end.assign(kind=2)],ignore_index=True)
    z=z.sort_values(['customer_id','date','kind']).reset_index(drop=True)
    ids=z.customer_id.to_numpy()
    day=(z.date-pd.Timestamp('2018-01-01')).dt.days.to_numpy()
    packed=ids.astype('int64')*10000+day
    first=np.searchsorted(packed,ids.astype('int64')*10000)
    idx=np.arange(len(z))
    out={}
    for col in ['spend','orders','units']:
        total=np.r_[0.,z[col].fillna(0.).to_numpy().cumsum()]
        for span in (30,90,180,365,730):
            left=np.maximum(first,np.searchsorted(packed,packed-span))
            out[f'{col}_{span}']=np.log1p(np.maximum(0,total[idx]-total[left]))
    out['tenure']=np.log1p(day-day[first])
    x=pd.DataFrame(out,index=z.index)
    return z,x


def encode(z,x,fit_ids,hold_ids):
    fit=z.customer_id.isin(fit_ids)&z.kind.eq(0)
    idx=z.index[z.customer_id.isin(hold_ids)]
    q=z.loc[idx,['customer_id','kind','level']].copy()
    for name,y in [('redemption',z.level.fillna(0).gt(0).astype(float)),('benefit',z.level.fillna(0))]:
        model=LGBMRegressor(n_estimators=90,num_leaves=12,learning_rate=.065,min_child_samples=180,
                            reg_lambda=15,n_jobs=2,verbosity=-1,random_state=51)
        model.fit(x.loc[fit],y.loc[fit])
        q[name]=model.predict(x.loc[idx])
        q[name+'_err']=y.loc[idx]-q[name]
    observed=q[q.kind==0]
    groups=observed.groupby('customer_id')
    now=q[q.kind==1].set_index('customer_id')
    future=q[q.kind==2].set_index('customer_id')
    gap=groups[['redemption_err','benefit_err']].mean()
    recent=groups.tail(2).groupby('customer_id')[['redemption_err','benefit_err']].mean()
    gap=gap.join(recent.add_suffix('_recent'))
    predicted=['redemption','benefit']
    expiry=now[predicted].join((now[predicted]-future[predicted]).add_suffix('_fall'))
    observed_level=groups['level'].last()
    expiry['latest_level_gap']=observed_level-now.benefit
    return gap.join(expiry)


def run():
    c=load_cohorts()
    gates,controls=benchmark(c)
    jan=pd.concat([pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)])
    baseline=pd.concat([jan,controls[2],controls[3]])
    z,x=design(c)
    jan_ids=jan.index
    splits=[(jan_ids[a],jan_ids[b]) for a,b in KFold(4,shuffle=True,random_state=940).split(jan_ids)]
    month=c.scoring_date.dt.month
    splits.extend((c.index[month<m],c.index[month==m]) for m in (2,3,4))
    f=pd.concat([encode(z,x,fit,hold) for fit,hold in splits],verify_integrity=True).loc[c.index]
    names=f.columns.str.contains('_err')
    variants={'surprise':f.loc[:,names],'expiry':f.loc[:,~names],'combined':f}
    evaluate(c,{k:calibrated(v,c,baseline) for k,v in variants.items()},'loyalty_expiry',gates,controls)


if __name__=='__main__':
    run()
