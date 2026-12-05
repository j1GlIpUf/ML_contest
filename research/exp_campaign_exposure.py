"""Estimate customer exposure to category and brand campaigns from other customers' receipts."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from research.exp_family_revisits import benchmark,evaluate
from research.exp_personal_gap_states import ROOT,OOF
from research.exp_phrase_gate import load_cohorts
from research.exp_price_lattice import calibrated


def reference_table(reference,key):
    # A shopper contributes at most once to a brand/department on a given day.
    a=reference.groupby(['date',key,'customer_id']).discount_percent.mean().reset_index()
    daily=a.groupby(['date',key]).discount_percent.agg(n='size',discount='sum')
    dates=pd.date_range(a.date.min(),a.date.max(),freq='D')
    # Drop tiny reference groups before pivoting. All held-only groups are unknown.
    keep=a[key].value_counts()
    keep=keep.index[keep>=24]
    n=daily.n.unstack().reindex(index=dates,columns=keep).fillna(0)
    disc=daily.discount.unstack().reindex(index=dates,columns=keep).fillna(0)
    total=a.groupby('date').size().reindex(dates,fill_value=0)
    past_total=total.shift(1).rolling(56,min_periods=21).sum()
    past=n.shift(1).rolling(56,min_periods=21).sum()
    usual_disc=disc.shift(1).rolling(56,min_periods=21).sum().div(past.clip(lower=1))
    # Compare today's share of all visits with the recent share; on a high
    # volume day a brand needs a disproportionate increase to register a spike.
    expected=past.div(past_total,axis=0).mul(total,axis=0)
    shock=(n-expected)/np.sqrt(2+expected)
    reduction=(disc-n*usual_disc)/(n+7)/20
    enough=(past>=12)&(total>=25).to_numpy()[:,None]
    table=pd.concat({'volume':shock.clip(-3,6).where(enough).stack(),
                     'discount':reduction.clip(-2,2).where(enough).stack()},axis=1)
    table.index.names=['date',key]
    return table


def encode(ref,q):
    parts=[]
    for key in ['brand','category2']:
        stats=reference_table(ref,key)
        z=q.join(stats,on=['date',key])
        z['joint']=z.volume.clip(lower=0)*z.discount.clip(lower=0)
        z['busy']=z.volume.gt(1).astype(float).where(z.volume.notna())
        z['off_peak']=z.volume.lt(0).astype(float).where(z.volume.notna())
        cols=['volume','discount','joint','busy','off_peak']
        b=z.groupby(['customer_id','date','order_id'])[cols].mean().reset_index()
        by=b.groupby('customer_id')
        avg=by[cols].mean()
        # With no peer observations, return a neutral feature vector.
        latest=by.tail(1).set_index('customer_id')[cols]
        recent=by.tail(3).groupby('customer_id')[cols].mean()
        parts.append(avg.join(latest.add_suffix('_last')).join((recent-avg).add_suffix('_change')).fillna(0).add_prefix(key+'_'))
    return pd.concat(parts,axis=1)


def run():
    c=load_cohorts()
    gates,controls=benchmark(c)
    jan=pd.concat([pd.read_parquet(OOF/f'january_fold_{i}.parquet').quarters for i in range(5)])
    baseline=pd.concat([jan,controls[2],controls[3]])
    raw=pd.read_parquet(ROOT/'orders.parquet',columns=['product_id','customer_id','order_id','order_date','discount_percent'])
    raw=raw.join(c.scoring_date,on='customer_id')
    raw['date']=pd.to_datetime(raw.order_date)
    raw=raw[(raw.scoring_date-raw.date).dt.days>=14].merge(pd.read_parquet(ROOT/'products.parquet',columns=['product_id','brand','category2']),
                                                           on='product_id',validate='many_to_one')
    ids=jan.index
    splits=[(ids[a],ids[b]) for a,b in KFold(4,shuffle=True,random_state=940).split(ids)]
    month=c.scoring_date.dt.month
    splits.extend((c.index[month<m],c.index[month==m]) for m in (2,3,4))
    x=pd.concat([encode(raw[raw.customer_id.isin(fit)],raw[raw.customer_id.isin(hold)])
                 for fit,hold in splits],verify_integrity=True).loc[c.index]
    choices={'brand':x.filter(regex='^brand_'),'department':x.filter(regex='^category2_'),'combined':x}
    evaluate(c,{name:calibrated(frame,c,baseline) for name,frame in choices.items()},'campaign_exposure',gates,controls)


if __name__=='__main__':
    run()
